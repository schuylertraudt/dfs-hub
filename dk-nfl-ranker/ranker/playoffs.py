"""Playoff best ball: per-round player sims tied to a simulated bracket, and a pre-rank list
optimized for a tournament's expected prize.

    python -m ranker.playoffs [--from-snapshot DIR] [--out out] [--tournament ID]

Pipeline (one build, published as slate "playoffs" of contest dk_playoff_best_ball):
  1. team futures (futures.py) -> per-team playoff, division, conference, Super Bowl odds
  2. bracket (bracket.py): S simulated playoffs; per round, who plays, each team's offense and
     passing factors that game, and its expected margin
  3. round_points: each player's DK points per round. 0 when his team doesn't play that round
     (bye, eliminated, missed the playoffs). Otherwise this week's projection (sim.prepare:
     FantasyPros + props + ECR) rescaled from this week's matchup to the playoff game's, drawn
     from the same zero-inflated lognormal, its latent a x offense + b x passing + own noise, so
     teammates rise together and a team's scorers rise when it wins. Postseason availability
     from this week's injury designation (playoffs.miss), drawn once per sim.
  4. TournamentObjective: a roster's expected prize per sim, round by round, against the
     simulated field's survivors (below); autopick.build_list optimizes the list for it.

Opponents: field rosters (simulated drafts from DK ADP or model ADP, all field models pooled)
are scored each round; each carries the probability it is still alive (weight). Per sim and
round, the weighted distribution of their scores is the opponent distribution G. An entry with
score y beats a random opponent with probability G(y); in a contest of k entries with a
advancing it advances with P(Binomial(k - 1, 1 - G(y)) <= a - 1), and its place is
1 + Binomial(k - 1, 1 - G(y)) for prizes. Opponents in every round are drawn from the whole
field (DK fills contests at random), so my own pod's rosters are not modelled separately.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import bdtr, ndtr

from . import bracket, dk_adp, futures
from . import settings as settings_mod
from .autopick import build_list, value_order
from .config import ROOT, load_priors
from .contest import Contest, contest_warnings, load_contest
from .export import mark_stale, publish_slate, update_index
from .field import ADP_METHOD, field_adp, roster_scores
from .fp_client import FPError
from .normalize import IngestError
from .scoring import total_bonus
from .sim import BONUS_YARDS, marginal_quantile, prepare, slate_seed
from .slate import Slate

CONTEST = "dk_playoff_best_ball"
SLATE = "playoffs"
ROUNDS = bracket.ROUND_NAMES


# --------------------------------------------------------------------------- #
# tournaments
# --------------------------------------------------------------------------- #

@dataclass
class Tournament:
    id: str
    label: str
    entry_fee: float
    sizes: list                  # entries per contest, per round
    advance: list                # entries advancing per contest, rounds 1..R-1
    payouts: dict                # round index (0-based) -> [(lo, hi, prize)]
    verified: bool = False

    @property
    def entries(self) -> int:
        """Round 1 entries implied by the final's size and the advancement rates."""
        n = float(self.sizes[-1])
        for k, a in zip(self.sizes[:-1][::-1], self.advance[::-1]):
            n = n * k / a
        return int(round(n))

    @property
    def prize_pool(self) -> float:
        tot = 0.0
        n = float(self.entries)
        for r, k in enumerate(self.sizes):
            contests = n / k
            tot += contests * sum((hi - lo + 1) * p for lo, hi, p in self.payouts.get(r, []))
            if r < len(self.advance):
                n = contests * self.advance[r]
        return tot

    def prize_at(self, place: int) -> float:
        """Prize for `place` in the final round (0 when unpaid)."""
        for lo, hi, p in self.payouts.get(len(self.sizes) - 1, []):
            if lo <= place <= hi:
                return float(p)
        return 0.0

    def describe(self) -> dict:
        return {"id": self.id, "label": self.label, "entry_fee": self.entry_fee, "verified": self.verified,
                "rounds": [{"round": ROUNDS[r] if r < len(ROUNDS) else r + 1, "contest_size": k,
                            "advance": self.advance[r] if r < len(self.advance) else None,
                            "payouts": [list(x) for x in self.payouts.get(r, [])]}
                           for r, k in enumerate(self.sizes)],
                "entries": self.entries, "prize_pool": round(self.prize_pool),
                "return_to_field": round(self.prize_pool / max(self.entries * self.entry_fee, 1e-9), 3)}


def load_tournaments(contest: Contest) -> list[Tournament]:
    out = []
    for t in contest.raw["playoffs"]["tournaments"]:
        rounds = t["rounds"]
        sizes = [int(r["contest_size"]) for r in rounds]
        adv = [int(r["advance"]) for r in rounds[:-1]]
        if len(sizes) != len(ROUNDS):
            raise ValueError(f"tournament {t['id']}: {len(sizes)} rounds, need {len(ROUNDS)}")
        if any(not 0 < a < k for a, k in zip(adv, sizes)):
            raise ValueError(f"tournament {t['id']}: advance must be between 0 and the contest size")
        pay = {int(r) - 1: [(int(lo), int(hi), float(p)) for lo, hi, p in v] for r, v in (t.get("payouts") or {}).items()}
        for r, v in pay.items():
            if not 0 <= r < len(sizes) or any(lo < 1 or hi < lo or hi > sizes[r] for lo, hi, _ in v):
                raise ValueError(f"tournament {t['id']}: bad payouts for round {r + 1}")
        out.append(Tournament(str(t["id"]), str(t.get("label", t["id"])), float(t.get("entry_fee", 1.0)), sizes, adv,
                              pay, bool(t.get("verified", False))))
    return out


# --------------------------------------------------------------------------- #
# player pool and per-round points
# --------------------------------------------------------------------------- #

def current_implied(norm_meta: dict, tdf: pd.DataFrame) -> dict:
    """Team -> this week's implied points (total / 2 - own spread / 2) from the game lines."""
    by_name = {str(n): t for t, n in tdf["name"].items()}
    out = {}
    for g in (norm_meta.get("market") or {}).get("games", []):
        tot = g.get("total")
        for nm, sp in (g.get("spreads") or {}).items():
            t = by_name.get(nm)
            if t and tot is not None and sp is not None:
                out[t] = float(tot) / 2 - float(sp) / 2
    return out


def base_cache(data_dir: Path, full: pd.DataFrame, season: int, week: int, keep_weeks: int,
               write: bool = True, injuries: dict | None = None) -> pd.DataFrame:
    """Rows of players projected this week, plus players without a projection this week who had
    one in the last keep_weeks weeks (latest kept), with column `proj_week`. Updates the cache."""
    f = Path(data_dir) / "playoff" / f"base-{season}.csv"
    cur = full[full["fp_pts_ppr"].fillna(0) > 0].assign(proj_week=week)
    old = pd.DataFrame()
    if f.exists():
        try:
            old = pd.read_csv(f, index_col=0)
        except (OSError, ValueError):
            old = pd.DataFrame()
    if len(old):
        old = old[(old["proj_week"] < week) & (old["proj_week"] >= week - keep_weeks)]
        old = old[~old.index.isin(cur.index)]
    keep = pd.concat([cur, old[[c for c in old.columns if c in cur.columns]]]) if len(old) else cur
    if write:
        f.parent.mkdir(parents=True, exist_ok=True)
        keep.to_csv(f.with_suffix(".tmp"))
        f.with_suffix(".tmp").replace(f)
    extra = old.reindex(columns=full.columns.union(["proj_week"])) if len(old) else None
    rows = full.assign(proj_week=week)
    if extra is not None:
        # An old projection stands in only for a player whose team has no game this week (bye,
        # Wild Card bye) or who carries an injury designation (playoffs.miss prices the absence).
        # A healthy player on a team that plays, projected 0, is out of the lineup (benched, a new
        # starter ahead of him): his old projection would put two starters at one spot.
        playing = set(cur["team"].dropna())
        st = full["injury_status"] if "injury_status" in full else pd.Series(index=full.index, dtype=object)
        hurt = set(full.index[st.notna() & (st.astype(str).str.strip() != "")])
        # injuries: this week's feed for every player (fp id -> [status, type]), including players
        # the ingest dropped for having no projection this week (Lawrence, OUT, week 15)
        inj = {int(k): v for k, v in (injuries or {}).items() if v and v[0]}
        hurt |= set(inj)
        ok = (~extra["team"].isin(playing)) | extra.index.isin(hurt)
        extra = extra[ok].copy()
        for c in ("injury_status", "injury_type"):
            extra[c] = extra[c].astype(object) if c in extra else None
        for i in extra.index.intersection(list(inj)):
            extra.loc[i, "injury_status"], extra.loc[i, "injury_type"] = inj[i][0], inj[i][1]
        # a cached row for a player no longer in the feed is healthy now
        gone = extra.index.difference(full.index).difference(list(inj))
        extra.loc[gone, "injury_status"] = None
        zero = rows.index[(rows["fp_pts_ppr"].fillna(0) <= 0) & rows.index.isin(extra.index)]
        rows = rows.drop(zero)
        add = extra[~extra.index.isin(rows.index)].copy()
        for c in ("injury_status", "injury_type", "practice"):
            if c in full:
                add[c] = add[c].astype(object)          # an all-empty cached column reads back as float
                add.loc[add.index.isin(zero), c] = full.loc[add.index[add.index.isin(zero)], c].to_numpy()
        rows = pd.concat([rows, add[rows.columns]])
    return rows


def playoff_pool(rows: pd.DataFrame, contest: Contest, priors: dict) -> pd.DataFrame:
    """Every projected player at the contest's positions (players of teams out of the playoffs
    stay in: they score 0, but the field may still draft them)."""
    pc = priors["playoffs"]
    base = rows[rows["position"].isin(contest.positions)].copy()
    # projections, not this week's play probability: postseason availability is drawn separately
    base["p_play"] = 1.0
    pool = prepare(base, base.index, contest.scoring, priors)
    pool = pool[pool["mean_base"] > 0.5].copy()
    miss = {str(k): float(v) for k, v in pc["miss"].items()}
    pool["p_out"] = pool["injury_status"].fillna("NONE").map(lambda s: miss.get(str(s), miss.get("NONE", 0.0)))
    return pool


def cv_mean_factor(positions: np.ndarray, mean: np.ndarray, pc: dict) -> np.ndarray:
    """Spread multiplier by projected points per game: (mean / ref[position]) ^ -exponent, clamped.
    A low-volume player's points hang on a few targets and touchdowns, so his standard deviation
    grows less than in proportion to his mean (his CV is higher): a WR4 at 6 points has more
    upside relative to his mean than a WR1 at 18. The weekly CVs from ranker.sim are by position
    only; the ref is where they apply unchanged."""
    g = float(pc.get("cv_mean_exponent", 0.0))
    if g == 0:
        return np.ones(len(mean))
    ref = {k: float(v) for k, v in (pc.get("cv_ref") or {}).items()}
    lo, hi = pc.get("cv_mean_clamp", [0.85, 1.6])
    r = np.array([ref.get(q, np.nan) for q in positions])
    f = (np.maximum(mean, 0.5) / r) ** -g
    return np.where(np.isfinite(f), np.clip(f, lo, hi), 1.0)


def round_points(pool: pd.DataFrame, br: bracket.Bracket, scoring: dict, priors: dict, implied: dict,
                 seed: int) -> np.ndarray:
    """(4, S, N) float32 DK points per round."""
    pc = priors["playoffs"]
    rng = np.random.default_rng(seed)
    R, S, _ = br.plays.shape
    N = len(pool)
    col = {t: k for k, t in enumerate(br.teams)}
    ti = np.array([col.get(t, -1) for t in pool["team"]])
    has = ti >= 0
    tix = np.where(has, ti, 0)
    load = {k: (float(v[0]), float(v[1])) for k, v in pc["loadings"].items()}
    a = pool["position"].map(lambda p: load.get(p, (0.0, 0.0))[0]).to_numpy(float)
    b = pool["position"].map(lambda p: load.get(p, (0.0, 0.0))[1]).to_numpy(float)
    c = np.sqrt(np.clip(1 - a ** 2 - b ** 2, 0, 1))
    m0 = pool["mean_base"].to_numpy(float)
    cv = pool["cv"].to_numpy(float) * cv_mean_factor(pool["position"].to_numpy(), m0, pc)
    half = float(pc.get("game_total", 44)) / 2
    cur = np.array([implied.get(t, half) for t in pool["team"]])
    lo, hi = pc.get("mean_mult_clamp", [0.8, 1.2])
    p_game = np.full(N, 1.0 - float(pc.get("game_miss", 0.03)))
    avail = rng.uniform(size=(S, N)) >= pool["p_out"].to_numpy(float)[None, :]
    # One QB plays per team: a team's other QBs play only in sims where every QB above them (by
    # per-game projection) is out. A fill-in projected as this week's starter (Ewers for an OUT
    # Lawrence) is the starter only while the regular one stays out.
    posn = pool["position"].to_numpy()
    for t in pd.unique(pool["team"]):
        q = np.nonzero((pool["team"].to_numpy() == t) & (posn == "QB"))[0]
        if len(q) > 1:
            q = q[np.argsort(-m0[q])]
            none_yet = np.ones(S, bool)          # no QB ranked above plays in this sim
            for j in q:
                avail[:, j] &= none_yet
                none_yet &= ~avail[:, j]
    yards = {k: pool[k].to_numpy(float) for k in BONUS_YARDS if k in pool}
    out = np.zeros((R, S, N), np.float32)
    for r in range(R):
        plays = br.plays[r][:, tix] & has[None, :] & avail
        z = (a * br.u[r][:, tix] + b * br.v[r][:, tix] + c * rng.standard_normal((S, N)))
        mult = np.clip((half + br.edge[r][:, tix] / 2) / cur[None, :], lo, hi)
        mean = m0[None, :] * mult
        base = marginal_quantile(ndtr(z), mean, cv[None, :], p_game[None, :])
        ratio = np.where(m0 > 0, base / np.where(m0 > 0, m0, 1.0), 0.0)
        pts = base + total_bonus({k: ratio * v[None, :] for k, v in yards.items()}, scoring)
        out[r] = np.where(plays, pts, 0.0)
    return out


# --------------------------------------------------------------------------- #
# objective
# --------------------------------------------------------------------------- #

class TournamentObjective:
    """Expected prize of a roster per sim, as a multiple of the entry fee (see module docstring)."""

    def __init__(self, RP: np.ndarray, positions: np.ndarray, contest: Contest, tour: Tournament, cfg: dict,
                 chunk: int = 500):
        self.RP, self.pos, self.c, self.t = RP, positions, contest, tour
        self.G = int(cfg.get("score_grid_max", 320))
        self.smooth = float(cfg.get("score_smooth", 1.5))
        self.tail_q = float(cfg.get("tail_quantile", 0.9))
        self.beta_floor = float(cfg.get("tail_min_scale", 2.0))
        self.chunk = chunk
        self.F = None                    # (R, S, G + 2) opponent CDF on the grid
        self.n_fields = 1
        self.label = "expected prize / entry fee"
        self.field_rates = None
        # The list is optimized on payouts capped at the prize for the top `prize_cap_frac` of the
        # final: a handful of $1M-$100k places would otherwise decide the objective through a few
        # sims' tails (train 3.2x, held-out 1.2x). report() uses the real payouts.
        frac = cfg.get("prize_cap_frac", 0.01)
        self.cap = tour.prize_at(max(1, int(np.ceil(frac * tour.sizes[-1])))) if frac else None
        if self.cap is not None:
            self.label = f"expected prize / entry fee, prizes capped at ${self.cap:,.0f} while optimizing"

    # ---- opponent distributions
    def _cdf(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """(C, M) scores and weights -> (C, G + 2) mass below each grid point 0..G+1.
        Below the weighted tail_q quantile u: the weighted histogram, lightly smoothed. Above it an
        exponential tail, P(X > y) = P(X > u) exp(-(y - u) / beta) with beta the weighted mean
        excess over u: the top of a final of ~1000 lies beyond the simulated field's sample, so
        it is extrapolated, not read off a handful of rosters."""
        C, M = x.shape
        G = self.G
        bins = np.clip(np.floor(x), 0, G).astype(np.int64)
        h = np.bincount((np.arange(C)[:, None] * (G + 1) + bins).ravel(), weights=w.ravel(),
                        minlength=C * (G + 1)).reshape(C, G + 1)
        if self.smooth > 0:
            h = gaussian_filter1d(h, self.smooth, axis=1, mode="constant")
        tot = h.sum(1, keepdims=True)
        F = np.concatenate([np.zeros((C, 1)), np.cumsum(h, 1)], 1) / np.where(tot > 0, tot, 1.0)
        # exponential tail above the weighted tail_q quantile
        o = np.argsort(x, axis=1)
        xs = np.take_along_axis(x, o, axis=1).astype(np.float64)
        ws = np.take_along_axis(w, o, axis=1)
        wt = ws.sum(1, keepdims=True)
        cw = np.cumsum(ws, 1) / np.where(wt > 0, wt, 1.0)
        k = np.minimum((cw < self.tail_q).sum(1), M - 1)
        rows = np.arange(C)
        u = xs[rows, k]
        above = xs > u[:, None]
        pu = (ws * above).sum(1) / np.where(wt[:, 0] > 0, wt[:, 0], 1.0)
        ex = (ws * (xs - u[:, None]) * above).sum(1) / np.maximum((ws * above).sum(1), 1e-300)
        beta = np.maximum(ex, self.beta_floor)
        g = np.arange(G + 2)[None, :]
        tail = 1.0 - pu[:, None] * np.exp(-(g - u[:, None]) / beta[:, None])
        F = np.where(g > u[:, None], np.maximum(tail, F * 0 + (1.0 - pu[:, None])), F)
        return F.astype(np.float32)

    def G_of(self, r: int, sims: np.ndarray, y: np.ndarray) -> np.ndarray:
        """P(random opponent alive in round r scores below y), (len(sims), M)."""
        F = self.F[r][sims]
        yc = np.clip(np.asarray(y, np.float64), 0, self.G + 0.999)
        g = np.floor(yc).astype(np.int64)
        fr = yc - g
        lo = np.take_along_axis(F, g, axis=1)
        hi = np.take_along_axis(F, g + 1, axis=1)
        return lo + fr * (hi - lo)

    def fit(self, fields: list, pods: dict) -> None:
        R, S, _ = self.RP.shape
        self.n_fields = len(fields)
        wsum = sum(f.weight for f in fields)
        ros, wt = [], []
        for f in fields:
            x = pods[f.name]
            x = x[(x >= 0).sum(1) == self.c.roster_size]
            ros.append(x)
            wt.append(np.full(len(x), f.weight / wsum / max(len(x), 1)))
        ros = np.vstack(ros)
        wt = np.concatenate(wt)
        self.F = np.zeros((R, S, self.G + 2), np.float32)
        alive = np.zeros((R, len(ros)))
        ess = np.zeros(R)
        for a in range(0, S, self.chunk):
            sims = np.arange(a, min(a + self.chunk, S))
            w = np.broadcast_to(wt[None, :], (len(sims), len(ros))).copy()
            for r in range(R):
                alive[r] += w.sum(0)
                ess[r] += float(((w.sum(1) ** 2) / np.maximum((w ** 2).sum(1), 1e-300)).sum())
                x = roster_scores(self.RP[r][sims], ros, self.pos, self.c)
                self.F[r][sims] = self._cdf(x, w)
                if r < R - 1:
                    q = 1.0 - self.G_of(r, sims, x)
                    k, adv = self.t.sizes[r], self.t.advance[r]
                    w = w * bdtr(adv - 1, k - 1, q)
        self.field_rates = (alive / S / wt[None, :]).mean(1) if len(wt) else None
        self.ess = ess / S                 # effective number of field rosters behind each round's opponents

    # ---- my rosters
    def rounds(self, rosters: np.ndarray, sims: np.ndarray, cap: float | None = None) -> dict:
        """Per sim and roster: probability of reaching each round and expected prize (fee multiples),
        each prize capped at `cap` dollars when given."""
        R = self.RP.shape[0]
        reach = np.ones((len(sims), len(rosters)))
        ev = np.zeros_like(reach)
        out = {"reach": []}
        for r in range(R):
            out["reach"].append(reach.copy())
            y = roster_scores(self.RP[r][sims], rosters, self.pos, self.c)
            q = np.clip(1.0 - self.G_of(r, sims, y), 0.0, 1.0)
            n = self.t.sizes[r] - 1
            for lo, hi, prize in self.t.payouts.get(r, []):
                p = bdtr(hi - 1, n, q) - (bdtr(lo - 2, n, q) if lo >= 2 else 0.0)
                ev += reach * (prize if cap is None else min(prize, cap)) * p
            if r < R - 1:
                reach = reach * bdtr(self.t.advance[r] - 1, n, q)
            else:
                out["win"] = reach * (1.0 - q) ** n
        out["ev"] = ev / self.t.entry_fee
        return out

    def sim_values(self, rosters: np.ndarray, sims: np.ndarray) -> np.ndarray:
        ev = self.rounds(rosters, sims, self.cap)["ev"]
        return np.broadcast_to(ev[None], (self.n_fields,) + ev.shape)

    def report(self, rosters: np.ndarray, sims: np.ndarray) -> dict:
        o = self.rounds(rosters, sims)
        oc = self.rounds(rosters, sims, self.cap)["ev"] if self.cap is not None else o["ev"]
        return {"expected_return": round(float(o["ev"].mean()), 4),
                "expected_return_capped": round(float(oc.mean()), 4),
                **{f"p_reach_{k}": round(float(x.mean()), 5) for k, x in zip(["wc", "div", "conf", "sb"], o["reach"])},
                "p_win": round(float(o["win"].mean()), 7)}


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #

PLAYER_FIELDS = ["name", "short_name", "team", "position", "injury_status", "injury_type", "p_play", "mean",
                 "p50", "p90", "p99", "round_means", "team_make", "team_bye", "team_games", "team_sb",
                 "ecr_rank", "field_adp", "dk_adp", "proj_rank", "pre_rank", "tier", "pos_tier", "value",
                 "my_share", "my_median_pick", "field_drafted", "proj_week", "cv"]


def window(contest: Contest, now: datetime) -> tuple[bool, float]:
    pc = contest.raw["playoffs"]
    lock = datetime.fromisoformat(pc["lock_utc"]).timestamp()
    start = datetime.fromisoformat(pc.get("start_utc", "1970-01-01T00:00:00+00:00")).timestamp()
    return start <= now.timestamp() < lock, lock


def inputs(full: pd.DataFrame, norm_meta: dict, priors: dict, data_dir: Path, now: datetime, offers=None,
           fut_info=None, seed: int | None = None, fixed_adp: dict | None = None, write_cache: bool = True) -> dict:
    """Everything a list is optimized from: team futures, bracket, pool, per-round sims, field ADP.
    fixed_adp (player id -> field ADP rank): reuse a build's field and pool (ranker.variants)."""
    contest = load_contest(CONTEST)
    pc = priors["playoffs"]
    season, week = int(norm_meta["season"]), int(norm_meta["week"])
    warnings = [w for w in norm_meta.get("warnings", []) if "betting" not in w] + contest_warnings(contest)
    if offers is None:
        offers, fut_info = futures.refresh(season, pc, priors.get("market", {}), data_dir,
                                           games=norm_meta.get("games"))
        if "rejected" in (fut_info.get("reused") or ""):
            warnings.append(f"team futures: {fut_info['reused']}; using {fut_info['file']}")
    tdf = futures.teams(offers)
    seed = slate_seed(priors["sim"]["seed"], season, week, CONTEST, SLATE) if seed is None else seed
    S = int(pc.get("n_sims", 6000))
    br, bmeta = bracket.build(tdf, pc, S, seed, contest.raw["playoffs"].get("seeds") or None)
    rows = base_cache(data_dir, full, season, week, int(pc.get("base_cache_weeks", 4)), write=write_cache,
                      injuries=norm_meta.get("injuries"))
    pool = playoff_pool(rows, contest, priors)
    RP = round_points(pool, br, contest.scoring, priors, current_implied(norm_meta, tdf), seed + 11)
    lock = window(contest, now)[1]
    slate = Slate(SLATE, "Playoffs", frozenset(pool["team"]), int(lock), int(lock))
    try:
        adp_file = dk_adp.load(data_dir, SLATE)
    except dk_adp.ADPError as e:
        adp_file = None
        warnings.append(f"DK ADP file for playoffs unreadable: {e}")
    from .build import real_adp
    # keep players of teams that can make the playoffs, and anyone the field drafts (DK ADP)
    live = set(tdf.index[tdf["p_make"] >= float(pc.get("min_p_make", 0.005))])
    keep = pool["team"].isin(live).to_numpy().copy()
    if fixed_adp is not None:
        keep = pool.index.isin(list(fixed_adp)).copy()
    elif adp_file is not None:
        dk, _ = adp_file
        rows_dk = dk_adp.match(dk, pool)
        keep |= rows_dk.map(lambda r: pd.notna(r) and pd.notna(dk.loc[int(r), "ADP"])).to_numpy(bool)
    pool, RP = pool[keep].copy(), RP[:, :, keep]
    P = RP.sum(0)
    model_adp = field_adp(pool, P.mean(0), contest)
    real = None if fixed_adp is not None else real_adp(pool, slate, adp_file, model_adp, warnings, max_age_s=None)
    if real and adp_file and now.timestamp() - adp_file[1].get("uploaded_ts", 0) > 7 * 86400:
        warnings.append("DK ADP file is more than a week old; ADP moves as teams clinch: upload a fresh one")
    adp = (np.array([fixed_adp[i] for i in pool.index], float) if fixed_adp is not None
           else real[0] if real else model_adp)
    return {"contest": contest, "pc": pc, "season": season, "week": week, "warnings": warnings, "tdf": tdf,
            "br": br, "bmeta": bmeta, "pool": pool, "RP": RP, "P": P, "adp": adp, "real": real, "seed": seed,
            "S": S, "fut_info": fut_info, "slate": slate}


def field_check(obj: "TournamentObjective", ap, tour: Tournament, n: int = 400) -> dict:
    """The simulated field's own expected return (weighted over field models) next to what the
    prize pool pays an average entry. Far apart = the opponent model is off (mostly its tail)."""
    S = obj.RP.shape[1]
    sims = np.arange(S // 2, S)
    tot = wsum = 0.0
    for f in ap.fields:
        ros = ap.pods[f.name]
        ros = ros[(ros >= 0).sum(1) == obj.c.roster_size][:n]
        if len(ros):
            tot += f.weight * obj.report(ros, sims)["expected_return"]
            wsum += f.weight
    return {"field_return": round(tot / max(wsum, 1e-9), 4),
            "target": round(tour.prize_pool / max(tour.entries * tour.entry_fee, 1e-9), 4)}


def sb_tilt_order(adp: np.ndarray, p_sb: np.ndarray, beta: float, depth: int = 72) -> np.ndarray:
    """A field drafter who moves Super Bowl favourites up DK's board: key = ADP / (1 + beta x
    (p - p_bar)), p = P(the player's team plays the Super Bowl), p_bar its mean over the players
    in ADP's first `depth` picks; re-ranked to ADP-like ranks. beta 1: a team at +0.28 over the
    mean (SF) has its players taken at 0.78x their ADP, one at -0.07 (DET) at 1.08x."""
    a = np.asarray(adp, float)
    fin = np.isfinite(a)
    top = fin & (a <= depth)
    pbar = float(p_sb[top].mean()) if top.any() else float(p_sb.mean())
    key = np.where(fin, a / np.maximum(1.0 + beta * (p_sb - pbar), 0.2), np.inf)
    out = np.empty(len(a))
    order = np.lexsort((a, key))
    out[order] = np.arange(1, len(a) + 1)
    return np.where(fin, out, a)


def optimize_for(ctx: dict, priors: dict, tour: Tournament, prev=None, log=None, time_budget_s=None,
                 real_adp_used: bool | None = None):
    """(autopick result, objective) for one tournament."""
    pc = ctx["pc"]
    cfg = {**copy.deepcopy(priors["autopick"]), **pc.get("autopick", {})}
    if time_budget_s is not None:
        cfg["time_budget_s"] = float(time_budget_s)
    pool = ctx["pool"]
    obj = TournamentObjective(ctx["RP"], pool["position"].to_numpy(), ctx["contest"], tour, pc)
    ra = ctx["real"] is not None if real_adp_used is None else real_adp_used
    # players whose team is expected to play almost no playoff games go last: DK's ADP still has
    # some of them in range, and the settle step would otherwise keep them there
    br = ctx["br"]
    games = dict(zip(br.teams, br.plays.sum(0).mean(0)))
    dead = pool["team"].map(lambda t: games.get(t, 0.0)).to_numpy(float) < float(pc.get("demote_games", 0.15))
    sb = dict(zip(br.teams, br.plays[3].mean(0)))
    p_sb = pool["team"].map(lambda t: sb.get(t, 0.0)).to_numpy(float)
    orders = {"adp_sb_tilt": sb_tilt_order(ctx["adp"], p_sb, float(pc.get("sb_tilt", 1.0)))}
    ap = build_list(pool, ctx["P"], ctx["contest"], ctx["adp"], cfg, ctx["seed"] + 1, prev_list=prev, log=log,
                    real_adp=ra, objective=obj, dead=dead, orders=orders)
    return ap, obj, cfg


def build(full: pd.DataFrame, norm_meta: dict, priors: dict, tour: Tournament, out_root: Path | None,
          data_dir: Path, now: datetime, log=None, offers=None, fut_info=None, prev_list_fn=None,
          seed: int | None = None) -> tuple:
    """Returns (players, pts, T, meta, extra, ctx) for the playoffs slate."""
    t0 = time.time()
    from .build import deviations
    ctx = inputs(full, norm_meta, priors, data_dir, now, offers, fut_info, seed)
    contest, pc, season, week = ctx["contest"], ctx["pc"], ctx["season"], ctx["week"]
    warnings, tdf, br, bmeta, pool = ctx["warnings"], ctx["tdf"], ctx["br"], ctx["bmeta"], ctx["pool"]
    RP, P, adp, real, seed, S, fut_info, slate = (ctx[k] for k in ("RP", "P", "adp", "real", "seed", "S",
                                                                    "fut_info", "slate"))
    if not tour.verified:
        warnings.append(f"tournament '{tour.label}': contest sizes and prizes not verified against DK "
                        "(contests/dk_playoff_best_ball.yaml)")
    prev = prev_list_fn(pool) if prev_list_fn else None
    ap, obj, cfg = optimize_for(ctx, priors, tour, prev, log)

    summ = bracket.summary(br, tdf)
    df = pool.copy()
    df["mean"] = P.mean(0)
    for q in (50, 90, 99):
        df[f"p{q}"] = np.percentile(P, q, axis=0)
    rm = RP.mean(1)
    df["round_means"] = [[round(float(x), 2) for x in rm[:, j]] for j in range(len(pool))]
    df["p_play"] = 1.0 - df["p_out"]
    for col, src in (("team_make", "sim_make"), ("team_bye", "sim_bye"), ("team_games", "exp_games"),
                     ("team_sb", "sim_champ")):
        df[col] = df["team"].map(summ[src]).astype(float)
    df["field_adp"] = adp.astype(int)
    df["dk_adp"] = real[1] if real else np.nan
    df["proj_rank"] = value_order(P.mean(0), pool, contest).astype(int)
    df = df.join(ap.table).sort_values("pre_rank")
    cols = list(df.index)
    n_pub = min(int(pc.get("n_publish", S)), S)
    pts = P[:n_pub, [pool.index.get_loc(i) for i in cols]]
    T = np.zeros(n_pub, np.float32)
    players = df[[c for c in PLAYER_FIELDS if c in df.columns]]

    card = ap.scorecard
    card["objective"] = obj.label
    if obj.field_rates is not None:
        card["field_reach"] = {k: round(float(x), 5) for k, x in zip(["wc", "div", "conf", "sb"], obj.field_rates)}
    card["field_check"] = field_check(obj, ap, tour)
    card["field_check"]["effective_opponents"] = [round(float(x), 1) for x in obj.ess]
    extra = {}
    if real:
        _, _, rws, dk, info = real
        extra["dk_rankings.csv"] = dk_adp.rankings_csv(dk, rws, ap.table["pre_rank"].to_numpy())
        extra["dk_template.json"] = dk_adp.template_json(dk, rws)
    if card["published"] not in ("optimized", "previous"):
        warnings.append(f"optimized list did not beat the {card['published']} baseline on held-out drafts; "
                        f"published the {card['published']} order")
    card["deviations"] = deviations(df)
    teams_out = summ.join(tdf[["name", "conference", "division", "W", "L", "T", "p_make", "p_div", "p_conf", "p_sb",
                               "source"]])
    teams_out["rating"] = teams_out.index.map(lambda t: bmeta["ratings"].get(t))
    teams_out = teams_out[teams_out["p_make"] > 0].sort_values("sim_champ", ascending=False)
    f0 = cfg["fields"][0]
    meta = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "build_seconds": round(time.time() - t0, 1),
        "season": season, "week": week,
        "kind": "playoffs",
        "contest": {"name": contest.name, "label": contest.label, "verified": contest.verified,
                    "pod_size": contest.pod_size, "rounds": contest.rounds,
                    "slots": [{"name": s.name, "eligible": sorted(s.eligible), "multiplier": s.multiplier}
                              for s in contest.slots],
                    "bench": contest.bench, "lineup_mode": contest.lineup_mode, "min_teams": contest.min_teams,
                    "max_per_position": contest.max_per_position,
                    "positions": list(contest.positions), "scoring": contest.scoring},
        "tournament": tour.describe(),
        "slate": {"id": slate.id, "label": "Playoffs", "teams": sorted(slate.teams), "lock_ts": slate.lock_ts,
                  "last_kickoff_ts": slate.lock_ts},
        "adp_method": ("DraftKings ADP from the uploaded pre-draft rankings file; players without one follow "
                       "in model order (" + ADP_METHOD + ")") if real else ADP_METHOD,
        "dk_adp": ({k: v for k, v in real[4].items()} if real else None),
        "field_model": {"adp_noise_sd": float(f0["sd"]), "adp_noise_slope": float(f0["slope"]),
                        "models": card["fields"]},
        "rank": {"pre_rank": "list optimized for expected prize in the tournament (fee multiples) when drafted "
                             "top-down, over simulated drafts against an ensemble of field models, simulated "
                             "playoffs and per-round opponents drawn from the field's survivors; checked on "
                             "held-out drafts and sims", **{k: v for k, v in cfg.items() if k != "fields"}},
        "scorecard": card,
        "teams": [{"team": t, **{k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating))
                                                               else v)) for k, v in r.items()}}
                  for t, r in teams_out.iterrows()],
        "bracket": {k: v for k, v in bmeta.items() if k != "ratings"},
        "futures": {k: v for k, v in (fut_info or {}).items()},
        "sim": {"n_sims": S, "seed": seed, "rounds": ROUNDS},
        "live": False,
        "freshness": {**norm_meta.get("freshness", {}), "fetched_utc": norm_meta.get("fetched_utc"),
                      "snapshot": norm_meta.get("snapshot")},
        "warnings": warnings,
        "stale": False,
    }
    ctx.update(objective=obj, ap=ap)
    return players, pts, T, meta, extra, ctx


# Bump when a code change alters what a list is optimized for (objective, field, projections), so
# the next build doesn't hold the last list against the change.
MODEL_VERSION = 8


def model_fp(priors: dict) -> str:
    """Fingerprint of everything that defines a playoff list besides the data: the playoff and
    autopick settings and MODEL_VERSION."""
    import hashlib
    blob = json.dumps({"v": MODEL_VERSION, "playoffs": priors.get("playoffs"), "autopick": priors.get("autopick"),
                       "sim": priors.get("sim")}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def playoff_dir_name(season: int) -> str:
    return f"{season}-{CONTEST}-{SLATE}"


def drop_other_builds(out_root: Path, keep: str) -> list[str]:
    """Remove every other playoff build directory (the per-week ones from before, a past season)."""
    gone = []
    for d in Path(out_root).glob(f"*-{CONTEST}-{SLATE}"):
        if d.is_dir() and d.name != keep:
            shutil.rmtree(d, ignore_errors=True)
            gone.append(d.name)
    return gone


def old_meta(slate_dir: Path) -> dict:
    try:
        return json.loads((Path(slate_dir) / "meta.json").read_text())
    except (OSError, ValueError):
        return {}


def same_settings(slate_dir: Path, tournament: str, st: dict, fp: str | None = None) -> bool:
    """The last published playoffs list was built for this tournament and volatility, and (given
    fp) by the same model: a list from another model is not reused as a start or held against
    the new one."""
    m = old_meta(slate_dir)
    old = m.get("settings") or {}
    return ((old.get("tournament") or {}).get("value") == tournament
            and (old.get("volatility") or {}).get("value") == st["volatility"]
            and (fp is None or m.get("model_fp") == fp))


def run(from_snapshot=None, out_root: Path | None = None, now: datetime | None = None, priors: dict | None = None,
        data_dir: Path | None = None, tournament: str | None = None, allow_locked: bool = False,
        ingested=None, log=None) -> list[str]:
    from .build import previous_list
    from .ingest import ingest
    contest = load_contest(CONTEST)
    now = now or datetime.now(timezone.utc)
    out_root = Path(out_root or ROOT / "out")
    data_dir = Path(data_dir or ROOT / "data")
    open_, lock = window(contest, now)
    if not open_ and not allow_locked:
        print(f"skip playoffs: outside the draft window (locks {datetime.fromtimestamp(lock, timezone.utc).isoformat()})")
        return []
    st = settings_mod.defaults()
    priors = settings_mod.apply(priors or load_priors(), st)
    tours = load_tournaments(contest)
    tour = next((t for t in tours if t.id == tournament), tours[0])
    full, norm_meta, _snap = ingested or ingest(None, None, from_snapshot, priors)
    # one playoff build per season, rebuilt in place each week (the contest spans the postseason)
    name = playoff_dir_name(norm_meta["season"])
    log = log or (lambda m: print(f"[{name}] {m}", flush=True))
    fp = model_fp(priors)
    prev_fp = old_meta(Path(out_root or ROOT / "out") / name).get("model_fp")
    if prev_fp and prev_fp != fp:
        log(f"model changed since the last build ({prev_fp} -> {fp}): its list is not reused")
    players, pts, T, meta, extra, ctx = build(
        full, norm_meta, priors, tour, out_root, data_dir, now, log=log,
        prev_list_fn=lambda pool: previous_list(out_root, name, pool) if same_settings(out_root / name, tour.id, st, fp) else None)
    schema = settings_mod.playoff_schema(tours)
    meta["tournaments"] = [t.describe() for t in tours]
    meta["model_fp"], meta["prev_model_fp"] = fp, prev_fp
    meta["settings"] = {"tournament": {"value": tour.id, "label": tour.label},
                        "volatility": settings_mod.describe(st)["volatility"]}
    meta["settings_schema"] = {k: {"label": v["label"], "def": v["default"], "options": v["options"]}
                               for k, v in schema.items()}
    path = publish_slate(out_root, name, players, pts, T, meta, extra)
    for d in drop_other_builds(out_root, name):
        log(f"removed old build {d}")
    update_index(out_root, {
        "dir": name, "label": contest.label, "contest": contest.name, "slate": SLATE,
        "season": norm_meta["season"], "week": norm_meta["week"], "lock_ts": meta["slate"]["lock_ts"],
        "built_utc": meta["built_utc"], "verified": contest.verified, "n_players": int(pts.shape[1]),
        "n_sims": int(pts.shape[0]), "warnings": len(meta["warnings"]), "stale": False, "kind": "playoffs"})
    ho = meta["scorecard"]["held_out"]
    print(f"built {name}: {pts.shape[1]} players in {meta['build_seconds']} s; published "
          f"{meta['scorecard']['published']} list; held-out expected return (capped / full) "
          + ", ".join(f"{k} {v['p_top1'] / 100:.3f}x / {v.get('report', {}).get('expected_return', float('nan')):.3f}x"
                      for k, v in ho.items()))
    return [str(path)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--tournament")
    ap.add_argument("--allow-locked", action="store_true")
    a = ap.parse_args(argv)
    try:
        run(a.from_snapshot, a.out, tournament=a.tournament, allow_locked=a.allow_locked)
    except (FPError, IngestError) as e:
        print(f"playoffs build failed: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
