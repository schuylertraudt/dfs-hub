"""Simulated NFL playoffs from team futures (futures.teams).

Per simulation:
  field     each division's winner drawn from p_div; three wild cards per conference drawn
            without replacement (Gumbel top-k) from weights fitted so each team's wild-card rate
            matches p_wc. A `seeds` override (after Week 18) fixes the field instead.
  seeding   division winners take seeds 1-4, wild cards 5-7, by projected wins: current W + T/2
            plus the games left at the team's rating-implied win rate, with noise for the games
            not yet played.
  bracket   Wild Card 2v7, 3v6, 4v5 (seed 1 bye); Divisional 1 v lowest seed left, other two;
            conference final; Super Bowl at a neutral site. Higher seed at home.
  games     margin = (r_a - r_b + hfa if a is home) + sigma x (c (u_a - u_b) / sqrt 2 + sqrt(1 - c^2) e),
            u = each team's offense factor that game (also drives its players' points), e noise.
            So P(a wins) = Phi((r_a - r_b + hfa) / sigma) and teams win when their offense hits.

Ratings r (points) are fitted so each team's simulated conference-title rate matches p_conf
(fit_ratings). The Super Bowl market is not fitted; meta compares it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROUND_NAMES = ["Wild Card", "Divisional", "Conference", "Super Bowl"]


@dataclass
class Bracket:
    teams: list                     # team codes, column order of every (S, T) array
    plays: np.ndarray               # (4, S, T) bool: team plays a game that round
    u: np.ndarray                   # (4, S, T) float32 offense factor (0 where not playing)
    v: np.ndarray                   # (4, S, T) float32 passing-game factor
    edge: np.ndarray                # (4, S, T) float32 expected margin vs that opponent (points, home edge in)
    seed: np.ndarray                # (S, T) int8 seed 1-7, 0 = missed the playoffs
    champ: np.ndarray               # (S,) team index of the Super Bowl winner
    meta: dict = field(default_factory=dict)


def _gumbel_topk(logw: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """(S, n) log weights -> (S, n) bool, k chosen per row without replacement."""
    g = logw - np.log(-np.log(rng.uniform(1e-12, 1.0, logw.shape)))
    kth = -np.partition(-g, k - 1, axis=1)[:, k - 1:k]
    return g >= kth


class Sampler:
    def __init__(self, df: pd.DataFrame, cfg: dict):
        self.df = df
        self.cfg = cfg
        self.teams = list(df.index)
        self.T = len(self.teams)
        self.conf = df["conference"].to_numpy()
        self.divs = [np.nonzero((df["division"] == d).to_numpy())[0] for d in sorted(df["division"].unique())]
        self.sigma = float(cfg.get("margin_sd", 13.5))
        self.hfa = float(cfg.get("home_edge", 1.5))
        self.c = float(cfg.get("offense_margin_corr", 0.85))
        self.logw = np.where(df["p_wc"].to_numpy() > 0, np.log(np.maximum(df["p_wc"].to_numpy(), 1e-300)), -np.inf)
        self.r = np.zeros(self.T)
        self.fixed = None                       # {team: seed} override

    # ------------------------------------------------------------------ field
    def field(self, S: int, rng: np.random.Generator) -> np.ndarray:
        """(S, T) seed 1-7 or 0."""
        df, T = self.df, self.T
        if self.fixed:
            seed = np.zeros((S, T), np.int8)
            for t, k in self.fixed.items():
                seed[:, self.teams.index(t)] = int(k)
            return seed
        divwin = np.zeros((S, T), bool)
        pdv = df["p_div"].to_numpy()
        for idx in self.divs:
            p = pdv[idx] / pdv[idx].sum()
            pick = np.minimum((rng.uniform(size=(S, 1)) > np.cumsum(p)[None, :]).sum(1), len(idx) - 1)
            divwin[np.arange(S), idx[pick]] = True
        wc = np.zeros((S, T), bool)
        for cf in ("AFC", "NFC"):
            idx = np.nonzero(self.conf == cf)[0]
            lw = np.where(divwin[:, idx], -np.inf, self.logw[idx][None, :])
            wc[:, idx] = _gumbel_topk(lw, 3, rng) & np.isfinite(lw)
        g = df["games_left"].to_numpy(float)
        pw = ndtr(self.r / self.sigma)
        wins = (df["W"] + 0.5 * df["T"]).to_numpy(float) + g * pw
        key = wins[None, :] + np.sqrt(g * 0.25)[None, :] * rng.standard_normal((S, T)) + 1e-3 * rng.standard_normal((S, T))
        seed = np.zeros((S, T), np.int8)
        for cf in ("AFC", "NFC"):
            idx = np.nonzero(self.conf == cf)[0]
            for grp, base in ((divwin, 0), (wc, 4)):
                k = np.where(grp[:, idx], key[:, idx], -np.inf)
                order = np.argsort(-k, axis=1)
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.arange(len(idx))[None, :].repeat(S, 0), axis=1)
                seed[:, idx] = np.where(grp[:, idx], base + 1 + rank, seed[:, idx])
        return seed

    def fit_wildcards(self, S: int = 20000, iters: int = 30, seed: int = 1) -> float:
        """Adjust wild-card weights until each team's simulated wild-card rate matches p_wc."""
        target = self.df["p_wc"].to_numpy()
        err = 0.0
        live = target > 0
        for _ in range(iters):
            sd = self.field(S, np.random.default_rng(seed))
            got = (sd >= 5).mean(0)
            err = float(np.abs(got - target)[live].max()) if live.any() else 0.0
            if err < 0.004:
                break
            self.logw = np.where(live, self.logw + 0.8 * (np.log(np.clip(target, 1e-4, 1)) - np.log(np.clip(got, 1e-4, 1))),
                                 -np.inf)
        return err

    # ------------------------------------------------------------------ games
    def simulate(self, S: int, rng: np.random.Generator) -> Bracket:
        T = self.T
        seed = self.field(S, rng)
        plays = np.zeros((4, S, T), bool)
        u = np.zeros((4, S, T), np.float32)
        v = np.zeros((4, S, T), np.float32)
        edge = np.zeros((4, S, T), np.float32)
        rows = np.arange(S)
        alive = {}
        for cf in ("AFC", "NFC"):
            idx = np.nonzero(self.conf == cf)[0]
            by_seed = np.full((S, 8), -1, int)
            sc = seed[:, idx]
            for j, t in enumerate(idx):
                k = sc[:, j]
                by_seed[rows[k > 0], k[k > 0]] = t
            alive[cf] = by_seed

        def game(rnd, a, sa, b, sb, neutral=False):
            """a, b: (S,) team indices (a = better seed); returns winner index, its seed."""
            ok = (a >= 0) & (b >= 0)
            a_, b_ = np.where(ok, a, 0), np.where(ok, b, 0)
            d = self.r[a_] - self.r[b_] + (0.0 if neutral else self.hfa)
            ua, ub, e = rng.standard_normal((3, S))
            m = d + self.sigma * (self.c * (ua - ub) / np.sqrt(2) + np.sqrt(1 - self.c ** 2) * e)
            awin = m > 0
            for t, ut, dt in ((a_, ua, d), (b_, ub, -d)):
                plays[rnd, rows[ok], t[ok]] = True
                u[rnd, rows[ok], t[ok]] = ut[ok]
                v[rnd, rows[ok], t[ok]] = rng.standard_normal(ok.sum())
                edge[rnd, rows[ok], t[ok]] = dt[ok]
            w = np.where(awin, a, b)
            ws = np.where(awin, sa, sb)
            return np.where(ok, w, np.where(a >= 0, a, b)), np.where(ok, ws, np.where(a >= 0, sa, sb))

        finalists = {}
        for cf, bs in alive.items():
            ones = np.full(S, 1)
            w1, s1 = game(0, bs[:, 2], ones * 2, bs[:, 7], ones * 7)
            w2, s2 = game(0, bs[:, 3], ones * 3, bs[:, 6], ones * 6)
            w3, s3 = game(0, bs[:, 4], ones * 4, bs[:, 5], ones * 5)
            left = np.stack([s1, s2, s3], 1)
            team_of = {}
            W = np.stack([w1, w2, w3], 1)
            lo = left.argmax(1)            # lowest remaining seed plays the 1 seed
            low_t, low_s = W[rows, lo], left[rows, lo]
            mask = np.ones((S, 3), bool)
            mask[rows, lo] = False
            rest_t = W[mask].reshape(S, 2)
            rest_s = left[mask].reshape(S, 2)
            hi_first = rest_s[:, 0] < rest_s[:, 1]
            ta = np.where(hi_first, rest_t[:, 0], rest_t[:, 1])
            sa = np.where(hi_first, rest_s[:, 0], rest_s[:, 1])
            tb = np.where(hi_first, rest_t[:, 1], rest_t[:, 0])
            sb = np.where(hi_first, rest_s[:, 1], rest_s[:, 0])
            d1, ds1 = game(1, bs[:, 1], ones * 1, low_t, low_s)
            d2, ds2 = game(1, ta, sa, tb, sb)
            first = ds1 < ds2
            c, cs = game(2, np.where(first, d1, d2), np.where(first, ds1, ds2),
                         np.where(first, d2, d1), np.where(first, ds2, ds1))
            finalists[cf] = c
            del team_of
        champ, _ = game(3, finalists["AFC"], np.zeros(S), finalists["NFC"], np.zeros(S), neutral=True)
        return Bracket(self.teams, plays, u, v, edge, seed, champ)

    def fit_ratings(self, S: int = 20000, iters: int = 40, seed: int = 2) -> dict:
        """Ratings so the simulated conference-title rate matches p_conf."""
        target = np.clip(self.df["p_conf"].to_numpy(), 1e-4, 1 - 1e-4)
        live = self.df["p_make"].to_numpy() > 0
        lg = lambda p: np.log(p) - np.log1p(-p)
        err = 1.0
        for _ in range(iters):
            b = self.simulate(S, np.random.default_rng(seed))
            got = np.clip(b.plays[3].mean(0), 0.5 / S, 1 - 0.5 / S)
            err = float(np.abs(got - self.df["p_conf"].to_numpy())[live].max())
            if err < 0.004:
                break
            self.r = np.where(live, self.r + 2.5 * (lg(target) - lg(got)), -20.0)
            self.r = np.clip(self.r - np.mean(self.r[live]), -20, 20)
        return {"max_abs_error_p_conf": round(err, 4)}


def summary(b: Bracket, df: pd.DataFrame) -> pd.DataFrame:
    """Per team: simulated playoff rate, bye rate, rate of playing each round, expected games,
    Super Bowl win rate."""
    out = pd.DataFrame(index=b.teams)
    out["sim_make"] = (b.seed > 0).mean(0)
    out["sim_bye"] = (b.seed == 1).mean(0)
    for k, name in enumerate(["wc", "div", "conf", "sb"]):
        out[f"plays_{name}"] = b.plays[k].mean(0)
    out["exp_games"] = b.plays.sum(0).mean(0)
    out["sim_champ"] = np.bincount(b.champ, minlength=len(b.teams)) / len(b.champ)
    return out


def build(df: pd.DataFrame, cfg: dict, S: int, seed: int, seeds_override: dict | None = None) -> tuple[Bracket, dict]:
    smp = Sampler(df, cfg)
    meta = {}
    if seeds_override:
        smp.fixed = dict(seeds_override)
        meta["field"] = "fixed seeds (override)"
    else:
        meta["wildcard_fit_max_abs_error"] = round(smp.fit_wildcards(), 4)
        meta["field"] = "sampled from futures"
    meta.update(smp.fit_ratings())
    meta["ratings"] = {t: round(float(x), 2) for t, x in zip(smp.teams, smp.r) if df.loc[t, "p_make"] > 0}
    b = smp.simulate(S, np.random.default_rng(seed))
    b.meta = meta
    return b, meta
