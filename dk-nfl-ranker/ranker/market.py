"""Betting-market projections from BettingPros player props, blended into the FP stat line.

Per player prop (over/under on a line):
  p_over   = de-vigged over probability (consensus book, else median over books with both sides)
  counts   (pass TD, INT, receptions): Poisson mean solving P(X > line) = p_over
  volume   (yards, attempts, completions): line + z x cv x line, z = Phi^-1(p_over)
  anytime TD: p = median fair probability over books (else implied x (1 - td_vig)),
           expected TDs = -ln(1 - p), split rush/rec by the FP projection's split
Each market stat is then scaled by k_stat = median(FP / market) over players with both
(lines sit near medians; FP projects means), so the market moves players relative to each
other, not the whole position's scale. Blended stat = (1 - w) x FP + w x k x market.
Players or stats without a market keep the FP number.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import poisson

from .bp_client import PROP_MARKETS

POISSON_STATS = {"pass_td", "pass_int", "rec"}
VOLUME_CV = {"pass_yds": 0.25, "pass_att": 0.15, "pass_cmp": 0.2, "rush_yds": 0.6, "rush_att": 0.35,
             "rec_yds": 0.7}
CHANGED = ["pass_yds", "pass_td", "pass_int", "pass_cmp", "pass_att", "rush_yds", "rush_att", "rush_td",
           "rec", "rec_yds", "rec_td"]


def implied(cost) -> float | None:
    if cost is None:
        return None
    c = float(cost)
    if c == 0:
        return None
    return 100.0 / (c + 100.0) if c > 0 else -c / (-c + 100.0)


def poisson_mean(line: float, p_over: float) -> float:
    """lambda with P(Poisson(lambda) > line) = p_over."""
    k = math.floor(line)            # over = X >= k + 1
    lo, hi = 1e-4, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if poisson.sf(k, mid) < p_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _side(sel: dict) -> dict:
    """book id -> (line, cost, fair)."""
    return {b["book"]: (b["line"], b["cost"], b.get("fair")) for b in sel.get("books", []) if b.get("line") is not None}


def ou_estimate(offer: dict) -> tuple[float, float] | None:
    """(line, de-vigged p_over) for an over/under offer."""
    sides = {s.get("selection"): _side(s) for s in offer.get("selections", [])}
    over, under = sides.get("over") or {}, sides.get("under") or {}
    pairs = []
    for book in set(over) & set(under):
        lo, co, _ = over[book]
        lu, cu, _ = under[book]
        io, iu = implied(co), implied(cu)
        if lo != lu or not io or not iu:
            continue
        pairs.append((book, float(lo), io / (io + iu)))
    if not pairs:
        return None
    cons = [p for p in pairs if p[0] == 0]
    if cons:
        return cons[0][1], cons[0][2]
    line = float(np.median([p[1] for p in pairs]))
    same = [p[2] for p in pairs if p[1] == line] or [p[2] for p in pairs]
    return line, float(np.median(same))


def market_table(offers: list[dict], td_vig: float = 0.15) -> pd.DataFrame:
    """Rows = FP player id, columns = market-implied stat means (NaN where no market)."""
    rows: dict = {}
    for o in offers:
        stat = PROP_MARKETS.get(o.get("market_id"))
        if stat is None:
            continue
        if stat == "anytime_td":
            for s in o.get("selections", []):
                pid = s.get("participant")
                if not pid:
                    continue
                fair = [b["fair"] for b in s.get("books", []) if b.get("fair")]
                if fair:
                    p = float(np.median(fair))
                else:
                    imp = [implied(b["cost"]) for b in s.get("books", []) if implied(b.get("cost"))]
                    if not imp:
                        continue
                    p = float(np.median(imp)) * (1 - td_vig)
                p = min(max(p, 1e-4), 0.95)
                rows.setdefault(int(pid), {})["anytime_td"] = -math.log(1 - p)
            continue
        pid = o.get("player_id")
        if pid is None:
            continue
        est = ou_estimate(o)
        if est is None:
            continue
        line, p = est
        p = min(max(p, 0.02), 0.98)
        if stat in POISSON_STATS:
            v = poisson_mean(line, p)
        else:
            v = max(line * (1 + VOLUME_CV[stat] * float(ndtri(p))), 0.0)
        rows.setdefault(int(pid), {})[stat] = v
    cols = list(dict.fromkeys(v for v in PROP_MARKETS.values()))
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=cols)


def apply_market(table: pd.DataFrame, offers: list[dict] | None, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Blend market stats into the FP stat line. Returns (table, summary)."""
    out = table.copy()
    for c in CHANGED:
        out[f"fp_{c}"] = out[c]
    out["market_stats"] = 0
    if not offers:
        return out, {"used": False, "reason": "no BettingPros data in snapshot"}
    w = float(cfg.get("weight", 0.5))
    mk = market_table(offers, float(cfg.get("td_vig", 0.15)))
    mk = mk[mk.index.isin(out.index)]
    k_lo, k_hi = cfg.get("scale_clamp", [0.8, 1.25])
    scales = {}
    # anytime TD -> rush/rec TDs by FP split
    if "anytime_td" in mk:
        fp_r, fp_c = out["rush_td"].reindex(mk.index).fillna(0), out["rec_td"].reindex(mk.index).fillna(0)
        tot = fp_r + fp_c
        pos = out["position"].reindex(mk.index)
        rush_share = np.where(tot > 0, fp_r / tot.where(tot > 0, 1),
                              np.where(pos == "QB", 1.0, np.where(pos == "RB", 0.8, 0.0)))
        mk["rush_td"] = mk["anytime_td"] * rush_share
        mk["rec_td"] = mk["anytime_td"] * (1 - rush_share)
    n_used = pd.Series(0, index=out.index)
    for stat in CHANGED:
        if stat not in mk:
            continue
        m = mk[stat].dropna()
        if m.empty:
            continue
        fp = out.loc[m.index, stat].astype(float)
        ok = (fp > 0) & (m > 0)
        k = float(np.median(fp[ok] / m[ok])) if ok.sum() >= 5 else 1.0
        k = float(np.clip(k, k_lo, k_hi))
        scales[stat] = round(k, 3)
        out.loc[m.index, stat] = (1 - w) * fp + w * k * m
        n_used[m.index] += 1
    out["market_stats"] = n_used
    covered = int((n_used > 0).sum())
    return out, {"used": True, "weight": w, "players_covered": covered, "offers": len(offers),
                 "scale_vs_fp": scales}


def game_lines(offers: list[dict] | None, events: list[dict] | None) -> list[dict]:
    """Consensus total and home spread per game (stored for reference)."""
    if not offers or not events:
        return []
    ev = {e["id"]: e for e in events}
    out: dict = {}
    for o in offers:
        mid = o.get("market_id")
        if mid not in (2, 3) or o.get("event_id") not in ev:
            continue
        e = ev[o["event_id"]]
        g = out.setdefault(o["event_id"], {"home": e.get("home"), "away": e.get("visitor"),
                                           "kickoff": e.get("scheduled")})
        if mid == 2:
            est = ou_estimate(o)
            if est:
                g["total"] = est[0]
        else:
            for s in o.get("selections", []):
                b = _side(s)
                if 0 in b and s.get("participant") is not None:
                    g.setdefault("spreads", {})[str(s.get("label") or s.get("participant"))] = b[0][0]
    return list(out.values())
