"""Field model: ADP, simulated pods, leaderboard threshold.

Field ADP: within each position keep ECR order; give the k-th ranked player the
k-th highest simulated mean at that position, subtract the position's
replacement level and sort everyone by that value over replacement.
Replacement level = the first player a full pod leaves undrafted at that position
(replacement_counts): every dedicated slot takes its position; every multi-position
slot (FLEX) takes the best remaining eligible player by mean; bench spots take the
best remaining player among the multi-position slots' positions (a backup QB or TE-only
spot covers one slot; RB/WR depth covers several). Battle Royale, week 14 main:
QB 6, RB 15, WR 15, TE 6 of 42 picks (primetime: QB 6, RB 10, WR 18, TE 8).
Raw points would rank every starting QB first and the field would draft two
QBs on 9 of 10 rosters. (The API has no 1-QB overall ranking; see
docs/PHASE0_FINDINGS.md.)

Simulated drafts (field pods, my autopick drafts) run in autopick.Engine. This module
also scores rosters: best-ball totals per sim, batched by position pattern.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contest import Contest
from .lineup import best_lineup

ADP_METHOD = ("positional ECR order merged across positions by simulated mean over replacement "
              "(replacement = first player a full pod leaves undrafted: dedicated slots, then FLEX and "
              "bench filled by best remaining mean among flex positions); FantasyPros has no 1-QB overall ECR")


def replacement_counts(contest: Contest, vals: dict[str, np.ndarray]) -> dict[str, int]:
    """How many players of each position a full pod rosters. vals[pos] = projected means at
    that position, best first. The count is also the 0-based index of the replacement player."""
    P = contest.pod_size
    count = {p: 0 for p in contest.positions}
    avail = {p: len(vals.get(p, ())) for p in contest.positions}

    def take(pos, n):
        k = min(n, avail[pos] - count[pos])
        count[pos] += max(k, 0)

    def best_of(eligible):
        cands = [(vals[p][count[p]], p) for p in eligible if p in vals and count[p] < avail[p]]
        return max(cands)[1] if cands else None

    multi = [s for s in contest.slots if len(s.eligible) > 1]
    for s in contest.slots:
        if len(s.eligible) == 1:
            take(next(iter(s.eligible)), P)
    for _ in range(P):
        for s in multi:
            p = best_of(s.eligible)
            if p:
                take(p, 1)
    bench_pos = sorted(set().union(*(s.eligible for s in multi))) if multi else list(contest.positions)
    for _ in range(P * contest.bench):
        p = best_of(bench_pos)
        if p:
            take(p, 1)
    return count


def field_adp(pool: pd.DataFrame, sim_mean: np.ndarray, contest: Contest) -> np.ndarray:
    """Overall ADP rank (1 = first) for pool rows, in pool order."""
    df = pool[["position", "ecr_rank", "p_play"]].copy()
    df["sim_mean"] = sim_mean
    df["value"] = 0.0
    live = df["p_play"] > 0
    vals = {pos: np.sort(g.loc[live[g.index], "sim_mean"].to_numpy())[::-1] for pos, g in df.groupby("position")}
    repl_n = replacement_counts(contest, vals)
    for pos, g in df.groupby("position"):
        order = g.sort_values(["ecr_rank"]).index
        allv = np.sort(g["sim_mean"].to_numpy())[::-1]
        v = vals.get(pos, allv)
        if len(v) == 0:
            v = allv
        repl = v[min(repl_n.get(pos, 0), len(v) - 1)]
        df.loc[order, "value"] = allv - repl
    # certain scratches go last regardless of rank
    df.loc[df["p_play"] <= 0, "value"] = -1e9
    ranked = df.sort_values(["value", "ecr_rank"], ascending=[False, True]).index
    adp = pd.Series(np.arange(1, len(df) + 1), index=ranked)
    return adp.reindex(pool.index).to_numpy()


def snake_picks(contest: Contest, slot: int) -> list[int]:
    """Overall pick numbers (1-based) of a draft slot (0-based)."""
    P = contest.pod_size
    return [r * P + (slot if r % 2 == 0 else P - 1 - slot) + 1 for r in range(contest.rounds)]


# --------------------------------------------------------------------------- #
# batched roster scoring
# --------------------------------------------------------------------------- #

def _fast_ok(contest: Contest) -> bool:
    return contest.is_laminar() and all(s.multiplier == 1.0 for s in contest.slots) \
        and contest.lineup_mode == "best_ball"


# compare-exchange networks for small widths (much faster than np.sort on many tiny rows)
_NETWORKS = {1: [], 2: [(0, 1)], 3: [(0, 1), (1, 2), (0, 1)], 4: [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)],
             5: [(0, 1), (3, 4), (2, 4), (2, 3), (0, 3), (0, 2), (1, 4), (1, 3), (1, 2)]}


def sort_desc(b: np.ndarray) -> np.ndarray:
    """Sort the last axis in descending order."""
    w = b.shape[-1]
    if w not in _NETWORKS:
        return -np.sort(-b, axis=-1)
    cols = [b[..., k] for k in range(w)]
    for i, j in _NETWORKS[w]:
        hi = np.maximum(cols[i], cols[j])
        cols[j] = np.minimum(cols[i], cols[j])
        cols[i] = hi
    return np.stack(cols, axis=-1)


def group_best(x: np.ndarray, pattern: tuple, contest: Contest) -> np.ndarray:
    """Best-ball totals for x (..., R) whose columns follow `pattern` (positions,
    grouped). Equivalent to the greedy solver for laminar, unit-multiplier
    configs: dedicated slots take the top of their position, then each multi-
    position slot (narrowest first) takes the best remaining head."""
    lead = x.shape[:-1]
    blocks = {}
    for p in contest.positions:
        cols = [k for k, q in enumerate(pattern) if q == p]
        if cols:
            blocks[p] = sort_desc(x[..., cols[0]:cols[-1] + 1])
    total = np.zeros(lead, np.float32)
    ptr = {}
    flex = []
    for s in sorted(contest.slots, key=lambda s: len(s.eligible)):
        if len(s.eligible) == 1:
            (p,) = tuple(s.eligible)
            if p in blocks:
                k = ptr.get(p, 0)
                if k < blocks[p].shape[-1]:
                    total += blocks[p][..., k]
                    ptr[p] = k + 1
        else:
            flex.append(s)
    if flex:
        heads = {p: np.full(lead, ptr.get(p, 0), np.int64) for p in blocks}
        for s in flex:
            cands, names = [], []
            for p in s.eligible:
                if p not in blocks:
                    continue
                b, h = blocks[p], heads[p]
                ok = h < b.shape[-1]
                v = np.take_along_axis(b, np.minimum(h, b.shape[-1] - 1)[..., None], axis=-1)[..., 0]
                cands.append(np.where(ok, v, -np.inf))
                names.append(p)
            if not cands:
                continue
            c = np.stack(cands, axis=-1)
            j = c.argmax(axis=-1)
            v = np.take_along_axis(c, j[..., None], axis=-1)[..., 0]
            fin = np.isfinite(v)
            total += np.where(fin, v, 0).astype(np.float32)
            for k, p in enumerate(names):
                heads[p] += (fin & (j == k)).astype(np.int64)
    return total


def roster_scores(points: np.ndarray, rosters: np.ndarray, positions: np.ndarray, contest: Contest,
                  max_elems: int = 6_000_000) -> np.ndarray:
    """(S, M) best-lineup totals for M rosters (rows of pool indices, -1 = empty).
    Rosters are grouped by position pattern so each group shares one eligibility map."""
    S = points.shape[0]
    M = len(rosters)
    out = np.zeros((S, M), np.float32)
    fast = _fast_ok(contest)
    order_key = {p: k for k, p in enumerate(contest.positions)}
    canon = []
    for r in rosters:
        members = sorted((i for i in r if i >= 0), key=lambda i: (order_key[positions[i]], i))
        canon.append(members)
    groups: dict = {}
    for m, members in enumerate(canon):
        groups.setdefault(tuple(positions[i] for i in members), []).append(m)
    for pat, ms in groups.items():
        R = len(pat)
        if R == 0:
            continue
        idx = np.array([canon[m] for m in ms])                 # (G, R)
        chunk = max(1, max_elems // (S * R))
        for a in range(0, len(ms), chunk):
            sub = idx[a:a + chunk]
            if fast:
                tot = group_best(points[:, sub], pat, contest)   # (S, G)
            else:
                x = points[:, sub].reshape(S * len(sub), R)
                tot = best_lineup(x, list(pat), contest).reshape(S, len(sub))
            out[:, np.array(ms[a:a + chunk])] = tot
    return out
