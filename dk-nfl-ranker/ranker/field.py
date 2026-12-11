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

Field pods: pod_size drafters, snake order, each with a private board
ADP + N(0, noise_sd + noise_slope x ADP) picks (real drafters scatter more the
later a player goes); a drafter takes the best available player that keeps
his roster legal (position slots, caps, min_teams) and does not starve the pod:
a pick at a position must leave enough players there for every other drafter's
still-empty dedicated slots (matters in thin pools like Primetime: 6 QBs, 6 drafters).

Threshold: per sim, the (1 - target_percentile) quantile of the field rosters'
best-ball scores.
"""

from __future__ import annotations

from dataclasses import dataclass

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


@dataclass
class FieldDraft:
    rosters: np.ndarray        # (n_pods * pod_size, roster_size) pool column index, -1 = empty
    slot: np.ndarray           # draft slot (0-based) of each roster
    pick_no: np.ndarray        # (n_pods, N) overall pick number when drafted, 0 = undrafted
    short_rosters: int


def snake_picks(contest: Contest, slot: int) -> list[int]:
    """Overall pick numbers (1-based) of a draft slot (0-based)."""
    P = contest.pod_size
    return [r * P + (slot if r % 2 == 0 else P - 1 - slot) + 1 for r in range(contest.rounds)]


def simulate_pods(pool: pd.DataFrame, adp: np.ndarray, contest: Contest, n_pods: int,
                  noise_sd: float, rng: np.random.Generator, me: int | None = None,
                  my_choose=None, noise_slope: float = 0.0) -> FieldDraft:
    """me / my_choose: optional drafter slot controlled by my_choose(legal_indices,
    pick_no, next_pick_no_or_None, taken_mask, my_counts, my_roster) -> pool index."""
    N = len(pool)
    P, R = contest.pod_size, contest.roster_size
    pos_idx = pool["position"].map({p: i for i, p in enumerate(contest.positions)}).to_numpy()
    dedicated = np.array([sum(1 for s in contest.slots if s.eligible == frozenset({p})) for p in contest.positions])
    teams = pool["team"].to_numpy()
    rosters = np.full((n_pods * P, R), -1, int)
    slot = np.tile(np.arange(P), n_pods)
    pick_no = np.zeros((n_pods, N), int)
    short = 0
    my_picks = snake_picks(contest, me) if me is not None else []
    sd = noise_sd + noise_slope * np.where(np.isfinite(adp), adp, N)
    for pod in range(n_pods):
        boards = np.argsort(adp[None, :] + sd[None, :] * rng.standard_normal((P, N)), axis=1)
        taken = np.zeros(N, bool)
        supply = np.bincount(pos_idx, minlength=len(contest.positions)).astype(int)
        counts = [[0] * len(contest.positions) for _ in range(P)]
        tset = [set() for _ in range(P)]
        n_have = [0] * P
        ptr = [0] * P
        pick = 0

        def legal(d, i):
            q = pos_idx[i]
            c = counts[d][:]
            c[q] += 1
            if not (contest.counts_feasible(tuple(c)) and
                    contest.team_rule_ok(n_have[d] + 1, len(tset[d] | {teams[i]}))):
                return False
            others_need = sum(max(dedicated[q] - counts[e][q], 0) for e in range(P) if e != d)
            return supply[q] - 1 >= others_need + max(dedicated[q] - c[q], 0)

        for rnd in range(contest.rounds):
            order = range(P) if rnd % 2 == 0 else range(P - 1, -1, -1)
            for d in order:
                pick += 1
                chosen = -1
                if me is not None and d == me:
                    opts = [i for i in np.nonzero(~taken)[0] if legal(d, i)]
                    if opts:
                        nxt = [x for x in my_picks if x > pick]
                        chosen = my_choose(np.array(opts), pick, nxt[0] if nxt else None, taken, counts[d],
                                           rosters[pod * P + d, :n_have[d]].copy())
                else:
                    b = boards[d]
                    while ptr[d] < N and taken[b[ptr[d]]]:
                        ptr[d] += 1
                    for k in range(ptr[d], N):
                        i = b[k]
                        if not taken[i] and legal(d, i):
                            chosen = i
                            break
                if chosen < 0:
                    short += 1
                    continue
                taken[chosen] = True
                supply[pos_idx[chosen]] -= 1
                pick_no[pod, chosen] = pick
                counts[d][pos_idx[chosen]] += 1
                tset[d].add(teams[chosen])
                rosters[pod * P + d, n_have[d]] = chosen
                n_have[d] += 1
    return FieldDraft(rosters, slot, pick_no, short)


# --------------------------------------------------------------------------- #
# batched roster scoring
# --------------------------------------------------------------------------- #

def _fast_ok(contest: Contest) -> bool:
    return contest.is_laminar() and all(s.multiplier == 1.0 for s in contest.slots) \
        and contest.lineup_mode == "best_ball"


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
            blocks[p] = -np.sort(-x[..., cols[0]:cols[-1] + 1], axis=-1)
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


def leaderboard_threshold(points: np.ndarray, field: FieldDraft, positions: np.ndarray,
                          contest: Contest) -> tuple[np.ndarray, np.ndarray]:
    """Returns (threshold per sim, (S, F) field roster scores)."""
    full = field.rosters[(field.rosters >= 0).sum(1) == contest.roster_size]
    scores = roster_scores(points, full, positions, contest)
    return np.quantile(scores, 1.0 - contest.target_percentile, axis=1).astype(np.float32), scores
