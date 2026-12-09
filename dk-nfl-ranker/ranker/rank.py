"""Pre-draft (slot-agnostic) rank.

gain(p)     = mean over base rosters B of [P(best(B - x + p) >= T) - P(best(B) >= T)]
              B = a complete simulated field roster (any draft slot), x = a
              random member of B at p's position: the change in B's chance of
              clearing the threshold if it carried p instead of its own player
              there. Bases that already hold p, or where the swap breaks the
              2-team rule, are skipped.
leverage(p) = (field ADP rank - ceiling rank) / N, ceiling = p90 of simulated points
score       = gain / max(gain) + leverage_weight x leverage
Certain scratches (p_play = 0) rank last. This is value_rank.

pre_rank is the order to enter in DK: value_rank ignores when players go, so a
deep sleeper with top value would be listed first and cost a round-1 pick when
he is available in round 7. pre_rank comes from simulating my drafts from every
slot against the field model: at each of my picks I take the legal player with
the largest expected loss from waiting,
    loss(c) = (1 - a_c) * max(v_c - R_pos(c), 0)   (+ tiny v_c tie-break)
with a_c = P(c survives to my next pick | available now) from the field pods'
pick distribution and R_pos = best value at c's position likely (a >= 0.5) to
be there next time. Players are listed by the median pick at which I took them
(taken in >= min_share of drafts), then the rest by value.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from .contest import Contest
from .field import FieldDraft, roster_scores


def sample_bases(field: FieldDraft, contest: Contest, n_base: int, rng: np.random.Generator) -> np.ndarray:
    full = field.rosters[(field.rosters >= 0).sum(1) == contest.roster_size]
    return full[rng.choice(len(full), size=min(n_base, len(full)), replace=False)]


def hit_rate(points, rosters, positions, contest, T) -> np.ndarray:
    sc = roster_scores(points, rosters, positions, contest)
    return (sc >= T[:, None]).mean(0)


def pre_rank(pool: pd.DataFrame, points: np.ndarray, T: np.ndarray, adp: np.ndarray, field: FieldDraft,
             contest: Contest, n_base: int, leverage_weight: float, rng: np.random.Generator) -> pd.DataFrame:
    N = len(pool)
    pos = pool["position"].to_numpy()
    teams = pool["team"].to_numpy()
    live = (pool["p_play"].to_numpy() > 0) & (points.mean(0) > 0)
    bases = sample_bases(field, contest, n_base, rng)
    base_hit = hit_rate(points, bases, pos, contest, T)

    rows, owner = [], []
    for b, base in enumerate(bases):
        inb = set(base.tolist())
        bpos = pos[base]
        for p in np.nonzero(live)[0]:
            if p in inb:
                continue
            same = np.nonzero(bpos == pos[p])[0]
            if len(same) == 0:
                continue
            k = same[rng.integers(len(same))]
            new = base.copy()
            new[k] = p
            if len(set(teams[new])) < contest.min_teams:
                continue
            rows.append(new)
            owner.append((b, p))
    gain_sum = np.zeros(N)
    n_used = np.zeros(N, int)
    if rows:
        hits = hit_rate(points, np.array(rows), pos, contest, T)
        for (b, p), h in zip(owner, hits):
            gain_sum[p] += h - base_hit[b]
            n_used[p] += 1
    gain = np.where(n_used > 0, gain_sum / np.maximum(n_used, 1), 0.0)

    p90 = np.percentile(points, 90, axis=0)
    ceil_rank = pd.Series(-p90).rank(method="first").to_numpy()
    leverage = (adp - ceil_rank) / N
    gmax = np.abs(gain).max() if np.abs(gain).max() > 0 else 1.0
    score = gain / gmax + leverage_weight * leverage
    score = np.where(live, score, -np.inf)
    out = pd.DataFrame({"gain": gain, "gain_bases": n_used, "ceiling_rank": ceil_rank.astype(int),
                        "leverage": leverage, "rank_score": score}, index=pool.index)
    out["value_rank"] = out["rank_score"].rank(ascending=False, method="first").astype(int)
    return out


def availability_curves(field: FieldDraft, n_picks: int) -> np.ndarray:
    """avail[p, k] = P(player p still undrafted after overall pick k), k = 0..n_picks."""
    pk = field.pick_no
    k = np.arange(n_picks + 1)
    undrafted = pk == 0
    return ((pk[:, :, None] > k[None, None, :]) | undrafted[:, :, None]).mean(0)


def draft_order(pool: pd.DataFrame, value: np.ndarray, adp: np.ndarray, field: FieldDraft, contest: Contest,
                reps_per_slot: int, noise_sd: float, min_share: float, rng: np.random.Generator,
                bench_weight: float = 0.25, lookahead_k: int = 25, points: np.ndarray | None = None,
                T: np.ndarray | None = None, gain_scale: float = 1.0, bench_sims: int = 1500,
                bench_k: int = 4) -> pd.DataFrame:
    """Simulated drafts from each slot with a two-pick lookahead. A starter is valued by
    `value`. A player who could only go to the bench is valued by the exact change in my
    roster's P(top) over a subset of sims (when points/T are given; else bench_weight x value),
    since bench worth depends on which starters he can cover (a backup QB covers one slot)."""
    from .contest import _max_matching
    from .field import simulate_pods

    n_picks = contest.pod_size * contest.rounds
    avail = availability_curves(field, n_picks)
    pos = pool["position"].to_numpy()
    v = np.where(np.isfinite(value), value, -1e9)
    taken_at: list[list[int]] = [[] for _ in range(len(pool))]

    pidx = {p: i for i, p in enumerate(contest.positions)}
    pos_q = np.array([pidx.get(p, -1) for p in pos])
    starter_cache: dict[tuple, bool] = {}

    def starts(counts: tuple) -> bool:
        """Do these position counts fit the starting slots (no bench)?"""
        if counts not in starter_cache:
            c = Counter({p: n for p, n in zip(contest.positions, counts) if n})
            starter_cache[counts] = _max_matching(c, tuple(contest.slots)) == sum(counts)
        return starter_cache[counts]

    exact = points is not None and T is not None
    if exact:
        sidx = rng.choice(points.shape[0], size=min(bench_sims, points.shape[0]), replace=False)
        P_sub, T_sub = points[sidx], T[sidx]
    bench_cache: dict[tuple, float] = {}

    full_cache: dict[tuple, bool] = {}

    def starters_full(counts: tuple) -> bool:
        if counts not in full_cache:
            c = Counter({p: n for p, n in zip(contest.positions, counts) if n})
            full_cache[counts] = _max_matching(c, tuple(contest.slots)) == len(contest.slots)
        return full_cache[counts]

    def bench_values(roster, cands):
        """Exact P(top) gain of adding each bench-only candidate to roster, in value units."""
        key0 = tuple(sorted(int(x) for x in roster))
        need = [c for c in cands if (key0, int(c)) not in bench_cache]
        if need:
            rows = np.full((len(need) + 1, len(roster) + 1), -1, int)
            rows[:, :len(roster)] = roster
            rows[1:, -1] = need
            h = hit_rate(P_sub, rows, pos, contest, T_sub)
            for c, hc in zip(need, h[1:]):
                bench_cache[(key0, int(c))] = (hc - h[0]) / gain_scale
        return np.array([bench_cache[(key0, int(c))] for c in cands])

    def roster_ev(counts, cand, roster=None):
        """Value of each candidate given my roster: `value` if he can start; bench worth if his
        position's starting spots (flex included) are already filled."""
        ok = {}
        for q in range(len(contest.positions)):
            c = list(counts); c[q] += 1
            ok[q] = starts(tuple(c))
        bench = np.array([not ok[pos_q[c]] for c in cand])
        ev = np.where(bench, bench_weight * v[cand], v[cand]).astype(float)
        # exact bench worth only once every starting slot is filled; on a partial roster the
        # P(top) of the roster is near zero and its differences are noise against `value`
        if exact and roster is not None and bench.any() and starters_full(tuple(counts)):
            allb = np.nonzero(bench)[0]
            ev[allb] = np.minimum(ev[allb], 0.0)
            bi = []                                           # exact for the best few per position
            for q in set(pos_q[cand[allb]].tolist()):
                b = allb[pos_q[cand[allb]] == q]
                bi.extend(b[np.argsort(-v[cand[b]])][:bench_k].tolist())
            bi = np.array(bi, int)
            ev[bi] = bench_values(roster, cand[bi])
        return ev

    def exp_best(vals, a):
        """E[max value] when each option is independently still there with prob a."""
        order = np.argsort(-vals)
        e, miss = 0.0, 1.0
        for i in order:
            if vals[i] <= 0:
                break
            e += vals[i] * a[i] * miss
            miss *= 1 - a[i]
            if miss < 1e-4:
                break
        return e

    def choose(opts, pick, nxt, taken, my_counts, my_roster=None):
        # Two-pick lookahead: value of the player now, plus the expected best value at my next
        # pick given that he's on my roster and opponents take players at their ADP rates.
        ev = roster_ev(my_counts, opts, my_roster)
        if nxt is None:
            return int(opts[np.argmax(ev)])
        a = np.where(avail[opts, pick - 1] > 0, avail[opts, nxt - 1] / np.maximum(avail[opts, pick - 1], 1e-9), 0.0)
        a = np.clip(a, 0, 1)
        top = np.argsort(-ev)[:lookahead_k]
        best_k, best_score = top[0], -np.inf
        for k in top:
            c = list(my_counts); c[pos_q[opts[k]]] += 1
            r2 = None if my_roster is None else np.append(my_roster, opts[k])
            ev2 = roster_ev(c, opts, r2)
            ev2[k] = -np.inf                              # he's mine now
            score = ev[k] + exp_best(ev2, a)
            if score > best_score:
                best_k, best_score = k, score
        return int(opts[best_k])

    n_drafts = 0
    for slot in range(contest.pod_size):
        fd = simulate_pods(pool, adp, contest, reps_per_slot, noise_sd, rng, me=slot, my_choose=choose)
        mine = fd.rosters[fd.slot == slot]
        for r_i, roster in enumerate(mine):
            for i in roster[roster >= 0]:
                taken_at[i].append(int(fd.pick_no[r_i, i]))
        n_drafts += len(mine)
    share = np.array([len(t) / n_drafts for t in taken_at])
    med = np.array([np.median(t) if t else np.inf for t in taken_at])
    out = pd.DataFrame({"my_share": share, "my_median_pick": med, "value": v}, index=pool.index)
    # Order = when I'd take him. Players my drafter takes often enough sit at their median pick.
    # Good players who rarely last to me sit at their field ADP: if one falls, take him there.
    # Everyone else follows by value. (This list doubles as DK's autopick order.)
    listed = out["my_share"] >= min_share
    good = ~listed & (out["value"] > 0) & np.isfinite(adp)
    out["order_key"] = np.where(listed, out["my_median_pick"], np.where(good, adp, np.inf))
    head = out[np.isfinite(out["order_key"])].sort_values(["order_key", "value"], ascending=[True, False]).index
    tail = out[~np.isfinite(out["order_key"])].sort_values("value", ascending=False).index
    order = list(head) + list(tail)
    out["pre_rank"] = pd.Series(np.arange(1, len(order) + 1), index=order)
    return out
