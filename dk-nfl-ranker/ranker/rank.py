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
                reps_per_slot: int, noise_sd: float, min_share: float, rng: np.random.Generator) -> pd.DataFrame:
    from .field import simulate_pods

    n_picks = contest.pod_size * contest.rounds
    avail = availability_curves(field, n_picks)
    pos = pool["position"].to_numpy()
    v = np.where(np.isfinite(value), value, -1e9)
    taken_at: list[list[int]] = [[] for _ in range(len(pool))]

    def choose(opts, pick, nxt, taken, my_counts):
        if nxt is None:
            return int(opts[np.argmax(v[opts])])
        a = np.where(avail[opts, pick - 1] > 0, avail[opts, nxt - 1] / np.maximum(avail[opts, pick - 1], 1e-9), 0.0)
        a = np.clip(a, 0, 1)
        loss = np.empty(len(opts))
        for k, c in enumerate(opts):
            same = (pos[opts] == pos[c]) & (opts != c) & (a >= 0.5)
            R = v[opts][same].max() if same.any() else 0.0
            loss[k] = (1 - a[k]) * max(v[c] - R, 0.0) + 1e-6 * v[c]
        return int(opts[np.argmax(loss)])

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
    listed = out["my_share"] >= min_share
    key_listed = out[listed].sort_values(["my_median_pick", "value"], ascending=[True, False]).index
    key_rest = out[~listed].sort_values("value", ascending=False).index
    order = list(key_listed) + list(key_rest)
    out["pre_rank"] = pd.Series(np.arange(1, len(order) + 1), index=order)
    return out
