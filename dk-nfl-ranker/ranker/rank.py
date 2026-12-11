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
be there next time. The list blends my median pick (players I draft) with, for the rest,
the latest pick among drafted players of higher value: an autopick order.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.special import ndtr
import pandas as pd

from .contest import Contest
from .field import FieldDraft, roster_scores


def sample_bases(field: FieldDraft, contest: Contest, n_base: int, rng: np.random.Generator) -> np.ndarray:
    full = field.rosters[(field.rosters >= 0).sum(1) == contest.roster_size]
    return full[rng.choice(len(full), size=min(n_base, len(full)), replace=False)]


HIT_SOFTNESS = 0.0   # points; set from priors rank.hit_softness by build


def hit_rate(points, rosters, positions, contest, T, softness: float | None = None) -> np.ndarray:
    """P(roster score >= per-sim threshold). With softness h > 0 each sim counts
    Phi((score - T) / h) instead of 0/1: near-misses count partly, so every sim informs the
    estimate instead of only the ~1% that clear the bar. Small bias, far less noise in the
    differences between rosters that the ranking is built on."""
    sc = roster_scores(points, rosters, positions, contest)
    h = HIT_SOFTNESS if softness is None else softness
    if h > 0:
        return ndtr((sc - T[:, None]) / h).mean(0)
    return (sc >= T[:, None]).mean(0)


def pre_rank(pool: pd.DataFrame, points: np.ndarray, T: np.ndarray, adp: np.ndarray, field: FieldDraft,
             contest: Contest, n_base: int, leverage_weight: float, rng: np.random.Generator,
             T_fixed: float | None = None, ownership_weight: float = 1.0) -> pd.DataFrame:
    """Swap gain in P(top 1%) into field rosters.
    ownership_weight: weight on the gain against the per-sim threshold T, which the field's
    rosters set (a player the field doesn't own lifts it less when he booms: leverage). The rest
    goes to the gain against one fixed threshold T_fixed for every sim, which ignores who the
    field owns. The field's ownership is modelled, not observed (no DK draft data), so leaning
    on it fully let ownership alone move players 20-40 spots."""
    N = len(pool)
    pos = pool["position"].to_numpy()
    teams = pool["team"].to_numpy()
    live = (pool["p_play"].to_numpy() > 0) & (points.mean(0) > 0)
    bases = sample_bases(field, contest, n_base, rng)

    rows, owner = [], []
    for b, base in enumerate(bases):
        inb = set(base.tolist())
        bpos = pos[base]
        for p in np.nonzero(live)[0]:
            if p in inb:
                continue
            same = np.nonzero(bpos == pos[p])[0]
            # swap him in for every same-position member (not one at random) and average:
            # removes the which-member-was-replaced noise from the estimate
            for k in same:
                new = base.copy()
                new[k] = p
                if len(set(teams[new])) < contest.min_teams:
                    continue
                rows.append(new)
                owner.append((b, p))
    # Gain on two halves of the sims (even / odd): their mean is the full-sims gain, and their
    # difference measures the simulation noise in it. With the spread across bases this gives a
    # standard error per player, which draft_order uses so near-tied players share picks.
    w_own = float(np.clip(ownership_weight, 0.0, 1.0)) if T_fixed is not None else 1.0
    thresholds = [(T, w_own)]
    if w_own < 1.0:
        thresholds.append((np.full_like(T, T_fixed), 1.0 - w_own))
    parts = []                                         # per threshold: (gain_h (2, N), d per row)
    n_used = np.zeros(N, int)
    if rows:
        R = np.array(rows)
        own_p = np.array([p for _, p in owner])
        own_b = np.array([b for b, _ in owner])
        np.add.at(n_used, own_p, 1)
    nn = np.maximum(n_used, 1)
    for Tx, wx in thresholds:
        gh = np.zeros((2, N))
        d_full = np.zeros(len(rows))
        if rows:
            for h in (0, 1):
                sl = slice(h, None, 2)
                bh = hit_rate(points[sl], bases, pos, contest, Tx[sl])
                d = hit_rate(points[sl], R, pos, contest, Tx[sl]) - bh[own_b]
                np.add.at(gh[h], own_p, d)
                d_full += d / 2
        parts.append((gh / nn, d_full, wx))
    # put each threshold's gain on the scale of the first (ownership-aware) one, then blend
    s0 = max(float(np.abs(parts[0][0].mean(0)).max()), 1e-12)
    gain_h = np.zeros((2, N))
    d_comb = np.zeros(len(rows))
    for gh, d_full, wx in parts:
        sx = max(float(np.abs(gh.mean(0)).max()), 1e-12)
        gain_h += wx * gh * (s0 / sx)
        d_comb += wx * d_full * (s0 / sx)
    sq_sum = np.zeros(N)
    if rows:
        np.add.at(sq_sum, own_p, d_comb ** 2)
    gain = np.where(n_used > 0, gain_h.mean(0), 0.0)
    var_base = np.where(n_used > 1, (sq_sum / nn - gain ** 2) / np.maximum(n_used - 1, 1), 0.0)
    used = n_used > 0
    var_sim = float(np.mean((gain_h[0, used] - gain_h[1, used]) ** 2) / 4) if used.any() else 0.0
    gain_se = np.sqrt(np.maximum(var_base, 0) + var_sim)

    p90 = np.percentile(points, 90, axis=0)
    ceil_rank = pd.Series(-p90).rank(method="first").to_numpy()
    leverage = (adp - ceil_rank) / N
    gmax = np.abs(gain).max() if np.abs(gain).max() > 0 else 1.0
    # leverage (field drafts him later than his ceiling suggests) only counts for players who
    # help a roster: among players who can't, it just reshuffles noise. It phases in over the
    # first 10% of max gain so a player near zero doesn't jump when noise flips his sign.
    g = gain / gmax
    score = g + w_own * leverage_weight * leverage * np.clip(g / 0.10, 0.0, 1.0)
    score = np.where(live, score, -np.inf)
    out = pd.DataFrame({"gain": gain, "gain_se": gain_se, "gain_bases": n_used,
                        "ceiling_rank": ceil_rank.astype(int), "leverage": leverage, "rank_score": score,
                        "rank_score_se": gain_se / gmax}, index=pool.index)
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
                bench_k: int = 4, ceiling: np.ndarray | None = None, share_full: float = 0.25,
                value_se: np.ndarray | None = None, noise_slope: float = 0.0) -> pd.DataFrame:
    """Simulated drafts from each slot with a full-horizon lookahead over my remaining picks. A starter is valued by
    `value`. A player who could only go to the bench is valued by the exact change in my
    roster's P(top) over a subset of sims (when points/T are given; else bench_weight x value),
    since bench worth depends on which starters he can cover (a backup QB covers one slot).
    ceiling: per-player p90; orders players who can't help by upside over positional replacement.
    share_full: share of my simulated drafts at which a player is placed fully at his median pick.
    min_share: players I draft at least this often anchor the autopick order of the rest."""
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

    need_cache: dict[tuple, int] = {}

    def open_slots(counts: tuple) -> int:
        """Starting slots these position counts leave empty (best assignment)."""
        if counts not in need_cache:
            c = Counter({p: n for p, n in zip(contest.positions, counts) if n})
            need_cache[counts] = len(contest.slots) - _max_matching(c, tuple(contest.slots))
        return need_cache[counts]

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

    se = np.zeros(len(pool)) if value_se is None else np.where(np.isfinite(value_se), value_se, 0.0)

    # Bench worth per position, as a fraction of starting value, measured on full field rosters:
    # a flat fraction overrates a backup QB (covers one slot) against a backup WR (covers WR, WR
    # and FLEX), and with QB values high the drafter took a second QB before filling RB.
    bw = np.full(len(contest.positions), bench_weight)
    if exact:
        Pcnt = len(contest.positions)
        bases = []
        for ro in field.rosters[: min(len(field.rosters), 400)]:
            ro = ro[ro >= 0]
            for drop in range(len(ro)):              # drop one player so the rest exactly fill the starters
                rest = np.delete(ro, drop)
                c = tuple(int((pos_q[rest] == q).sum()) for q in range(Pcnt))
                if len(rest) == len(contest.slots) and starters_full(c):
                    bases.append((rest, ro[drop]))
                    break
            if len(bases) >= 30:
                break
        if bases:
            for q in range(Pcnt):
                cand = np.nonzero((pos_q == q) & (v > 0))[0]
                cand = cand[np.argsort(-v[cand])][:8]
                rows, orig, vs = [], [], []
                for rest, bp in bases:                    # swap him in for the roster's bench player
                    for c_ in cand:
                        if c_ not in rest and c_ != bp:
                            rows.append(np.append(rest, c_)); orig.append(np.append(rest, bp)); vs.append(v[c_])
                if not rows:
                    continue
                h1 = hit_rate(P_sub, np.array(rows), pos, contest, T_sub)
                h0 = hit_rate(P_sub, np.array(orig), pos, contest, T_sub)
                gain = (h1 - h0) / gain_scale
                bw[q] = float(np.clip(gain.sum() / max(np.sum(vs), 1e-12), 0.0, 1.0))   # <0: worse than the field's bench pick

    def roster_ev(counts, cand, roster=None, vals=None):
        """Value of each candidate given my roster: `value` if he can start; bench worth if his
        position's starting spots (flex included) are already filled."""
        ok = {}
        for q in range(len(contest.positions)):
            c = list(counts); c[q] += 1
            ok[q] = starts(tuple(c))
        bench = np.array([not ok[pos_q[c]] for c in cand])
        vv = v if vals is None else vals
        # a bench player never hurts a best-ball roster: floor at 0; on ties prefer the position
        # whose bench player covers more (the measured bench weight)
        bq = bw[pos_q[cand]]
        ev = np.where(bench, bq * np.maximum(vv[cand], 0.0) + 1e-6 * bq, vv[cand]).astype(float)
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
        """E[best value] at a pick when each option is independently still there with prob a.
        Every pick must be made, so a negative best (a slot that has to be filled from players
        who don't help) counts too; it isn't treated as a free pass."""
        order = np.argsort(-vals)
        e, miss = 0.0, 1.0
        for i in order:
            if not np.isfinite(vals[i]) or vals[i] < -1e8:
                break
            e += vals[i] * a[i] * miss
            miss *= 1 - a[i]
            if miss < 1e-4:
                break
        return e / max(1.0 - miss, 1e-9)

    Pz, R = contest.pod_size, contest.rounds

    def my_future_picks(pick):
        """My remaining overall pick numbers after `pick` (snake order)."""
        r, i = divmod(pick - 1, Pz)
        slot = i if r % 2 == 0 else Pz - 1 - i
        return [rr * Pz + (slot + 1 if rr % 2 == 0 else Pz - slot) for rr in range(r + 1, R)]

    def choose(opts, pick, nxt, taken, my_counts, my_roster=None):
        # Full-horizon lookahead: for each of the top candidates, roll my remaining picks forward.
        # At each later pick of mine the expected best value is counted, given what opponents take
        # at their ADP rates, then the likeliest-best player is added to the rolled-out roster.
        # A player the field leaves alone is therefore taken late (he's still there in every
        # rollout), and the early picks go to players who won't last.
        # Each decision draws values within their standard error (Thompson-style): near-tied
        # players split the picks in proportion to how likely each is better, instead of the
        # one that happens to be ahead on this seed's noise taking all of them.
        vd = v.copy()
        vd[opts] = v[opts] + se[opts] * rng.standard_normal(len(opts))
        ev = roster_ev(my_counts, opts, my_roster, vd)
        if nxt is None:
            return int(opts[np.argmax(ev)])
        fut = my_future_picks(pick)
        base_av = np.maximum(avail[opts, pick - 1], 1e-9)
        a_f = [np.clip(np.where(avail[opts, pick - 1] > 0, avail[opts, f - 1] / base_av, 0.0), 0, 1) for f in fut]
        rank_ev = np.argsort(-ev)
        top = list(rank_ev[:lookahead_k])
        for q in set(pos_q[opts].tolist()):               # plus the best two at every position, so a
            top += [x for x in rank_ev if pos_q[opts[x]] == q][:2]   # needed starter is always weighed
        top = list(dict.fromkeys(top))
        best_k, best_score = top[0], -np.inf
        starter_now = np.array([starts(tuple(c_ + (1 if q == pos_q[o] else 0) for q, c_ in enumerate(my_counts)))
                                for o in opts], float)
        for k in top:
            c = list(my_counts); c[pos_q[opts[k]]] += 1
            mine_k = [k]
            score = ev[k]
            n_done = 0
            for a in a_f:
                # future bench worth by the per-position bench weights, as for the candidate now:
                # the exact bench value only exists once starters are full, and mixing the two
                # scales would favour taking a bench player before an open starting slot
                ev2 = roster_ev(c, opts, None, vd)
                ev2[mine_k] = -np.inf
                # only positions that still let the remaining picks fill every starting slot
                left = len(a_f) - n_done - 1
                for q in range(len(contest.positions)):
                    cq = list(c); cq[q] += 1
                    if open_slots(tuple(cq)) > left:
                        ev2[pos_q[opts] == q] = -np.inf
                n_done += 1
                score += exp_best(ev2, a)
                likely = np.isfinite(ev2) & (ev2 > -1e8) & (a >= 0.5)
                if not likely.any():
                    break
                j = int(np.argmax(np.where(likely, ev2, -np.inf)))
                mine_k.append(j); c[pos_q[opts[j]]] += 1
            score += 1e-9 * starter_now[k]           # exact ties: fill a starting slot first
            if score > best_score:
                best_k, best_score = k, score
        return int(opts[best_k])

    n_drafts = 0
    for slot in range(contest.pod_size):
        fd = simulate_pods(pool, adp, contest, reps_per_slot, noise_sd, rng, me=slot, my_choose=choose,
                           noise_slope=noise_slope)
        mine = fd.rosters[fd.slot == slot]
        for r_i, roster in enumerate(mine):
            for i in roster[roster >= 0]:
                taken_at[i].append(int(fd.pick_no[r_i, i]))
        n_drafts += len(mine)
    share = np.array([len(t) / n_drafts for t in taken_at])
    med = np.array([np.median(t) if t else np.inf for t in taken_at])
    out = pd.DataFrame({"my_share": share, "my_median_pick": med, "value": v}, index=pool.index)
    # Order = the pick at which I'd take him, as one continuous key (no cutoffs: a cutoff makes a
    # player whose value or share sits near it jump between distant parts of the list on noise).
    #   planned  = my_median_pick: when my simulated drafter takes him
    #   fallback = after_pick: the latest pick among players I draft whose value is higher.
    #              The tail score is value; for clearly negative values (players who can't help)
    #              ceiling over positional replacement phases in, because among them the value
    #              differences are noise and upside is what matters.
    #   key      = w x planned + (1 - w) x fallback, w = min(share / share_full, 1)
    # This list doubles as DK's autopick order.
    if ceiling is not None:
        from .field import replacement_counts
        vals = {q: np.sort(ceiling[pos == q])[::-1] for q in contest.positions if (pos == q).any()}
        n_repl = replacement_counts(contest, vals)
        repl = {q: v[min(n_repl.get(q, 0), len(v) - 1)] for q, v in vals.items()}
        ceil_vor = (ceiling - np.array([repl.get(q, 0.0) for q in pos])) / 10.0     # per 10 points
    else:
        ceil_vor = np.zeros(len(pool))
    # Shrink each value toward a stable prediction in proportion to its noise: a value measured
    # clearly (|v| >> se) is kept; one within noise of its neighbours falls back on the prediction
    # (value regressed on ceiling over positional replacement), so statistically tied players are
    # ordered by upside instead of by this seed's noise.
    vv = out["value"].to_numpy()
    fin = np.isfinite(vv) & (vv > -1e8)                 # dead players carry a -1e9 placeholder
    if fin.sum() > 2 and np.ptp(ceil_vor[fin]) > 0:
        b1, b0 = np.polyfit(ceil_vor[fin], vv[fin], 1)
    else:
        b1, b0 = 0.0, 0.0
    prior = b0 + b1 * ceil_vor
    k = vv ** 2 / (vv ** 2 + se ** 2 + 1e-12)
    out["tail_score"] = np.where(fin, k * vv + (1 - k) * prior, -1e9)
    w = np.clip(out["my_share"].to_numpy() / share_full, 0.0, 1.0)
    planned = np.where(np.isfinite(out["my_median_pick"]), out["my_median_pick"], 0.0)
    # Autopick order: a player I rarely draft goes after every player I do draft (share >=
    # min_share) whose value is higher -- otherwise a near-zero player outranks better players
    # I simply take later because they last. Among players past every drafted one, value order.
    # (risk_pick, the pick by which the field has taken him in half the pods, is reported only:
    # as a floor it pushed players the field ignores behind the field's scrubs.)
    ts = out["tail_score"].to_numpy()
    alive = ts > -1e8
    drafted = (share >= min_share) & np.isfinite(med) & alive
    after = np.zeros(len(pool))
    if drafted.any():
        o = np.argsort(-ts[drafted])
        d_ts, d_key = ts[drafted][o], np.maximum.accumulate(med[drafted][o])
        # number of drafted players with strictly higher value, then the latest key among them
        n_above = np.searchsorted(-d_ts, -ts, side="left")
        after = np.where(n_above > 0, d_key[np.maximum(n_above - 1, 0)], 0.0)
    gone = avail[:, 1:] < 0.5
    out["risk_pick"] = np.where(gone.any(1), gone.argmax(1) + 1, n_picks + 1).astype(float)
    out["after_pick"] = after
    out["value_pick"] = np.where(alive, after, 10.0 * n_picks + 1e3)
    out["order_key"] = w * planned + (1 - w) * out["value_pick"].to_numpy()
    order = list(out.sort_values(["order_key", "tail_score"], ascending=[True, False]).index)
    out["pre_rank"] = pd.Series(np.arange(1, len(order) + 1), index=order)
    return out
