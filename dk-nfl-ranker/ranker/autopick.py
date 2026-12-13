"""Pre-rank list optimized as a DraftKings autopick list.

The list is scored the way DK uses it: at each of my picks, take the highest-listed
player who keeps the roster legal (assumption: DK autopick does exactly that). A list's
score is the average P(top 1%) of the rosters it drafts:

    J(list) = mean over field models f, draft slots and simulated drafts d of
              mean over sims s of Phi((best_ball(roster_d, s) - T_f[s]) / h)

T_f[s] is the top-1% cutoff of field f's own rosters in sim s (h = hit_softness).

Field models (priors autopick.fields): each is a board order (ECR-based ADP or projection
value) plus board noise sd = a + b x ADP. No Battle Royale ADP exists, so the list is
optimized against several plausible fields at once rather than one guess.

Search: every draft is pre-drawn (common random numbers), so a list change alters only
drafts where my choice changes. Starting from the best of the baseline lists (ECR order,
projection value order, last published list), single-player insertion moves are accepted
when the paired improvement clears min_z standard errors. The result is checked on held-out
drafts and held-out sims; if it does not beat the best baseline there, the baseline is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .contest import Contest
from .field import roster_scores, snake_picks

BIG = 1 << 30


# --------------------------------------------------------------------------- #
# draft engine
# --------------------------------------------------------------------------- #

class Engine:
    """Snake draft with fixed field boards. Drafters take the first player on their board that
    keeps the roster legal: position slots/caps, min_teams, and no starving the pod (a pick at a
    position must leave enough players for every other drafter's still-empty dedicated slots).
    My drafter (slot `me`) instead takes the highest-listed legal player."""

    def __init__(self, pool: pd.DataFrame, contest: Contest):
        self.c = contest
        self.Q = len(contest.positions)
        self.N = len(pool)
        self.pos = pool["position"].map({p: i for i, p in enumerate(contest.positions)}).to_numpy().astype(np.int64)
        _, self.team = np.unique(pool["team"].astype(str).to_numpy(), return_inverse=True)
        self.ded = np.array([sum(1 for s in contest.slots if s.eligible == frozenset({p}))
                             for p in contest.positions], int)
        self.supply0 = np.bincount(self.pos, minlength=self.Q).astype(int)
        self._feas: dict = {}

    def feas(self, counts: tuple) -> tuple:
        """Per position: can one more be added to a roster with these counts?"""
        r = self._feas.get(counts)
        if r is None:
            r = tuple(self.c.counts_feasible(counts[:q] + (counts[q] + 1,) + counts[q + 1:]) for q in range(self.Q))
            self._feas[counts] = r
        return r

    def run(self, boards: np.ndarray, me: int = -1, L: np.ndarray | None = None, record: bool = True):
        """boards: (P, N) player indices in each drafter's preference order (row `me` unused).
        L: my list (player indices, best first). Returns (rosters (P, R), my choices (rounds,),
        my legal-and-available masks (rounds, N) or None)."""
        c, Q, N, P, R = self.c, self.Q, self.N, self.c.pod_size, self.c.roster_size
        pos, team, ded = self.pos, self.team, self.ded
        taken = np.zeros(N, bool)
        supply = self.supply0.copy()
        counts = [[0] * Q for _ in range(P)]
        need = [int(ded[q]) * P for q in range(Q)]       # sum over drafters of unfilled dedicated slots
        tsets = [set() for _ in range(P)]
        n_have = [0] * P
        ptr = [0] * P
        rosters = np.full((P, R), -1, int)
        mine = np.full(c.rounds, -1, int)
        masks = np.zeros((c.rounds, N), bool) if (record and me >= 0) else None
        min_teams = c.min_teams
        for rnd in range(c.rounds):
            order = range(P) if rnd % 2 == 0 else range(P - 1, -1, -1)
            for d in order:
                cd = counts[d]
                f = self.feas(tuple(cd))
                ok = [False] * Q
                for q in range(Q):
                    if f[q]:
                        own = max(int(ded[q]) - cd[q], 0)
                        others = need[q] - own
                        ok[q] = supply[q] - 1 >= others + max(int(ded[q]) - cd[q] - 1, 0)
                # 2-team rule: only binds when every remaining pick is needed for a new team
                tight = R - (n_have[d] + 1) < min_teams - len(tsets[d])
                chosen = -1
                if d == me:
                    for i in L:
                        if not taken[i] and ok[pos[i]] and (not tight or team[i] not in tsets[d]):
                            chosen = int(i)
                            break
                    if masks is not None:
                        m = ~taken & np.asarray(ok)[pos]
                        if tight:
                            m &= ~np.isin(team, list(tsets[d]))
                        masks[rnd] = m
                    mine[rnd] = chosen
                else:
                    b = boards[d]
                    k = ptr[d]
                    while k < N and taken[b[k]]:
                        k += 1
                    ptr[d] = k
                    while k < N:
                        i = b[k]
                        if not taken[i] and ok[pos[i]] and (not tight or team[i] not in tsets[d]):
                            chosen = int(i)
                            break
                        k += 1
                if chosen < 0:
                    continue
                q = pos[chosen]
                taken[chosen] = True
                supply[q] -= 1
                if cd[q] < ded[q]:
                    need[q] -= 1
                cd[q] += 1
                tsets[d].add(team[chosen])
                rosters[d, n_have[d]] = chosen
                n_have[d] += 1
        return rosters, mine, masks


def boards_for(adp: np.ndarray, sd_a: float, sd_b: float, P: int, rng: np.random.Generator) -> np.ndarray:
    a = np.where(np.isfinite(adp), adp, len(adp))
    sd = sd_a + sd_b * a
    return np.argsort(a[None, :] + sd[None, :] * rng.standard_normal((P, len(a))), axis=1).astype(np.int32)


# --------------------------------------------------------------------------- #
# baselines
# --------------------------------------------------------------------------- #

def value_order(mean: np.ndarray, pool: pd.DataFrame, contest: Contest) -> np.ndarray:
    """Projection value over replacement (same replacement levels as field ADP), as an ADP-like
    rank (1 = first). Certain scratches last."""
    from .field import replacement_counts
    pos = pool["position"].to_numpy()
    live = pool["p_play"].to_numpy() > 0
    vals = {q: np.sort(mean[(pos == q) & live])[::-1] for q in contest.positions}
    vals = {q: (v if len(v) else np.zeros(1)) for q, v in vals.items()}
    rn = replacement_counts(contest, vals)
    repl = np.array([vals[q][min(rn[q], len(vals[q]) - 1)] if q in vals else 0.0 for q in pos])
    vor = np.where(live, mean - repl, -1e9)
    order = np.lexsort((pool["ecr_rank"].to_numpy(float), -vor))
    r = np.empty(len(pool))
    r[order] = np.arange(1, len(pool) + 1)
    return r


def list_from_rank(rank_like: np.ndarray) -> np.ndarray:
    return np.argsort(rank_like, kind="stable")


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #

@dataclass
class FieldModel:
    name: str
    adp: np.ndarray
    sd_a: float
    sd_b: float
    weight: float = 1.0
    T: np.ndarray | None = None          # (S,) per-sim cutoff
    threshold_mean: float = 0.0


@dataclass
class DraftBank:
    """Pre-drawn drafts: field model id, my slot, boards."""
    fid: np.ndarray
    slot: np.ndarray
    boards: list
    w: np.ndarray                        # weight of each draft in J (sums to 1)


def make_bank(fields: list[FieldModel], contest: Contest, per_slot: int, rng: np.random.Generator) -> DraftBank:
    fid, slot, boards, w = [], [], [], []
    wsum = sum(f.weight for f in fields)
    for k, f in enumerate(fields):
        for s in range(contest.pod_size):
            for _ in range(per_slot):
                fid.append(k)
                slot.append(s)
                boards.append(boards_for(f.adp, f.sd_a, f.sd_b, contest.pod_size, rng))
                w.append(f.weight / wsum / (contest.pod_size * per_slot))
    return DraftBank(np.array(fid), np.array(slot), boards, np.array(w))


class Scorer:
    """Hit value of a roster under each field model, on a fixed set of sims. Cached."""

    def __init__(self, points: np.ndarray, positions: np.ndarray, contest: Contest, fields: list[FieldModel],
                 sims: np.ndarray, softness: float):
        self.P = points[sims]
        self.pos = positions
        self.c = contest
        self.T = np.stack([f.T[sims] for f in fields], 0)       # (F, S)
        self.h = softness
        self.cache: dict = {}

    def hits(self, rosters: list[tuple]) -> np.ndarray:
        """(M, F) soft hit probability per roster per field."""
        new = [r for r in dict.fromkeys(rosters) if r not in self.cache]
        if new:
            arr = np.full((len(new), self.c.roster_size), -1, int)
            for j, r in enumerate(new):
                arr[j, :len(r)] = r
            sc = roster_scores(self.P, arr, self.pos, self.c)                    # (S, M)
            for j, r in enumerate(new):
                d = (sc[:, j][None, :] - self.T) / self.h if self.h > 0 else None
                v = ndtr(d).mean(1) if self.h > 0 else (sc[:, j][None, :] >= self.T).mean(1)
                self.cache[r] = v
        return np.array([self.cache[r] for r in rosters])


def roster_key(r: np.ndarray) -> tuple:
    return tuple(sorted(int(i) for i in r if i >= 0))


@dataclass
class ListState:
    L: np.ndarray
    rank: np.ndarray
    choices: np.ndarray                  # (D, rounds)
    masks: np.ndarray                    # (D, rounds, N)
    rosters: list                        # D roster keys
    val: np.ndarray                      # (D,) hit value under the draft's own field


def evaluate(engine: Engine, bank: DraftBank, scorer: Scorer, L: np.ndarray, record: bool = True) -> ListState:
    D, rounds, N = len(bank.fid), engine.c.rounds, engine.N
    choices = np.full((D, rounds), -1, int)
    masks = np.zeros((D, rounds, N), bool) if record else None
    keys = []
    for d in range(D):
        ros, mine, m = engine.run(bank.boards[d], int(bank.slot[d]), L, record)
        choices[d] = mine
        if record:
            masks[d] = m
        keys.append(roster_key(ros[bank.slot[d]]))
    h = scorer.hits(keys)
    val = h[np.arange(D), bank.fid]
    rank = np.empty(N, int)
    rank[L] = np.arange(N)
    return ListState(L.copy(), rank, choices, masks, keys, val)


def score(state: ListState, bank: DraftBank) -> float:
    return float((state.val * bank.w).sum())


def score_by_field(state: ListState, bank: DraftBank, n_fields: int) -> np.ndarray:
    out = np.zeros(n_fields)
    for k in range(n_fields):
        m = bank.fid == k
        out[k] = state.val[m].mean()
    return out


def moved(L: np.ndarray, a: int, b: int) -> np.ndarray:
    x = L[a]
    rest = np.delete(L, a)
    return np.insert(rest, b, x)


def affected(state: ListState, a: int, b: int) -> np.ndarray:
    """Drafts whose choices change when the player at list position a moves to b."""
    x = state.L[a]
    ch = state.choices
    valid = ch >= 0
    rc = np.where(valid, state.rank[np.where(valid, ch, 0)], -1)
    if b < a:      # x moves up: a pick changes if x was available there and the choice sat at or below b
        hit = state.masks[:, :, x] & valid & (ch != x) & (rc >= b)
    else:          # x moves down: a pick where x was chosen changes if a player now above x was available
        between = state.L[a + 1:b + 1]
        hit = (ch == x) & state.masks[:, :, between].any(-1)
    return np.nonzero(hit.any(1))[0]


def optimize(engine: Engine, bank: DraftBank, scorer: Scorer, L0: np.ndarray, steps=(1, 2, 3, 5, 8, 13, 21),
             min_z: float = 2.0, max_passes: int = 6, time_budget_s: float = 300.0, log=None) -> tuple:
    """Insertion local search from L0. Returns (final ListState, n accepted moves)."""
    import time
    t0 = time.time()
    st = evaluate(engine, bank, scorer, L0)
    D = len(bank.fid)
    w = bank.w
    accepted = 0
    for pas in range(max_passes):
        improved = 0
        # only players I can actually reach matter: the deepest list position I ever pick from
        reach = int(st.rank[st.choices[st.choices >= 0]].max()) + 6
        reach = min(reach, engine.N - 1)
        for a0 in range(reach + 1):
            if time.time() - t0 > time_budget_s:
                break
            x = st.L[a0] if a0 < len(st.L) else None
            a = int(st.rank[x])
            best = None
            for s in steps:
                for b in (a - s, a + s):
                    if b < 0 or b > reach or b == a:
                        continue
                    aff = affected(st, a, b)
                    if len(aff) == 0:
                        continue
                    L1 = moved(st.L, a, b)
                    new = []
                    for d in aff:
                        ros, mine, m = engine.run(bank.boards[d], int(bank.slot[d]), L1, True)
                        new.append((d, roster_key(ros[bank.slot[d]]), mine, m))
                    hv = scorer.hits([n[1] for n in new])
                    nv = hv[np.arange(len(new)), bank.fid[aff]]
                    diff = np.zeros(D)
                    diff[aff] = nv - st.val[aff]
                    gain = float((diff * w).sum())
                    se = float(np.sqrt(((diff * w * D) ** 2).sum()) / D) if D > 1 else 0.0
                    if gain > 0 and gain > min_z * se and (best is None or gain > best[0]):
                        best = (gain, se, b, L1, new, nv)
            if best is not None:
                gain, se, b, L1, new, nv = best
                for (d, key, mine, m), v in zip(new, nv):
                    st.choices[d] = mine
                    st.masks[d] = m
                    st.rosters[d] = key
                    st.val[d] = v
                st.L = L1
                st.rank[L1] = np.arange(engine.N)
                accepted += 1
                improved += 1
                if log:
                    log(f"  move {a}->{b} gain {gain * 100:.4f}% (z {gain / max(se, 1e-12):.1f}) J {score(st, bank) * 100:.4f}%")
        if log:
            log(f"pass {pas}: {improved} moves, J {score(st, bank) * 100:.4f}%, {time.time() - t0:.0f} s")
        if not improved or time.time() - t0 > time_budget_s:
            break
    return st, accepted


def player_values(points: np.ndarray, pool: pd.DataFrame, contest: Contest, fields: list, pods: dict,
                  players: np.ndarray, softness: float, rng: np.random.Generator,
                  n_sims: int = 2000, n_rosters: int = 200) -> np.ndarray:
    """Per player, what he adds to a roster's chance of reaching the target: over simulated field
    rosters that hold him, the soft hit rate minus the same roster with his position's replacement
    player (the field-ADP replacement level) in his place. Weighted over field models; in hit-rate
    units. Players not in `players` get 0."""
    from .field import replacement_counts
    pos = pool["position"].to_numpy()
    mean = points.mean(0)
    live = pool["p_play"].to_numpy() > 0
    repl = {}
    by_pos = {}
    for q in contest.positions:
        idx = np.nonzero((pos == q) & live)[0]
        by_pos[q] = idx[np.argsort(-mean[idx], kind="stable")]
    rn = replacement_counts(contest, {q: mean[i] for q, i in by_pos.items() if len(i)})
    for q, idx in by_pos.items():
        if len(idx):
            repl[q] = int(idx[min(rn[q], len(idx) - 1)])
    sims = rng.choice(points.shape[0], min(n_sims, points.shape[0]), replace=False)
    Ps = points[sims]
    v = np.zeros(len(pool))
    wsum = sum(f.weight for f in fields)
    for f in fields:
        ros = pods[f.name]
        ros = ros[(ros >= 0).sum(1) == contest.roster_size]
        T = f.T[sims][:, None]
        for i in players:
            if pos[i] not in repl or i == repl[pos[i]]:
                continue
            rows = ros[(ros == i).any(1)]
            if not len(rows):
                continue
            if len(rows) > n_rosters:
                rows = rows[rng.choice(len(rows), n_rosters, replace=False)]
            alt = np.where(rows == i, repl[pos[i]], rows)
            a = roster_scores(Ps, rows, pos, contest)
            b = roster_scores(Ps, alt, pos, contest)
            v[i] += f.weight / wsum * float((ndtr((a - T) / softness) - ndtr((b - T) / softness)).mean())
    return v


def segment(x: np.ndarray, lam: float) -> np.ndarray:
    """Contiguous groups of x (in the given order) minimizing within-group squared error plus lam
    per group (exact dynamic program). Returns group numbers 1, 2, ..."""
    n = len(x)
    if n == 0:
        return np.zeros(0, int)
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    arg = np.zeros(n + 1, int)
    for b in range(1, n + 1):
        a = np.arange(b)
        s = cs[b] - cs[a]
        cost = best[a] + (cs2[b] - cs2[a] - s * s / (b - a)) + lam
        k = int(np.argmin(cost))
        best[b], arg[b] = cost[k], k
    starts, b = [], n
    while b > 0:
        starts.append(arg[b])
        b = arg[b]
    g = np.zeros(n, int)
    for st_ in starts:
        g[st_:] += 1
    return g


def list_tiers(L: np.ndarray, values: np.ndarray, positions: np.ndarray, reach: int, kappa: float) -> tuple:
    """Tiers along the list: overall (all positions) and within each position. Groups of the list's
    players (to its reach) with similar value, by `segment` with lam = kappa x variance of their
    values; players past the reach form one last tier."""
    head = L[:reach + 1]
    lam = kappa * float(np.var(values[head])) if len(head) > 1 else 1.0
    tier = np.zeros(len(L), int)
    tier[head] = segment(values[head], lam)
    tier[L[reach + 1:]] = (tier[head].max() if len(head) else 0) + 1
    pos_tier = np.zeros(len(L), int)
    for q in np.unique(positions):
        h = head[positions[head] == q]
        pos_tier[h] = segment(values[h], lam) if len(h) else 0
        rest = L[reach + 1:][positions[L[reach + 1:]] == q]
        pos_tier[rest] = (pos_tier[h].max() if len(h) else 0) + 1
    return tier, pos_tier


def settle(st: ListState, ref_rank: np.ndarray, reach: int) -> int:
    """Move players toward the reference order (field ADP) wherever that changes no simulated
    draft: the order among players the list never reaches, or never chooses between, is
    arbitrary, so it is shown in the order people expect. Then the tail past `reach` is sorted
    by the reference. Returns the number of swaps."""
    n = 0
    for _ in range(4 * reach + 10):
        changed = False
        for a in range(reach):
            x, y = st.L[a], st.L[a + 1]
            if ref_rank[y] < ref_rank[x] and len(affected(st, a, a + 1)) == 0:
                st.L[a], st.L[a + 1] = y, x
                st.rank[x], st.rank[y] = a + 1, a
                changed = True
                n += 1
        if not changed:
            break
    tail = st.L[reach + 1:]
    st.L[reach + 1:] = tail[np.argsort(ref_rank[tail], kind="stable")]
    st.rank[st.L] = np.arange(len(st.L))
    return n


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def field_models(pool: pd.DataFrame, points: np.ndarray, contest: Contest, cfg: list[dict],
                 field_adp: np.ndarray, real_adp: bool = False) -> list[FieldModel]:
    mean = points.mean(0)
    proj_adp = value_order(mean, pool, contest)
    out = []
    for f in cfg:
        adp = field_adp if f["order"] in ("adp", "ecr") else proj_adp
        w = float(f.get("weight_real_adp", f.get("weight", 1.0)) if real_adp else f.get("weight", 1.0))
        if w > 0:
            out.append(FieldModel(f["name"], adp, float(f["sd"]), float(f["slope"]), w))
    return out


def field_thresholds(pods: dict, points: np.ndarray, positions: np.ndarray, contest: Contest) -> np.ndarray:
    """Per-sim top-1% cutoff of each field model's full pod rosters scored on `points`, averaged
    over the models (for a different sim set than the optimizer's, e.g. the published one)."""
    out = []
    for ros in pods.values():
        full = ros[(ros >= 0).sum(1) == contest.roster_size]
        sc = roster_scores(points, full, positions, contest)
        out.append(np.quantile(sc, 1.0 - contest.target_percentile, axis=1))
    return np.mean(out, axis=0).astype(np.float32)


def set_thresholds(engine: Engine, fields: list[FieldModel], points: np.ndarray, positions: np.ndarray,
                   contest: Contest, n_pods: int, rng: np.random.Generator) -> dict:
    """Per field model: simulate n_pods pods, T[s] = top-1% cutoff of its full rosters in sim s.
    Also returns each field's pods (for draft rates)."""
    pods = {}
    for f in fields:
        ros = np.vstack([engine.run(boards_for(f.adp, f.sd_a, f.sd_b, contest.pod_size, rng), record=False)[0]
                         for _ in range(n_pods)])
        full = ros[(ros >= 0).sum(1) == contest.roster_size]
        sc = roster_scores(points, full, positions, contest)
        f.T = np.quantile(sc, 1.0 - contest.target_percentile, axis=1).astype(np.float32)
        f.threshold_mean = float(f.T.mean())
        pods[f.name] = ros
    return pods


@dataclass
class AutopickResult:
    L: np.ndarray
    source: str                              # "optimized" or the baseline it fell back to
    table: pd.DataFrame                      # per player: pre_rank, my_share, my_median_pick
    scorecard: dict
    fields: list = field(default_factory=list)
    T: np.ndarray | None = None              # per-sim cutoff on the optimizer's sims, mean over field models
    pods: dict | None = None                 # field model name -> simulated pod rosters


def roster_profile(keys: list, positions: np.ndarray, contest: Contest) -> dict:
    n = max(len(keys), 1)
    out = {}
    for q in contest.positions:
        c = np.array([sum(1 for i in k if positions[i] == q) for k in keys])
        out[q] = {str(v): round(float((c == v).mean()), 3) for v in np.unique(c)}
    out["n_rosters"] = n
    return out


def build_list(pool: pd.DataFrame, points: np.ndarray, contest: Contest, field_adp: np.ndarray, cfg: dict,
               seed: int, prev_list: list | None = None, log=None, real_adp: bool = False) -> AutopickResult:
    """cfg = priors['autopick']. prev_list: last published order (pool row indices, best first)."""
    import time
    t0 = time.time()
    rng = np.random.default_rng(seed)
    positions = pool["position"].to_numpy()
    S, N = points.shape
    engine = Engine(pool, contest)
    fields = field_models(pool, points, contest, cfg["fields"], field_adp, real_adp)
    pods = set_thresholds(engine, fields, points, positions, contest, int(cfg["threshold_pods"]), rng)
    perm = rng.permutation(S)
    train_s, test_s = np.sort(perm[: S // 2]), np.sort(perm[S // 2:])
    h = float(cfg["hit_softness"])
    sc_tr = Scorer(points, positions, contest, fields, train_s, h)
    sc_te = Scorer(points, positions, contest, fields, test_s, h)
    bank_tr = make_bank(fields, contest, int(cfg["drafts_per_slot"]), rng)
    bank_te = make_bank(fields, contest, int(cfg["test_drafts_per_slot"]), rng)

    mean = points.mean(0)
    bases = {"adp": list_from_rank(field_adp), "projection": list_from_rank(value_order(mean, pool, contest))}
    if prev_list is not None and len(prev_list):
        # last published list; players new to the pool go in at their projection-order position
        merged = [int(i) for i in prev_list if 0 <= int(i) < N]
        seen = set(merged)
        proj_rank = value_order(mean, pool, contest)
        for i in bases["projection"]:
            if int(i) not in seen:
                merged.insert(min(int(proj_rank[i]) - 1, len(merged)), int(i))
        bases["previous"] = np.array(merged)
    base_tr = {k: evaluate(engine, bank_tr, sc_tr, L, record=False) for k, L in bases.items()}
    start = max(base_tr, key=lambda k: score(base_tr[k], bank_tr))
    if log:
        log("baselines (train): " + ", ".join(f"{k} {score(v, bank_tr) * 100:.3f}%" for k, v in base_tr.items())
            + f"; start from {start}")
    st, n_moves = optimize(engine, bank_tr, sc_tr, bases[start], min_z=float(cfg["min_z"]),
                           max_passes=int(cfg["max_passes"]), time_budget_s=float(cfg["time_budget_s"]), log=log)
    reach = min(int(st.rank[st.choices[st.choices >= 0]].max()) + 6, N - 1)
    j_before = score(st, bank_tr)
    n_settle = settle(st, field_adp, reach)
    assert abs(score(st, bank_tr) - j_before) < 1e-12
    if log:
        log(f"settle: {n_settle} swaps toward field ADP order, list reach {reach + 1}")

    # held-out check
    cands = {**bases, "optimized": st.L}
    te = {k: evaluate(engine, bank_te, sc_te, L, record=False) for k, L in cands.items()}
    te_score = {k: score(v, bank_te) for k, v in te.items()}
    best_base = max(bases, key=lambda k: te_score[k])
    use = "optimized" if te_score["optimized"] >= te_score[best_base] else best_base
    kept = None
    if use == "optimized" and "previous" in te:
        # rebuilds keep the published list unless the new one is clearly better on held-out drafts
        diff = (te["optimized"].val - te["previous"].val) * bank_te.w
        gain = float(diff.sum())
        se = float(np.sqrt(((diff * len(diff)) ** 2).sum()) / len(diff))
        if gain < float(cfg["min_z"]) * se:
            use = "previous"
            kept = {"gain_vs_previous": round(gain * 100, 4), "se": round(se * 100, 4)}
    L = cands[use]
    fin = te[use]

    # where I draft each player when the list runs on autopick (held-out drafts, all fields)
    D = len(bank_te.fid)
    pick_of = np.zeros((D, N))
    for d in range(D):
        picks = snake_picks(contest, int(bank_te.slot[d]))
        for r, i in enumerate(fin.choices[d]):
            if i >= 0:
                pick_of[d, i] = picks[r]
    drafted = pick_of > 0
    share = drafted.mean(0)
    med = np.array([np.median(pick_of[drafted[:, i], i]) if drafted[:, i].any() else np.nan for i in range(N)])
    rank = np.empty(N, int)
    rank[L] = np.arange(1, N + 1)
    # share of the first field model's pods that draft each player
    ros = pods[fields[0].name]
    n_p = len(ros) // contest.pod_size
    drafted_by_field = np.zeros(N)
    for p in range(n_p):
        r = ros[p * contest.pod_size:(p + 1) * contest.pod_size].ravel()
        drafted_by_field[r[r >= 0]] += 1
    # tiers: players of similar value along the list (to the deepest pick it makes)
    t1 = time.time()
    reach_te = int(rank[fin.choices[fin.choices >= 0]].max()) - 1
    tcfg = cfg.get("tiers", {})
    value = player_values(points, pool, contest, fields, pods, L[:reach_te + 1], h, rng,
                          int(tcfg.get("sims", 2000)), int(tcfg.get("rosters", 200)))
    tier, pos_tier = list_tiers(L, value, positions, reach_te, float(tcfg.get("kappa", 0.4)))
    if log:
        log(f"tiers: {tier[L[:reach_te + 1]].max()} within the list's reach ({reach_te + 1}), {time.time() - t1:.1f} s")
    table = pd.DataFrame({"pre_rank": rank, "my_share": share.round(4), "my_median_pick": med,
                          "field_drafted": (drafted_by_field / max(n_p, 1)).round(4),
                          "tier": tier, "pos_tier": pos_tier, "value": np.round(value * 100, 3)}, index=pool.index)

    nf = len(fields)
    card = {
        "assumption": "DK autopick takes the highest-listed player who keeps the roster legal",
        "published": use,
        "start": start,
        "moves_accepted": n_moves,
        "settle_swaps": n_settle,
        "kept_previous": kept,
        "seconds": round(time.time() - t0, 1),
        "held_out": {k: {"p_top1": round(te_score[k] * 100, 3),
                         "by_field": {f.name: round(float(v) * 100, 3)
                                      for f, v in zip(fields, score_by_field(te[k], bank_te, nf))},
                         "mean_points": None}
                     for k in cands},
        "train": {"start": round(score(base_tr[start], bank_tr) * 100, 3), "optimized": round(score(st, bank_tr) * 100, 3)},
        "adp_source": "DraftKings" if real_adp else "model (ECR-based)",
        "fields": [{"name": f.name, "sd": f.sd_a, "slope": f.sd_b, "weight": f.weight,
                    "threshold_mean": round(f.threshold_mean, 1)} for f in fields],
        "drafts": {"train": int(len(bank_tr.fid)), "held_out": int(D), "sims_each": int(S // 2)},
    }
    pts_te = points[test_s]
    for k, v in te.items():
        arr = np.full((len(v.rosters), contest.roster_size), -1, int)
        for j, r in enumerate(v.rosters):
            arr[j, :len(r)] = r
        card["held_out"][k]["mean_points"] = round(float(roster_scores(pts_te, arr, positions, contest).mean()), 2)
        card["held_out"][k]["rosters"] = roster_profile(v.rosters, positions, contest)
    T_mean = np.mean([f.T for f in fields], axis=0).astype(np.float32)
    return AutopickResult(L, use, table, card, fields, T_mean, pods)
