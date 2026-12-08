"""Generic slot solver: assign rostered players to contest slots to maximize
sum(multiplier x points), vectorized across simulations.

    best_lineup(points, positions, contest)        -> (S,) totals
    best_lineup(..., return_assignment=True)        -> totals, (S, n_slots) player index or -1

points: (S, R) array, one row per sim, one column per rostered player.
Empty slots (partial rosters) score 0.

Two solvers:
  greedy  - fill slots from most to least specific eligibility (higher multiplier
            first among identical eligibility), each with the best remaining
            eligible player. Exact when Contest.is_laminar() holds.
  exact   - scipy linear_sum_assignment per sim. Reference and fallback for
            non-laminar configs.
lineup_mode 'fixed' picks one assignment from mean points and scores every sim
with it; 'best_ball' re-solves per sim.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .contest import Contest

NEG = -1e12


def _slot_order(contest: Contest) -> list[int]:
    return sorted(range(len(contest.slots)),
                  key=lambda j: (len(contest.slots[j].eligible), -contest.slots[j].multiplier, j))


def _elig(positions, contest: Contest) -> np.ndarray:
    """(n_slots, R) boolean eligibility."""
    return np.array([[p in s.eligible for p in positions] for s in contest.slots], dtype=bool)


def solve_greedy(points: np.ndarray, positions, contest: Contest):
    pts = np.atleast_2d(np.asarray(points, float))
    S, R = pts.shape
    elig = _elig(positions, contest)
    used = np.zeros((S, R), bool)
    assign = np.full((S, len(contest.slots)), -1, int)
    total = np.zeros(S)
    rows = np.arange(S)
    if R == 0:
        return total, assign
    for j in _slot_order(contest):
        if R == 0 or not elig[j].any():
            continue
        cand = np.where(elig[j][None, :] & ~used, pts, -np.inf)
        best = cand.argmax(axis=1)
        val = cand[rows, best]
        ok = np.isfinite(val)
        assign[ok, j] = best[ok]
        used[rows[ok], best[ok]] = True
        total[ok] += contest.slots[j].multiplier * val[ok]
    _rearrange_multipliers(pts, assign, contest)
    mult = np.array([sl.multiplier for sl in contest.slots])
    filled = assign >= 0
    vals = np.where(filled, np.take_along_axis(pts, np.where(filled, assign, 0), axis=1), 0.0)
    return (vals * mult[None, :]).sum(axis=1), assign


def _rearrange_multipliers(pts: np.ndarray, assign: np.ndarray, contest: Contest) -> None:
    """Within each group of slots with identical eligibility but different
    multipliers, re-pair chosen players with slots: positive scores to the
    largest multipliers (descending), negative scores to the smallest
    (most negative on the smallest). With open slots this keeps a negative
    player out of a captain slot; with all slots filled it is the
    rearrangement-inequality optimum."""
    groups: dict = {}
    for j, sl in enumerate(contest.slots):
        groups.setdefault(sl.eligible, []).append(j)
    for idx in groups.values():
        m = np.array([contest.slots[j].multiplier for j in idx])
        if len(idx) < 2 or np.all(m == m[0]):
            continue
        order = np.argsort(-m, kind="stable")
        slots_sorted = np.array(idx)[order]                     # by multiplier desc
        n = len(idx)
        a = assign[:, slots_sorted]                             # (S, n)
        filled = a >= 0
        v = np.where(filled, np.take_along_axis(pts, np.where(filled, a, 0), axis=1), np.nan)
        posm, negm = filled & (v >= 0), filled & (v < 0)
        rank_p = np.argsort(np.argsort(-np.where(posm, v, -np.inf), axis=1, kind="stable"), axis=1)
        rank_n = np.argsort(np.argsort(np.where(negm, v, np.inf), axis=1, kind="stable"), axis=1)
        target = np.where(posm, rank_p, np.where(negm, n - 1 - rank_n, -1))
        new = np.full_like(a, -1)
        r, c = np.nonzero(filled)
        new[r, target[r, c]] = a[r, c]
        assign[:, slots_sorted] = new


def solve_exact(points: np.ndarray, positions, contest: Contest):
    pts = np.atleast_2d(np.asarray(points, float))
    S, R = pts.shape
    elig = _elig(positions, contest)                         # (J, R)
    mult = np.array([s.multiplier for s in contest.slots])
    assign = np.full((S, len(contest.slots)), -1, int)
    total = np.zeros(S)
    if R == 0:
        return total, assign
    # Ineligible pairs get a huge negative weight, so the solver first maximizes
    # the number of filled slots, then points; ineligible pairs are dropped (slot = 0).
    for s in range(S):
        w = np.where(elig.T, pts[s][:, None] * mult[None, :], NEG)   # (R, J)
        r, c = linear_sum_assignment(w, maximize=True)
        good = w[r, c] > NEG / 2
        assign[s, c[good]] = r[good]
        total[s] = w[r[good], c[good]].sum()
    return total, assign


def best_lineup(points, positions, contest: Contest, return_assignment: bool = False,
                solver: str | None = None, mean_points=None):
    pts = np.atleast_2d(np.asarray(points, float))
    solver = solver or ("greedy" if contest.is_laminar() else "exact")
    fn = solve_greedy if solver == "greedy" else solve_exact
    if contest.lineup_mode == "fixed":
        mp = pts.mean(axis=0) if mean_points is None else np.asarray(mean_points, float)
        _, a = fn(mp[None, :], positions, contest)
        a = a[0]
        mult = np.array([s.multiplier for s in contest.slots])
        filled = a >= 0
        total = (pts[:, a[filled]] * mult[filled][None, :]).sum(axis=1)
        assign = np.broadcast_to(a, (pts.shape[0], len(a)))
        return (total, assign) if return_assignment else total
    total, assign = fn(pts, positions, contest)
    return (total, assign) if return_assignment else total
