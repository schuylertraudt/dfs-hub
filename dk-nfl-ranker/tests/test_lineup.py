from collections import Counter

import numpy as np
import pytest

from pathlib import Path

from ranker.contest import Contest, ContestError, Slot, load_contest, validate_contest
from ranker.lineup import best_lineup, solve_exact, solve_greedy

# Generic 8-slot, no-bench config for solver tests; Battle Royale tests are in test_battle_royale.py.
CLASSIC_PATH = Path(__file__).parent / "fixtures" / "contest_classic8.yaml"
CLASSIC = load_contest(CLASSIC_PATH)
SHOWDOWN = load_contest("nfl_snake_showdown")


def brute(points_row, positions, contest):
    """Enumerate all slot assignments (small rosters only). DK counts every
    rostered player, so only assignments placing the most players are valid."""
    slots = contest.slots
    best = [(-1, -np.inf)]  # (players placed, points)

    def dfs(j, used, n, tot):
        if j == len(slots):
            best[0] = max(best[0], (n, tot))
            return
        dfs(j + 1, used, n, tot)  # leave slot empty
        for i, p in enumerate(positions):
            if i not in used and p in slots[j].eligible:
                dfs(j + 1, used | {i}, n + 1, tot + slots[j].multiplier * points_row[i])

    dfs(0, frozenset(), 0, 0.0)
    return best[0][1]


# ---- configs ---------------------------------------------------------------

def test_configs_load_and_are_laminar():
    assert CLASSIC.roster_size == CLASSIC.rounds == 8
    assert SHOWDOWN.roster_size == SHOWDOWN.rounds == 6
    assert not CLASSIC.verified and not SHOWDOWN.verified
    assert CLASSIC.is_laminar() and SHOWDOWN.is_laminar()


def test_config_validation():
    bad = Contest("x", "x", "classic", False, 6, 9, ("QB",), (Slot("QB", frozenset({"QB"})),), 0,
                  "best_ball", {}, {})
    with pytest.raises(ContestError, match="rounds"):
        validate_contest(bad)


def test_non_laminar_detected():
    c = Contest("x", "x", "classic", False, 6, 3, ("QB", "RB", "WR"),
                (Slot("A", frozenset({"QB", "RB"})), Slot("B", frozenset({"RB", "WR"})), Slot("C", frozenset({"WR"}))),
                0, "best_ball", {}, {})
    assert not c.is_laminar()


# ---- solver correctness -----------------------------------------------------

CLASSIC_ROSTER = ["QB", "RB", "RB", "RB", "WR", "WR", "WR", "TE"]


def test_classic_flex_gets_best_leftover():
    pts = np.array([[20, 15, 12, 11, 18, 9, 8, 10]], float)
    total, a = best_lineup(pts, CLASSIC_ROSTER, CLASSIC, return_assignment=True)
    assert total[0] == pytest.approx(pts.sum())  # 8 players, 8 slots: everyone starts
    assert sorted(a[0].tolist()) == list(range(8))
    flex = a[0][[s.name for s in CLASSIC.slots].index("FLEX")]
    assert CLASSIC_ROSTER[flex] == "RB" and pts[0, flex] == 11


def test_showdown_captain_is_top_scorer():
    pos = ["QB", "WR", "RB", "TE", "K", "DST"]
    pts = np.array([[18, 25, 10, 5, 7, -2]], float)
    total, a = best_lineup(pts, pos, SHOWDOWN, return_assignment=True)
    assert a[0][0] == 1  # CPT = WR with 25
    assert total[0] == pytest.approx(25 * 1.5 + 18 + 10 + 5 + 7 - 2)


@pytest.mark.parametrize("contest,pool", [
    (CLASSIC, ["QB", "QB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "TE"]),
    (SHOWDOWN, ["QB", "RB", "WR", "WR", "TE", "K", "DST", "WR"]),
])
def test_greedy_equals_exact_random(contest, pool):
    rng = np.random.default_rng(1)
    for _ in range(40):
        R = rng.integers(1, len(pool) + 1)
        pos = list(rng.choice(pool, R, replace=False))
        pts = rng.normal(10, 8, size=(50, R))  # includes negatives
        g, _ = solve_greedy(pts, pos, contest)
        e, _ = solve_exact(pts, pos, contest)
        assert np.allclose(g, e), (pos,)


def test_greedy_equals_brute_force_small():
    rng = np.random.default_rng(2)
    for _ in range(25):
        pos = list(rng.choice(["QB", "RB", "WR", "TE"], 5))
        pts = rng.normal(10, 6, size=(1, 5))
        assert solve_greedy(pts, pos, CLASSIC)[0][0] == pytest.approx(brute(pts[0], pos, CLASSIC))


def test_partial_roster_empty_slots_zero():
    total = best_lineup(np.array([[20.0, 7.0]]), ["QB", "QB"], CLASSIC)
    assert total[0] == 20.0  # second QB has no slot
    assert best_lineup(np.zeros((3, 0)), [], CLASSIC).tolist() == [0, 0, 0]


def test_bench_best_ball_vs_fixed():
    c = load_contest(CLASSIC_PATH)
    c.slots = (Slot("QB", frozenset({"QB"})),)
    c.bench, c.rounds = 1, 2
    pos = ["QB", "QB"]
    pts = np.array([[10, 30], [30, 10]], float)
    assert best_lineup(pts, pos, c).tolist() == [30, 30]          # best ball: max per sim
    c.lineup_mode = "fixed"
    assert best_lineup(pts, pos, c, mean_points=[21, 19]).tolist() == [10, 30]  # QB0 locked in


def test_negative_player_avoids_captain_on_partial_roster():
    total, a = best_lineup(np.array([[-9.0]]), ["RB"], SHOWDOWN, return_assignment=True)
    assert total[0] == -9.0 and a[0][0] == -1


def test_greedy_equals_brute_force_showdown():
    rng = np.random.default_rng(4)
    for _ in range(25):
        pos = list(rng.choice(["QB", "RB", "WR", "TE", "K", "DST"], rng.integers(1, 5)))
        pts = rng.normal(5, 8, size=(1, len(pos)))
        assert solve_greedy(pts, pos, SHOWDOWN)[0][0] == pytest.approx(brute(pts[0], pos, SHOWDOWN))


def test_vectorized_speed():
    import time
    pts = np.random.default_rng(3).normal(12, 6, size=(5000, 8))
    t = time.perf_counter()
    best_lineup(pts, CLASSIC_ROSTER, CLASSIC)
    assert time.perf_counter() - t < 0.1


# ---- roster feasibility (field draft model) ---------------------------------

def test_roster_limits_classic():
    assert CLASSIC.feasible(CLASSIC_ROSTER)
    assert not CLASSIC.can_add(CLASSIC_ROSTER, "QB")             # full roster
    assert not CLASSIC.can_add(["QB"], "QB")                      # one QB slot, no bench
    assert CLASSIC.can_add(["RB", "RB"], "RB")                    # third RB -> FLEX
    assert not CLASSIC.can_add(["RB", "RB", "RB"], "RB")
    assert not CLASSIC.can_add(["RB", "RB", "RB"], "K")           # K excluded
    assert CLASSIC.can_add(["WR"] * 3 + ["RB"] * 2, "TE")
    assert not CLASSIC.can_add(["WR"] * 4 + ["RB"] * 2, "RB")     # FLEX already used by WR4
    assert CLASSIC.needs(["WR"] * 4 + ["RB"] * 2) == {"QB": True, "RB": False, "WR": False, "TE": True}


def test_roster_limits_explicit_cap():
    c = load_contest("nfl_snake_showdown")
    assert c.can_add(["K"], "K")
    c.max_per_position = {"K": 1}
    assert not c.can_add(["K"], "K")
    assert c.position_cap("K") == 1 and c.position_cap("WR") == 6


def test_feasible_accepts_counter():
    assert CLASSIC.feasible(Counter({"QB": 1, "RB": 3, "WR": 3, "TE": 1}))
