"""The DK Battle Royale config as described by public explainers (2026-12-08):
7-round snake, pods of 6, QB/RB/WR/WR/TE/FLEX + 1 bench, best 6 of 7 count,
no K/DST, at least 2 NFL teams, DK classic scoring, contest-wide leaderboard."""
import json
from pathlib import Path

import numpy as np
import pytest

from ranker.contest import load_contest
from ranker.lineup import best_lineup, solve_exact
from ranker.slate import build_slates

BR = load_contest("dk_battle_royale")


def test_format():
    assert (BR.pod_size, BR.rounds, BR.roster_size, BR.bench) == (6, 7, 7, 1)
    assert [s.name for s in BR.slots] == ["QB", "RB", "WR", "WR", "TE", "FLEX"]
    assert BR.slots[-1].eligible == {"RB", "WR", "TE"}
    assert set(BR.positions) == {"QB", "RB", "WR", "TE"}
    assert BR.lineup_mode == "best_ball" and BR.min_teams == 2
    assert BR.scoring["bonuses"] == [{"stat": "pass_yds", "threshold": 300, "points": 3},
                                     {"stat": "rush_yds", "threshold": 100, "points": 3},
                                     {"stat": "rec_yds", "threshold": 100, "points": 3}]
    assert BR.slates == ("main", "primetime", "friday", "saturday") and 0 < BR.target_percentile < 1
    assert not BR.verified
    assert BR.is_laminar()


def test_best_six_of_seven():
    pos = ["QB", "QB", "RB", "WR", "WR", "TE", "WR"]
    pts = np.array([[15, 25, 10, 12, 11, 6, 13],     # bench QB outscores starter -> he counts
                    [25, 15, 10, 12, 11, 6, 13]])
    total, a = best_lineup(pts, pos, BR, return_assignment=True)
    assert total.tolist() == [25 + 10 + 13 + 12 + 6 + 11, 25 + 10 + 13 + 12 + 6 + 11]
    assert a[0][0] == 1 and a[1][0] == 0
    assert np.allclose(total, solve_exact(pts, pos, BR)[0])


def test_bench_qb_cannot_flex():
    pos = ["QB", "QB", "RB", "WR", "WR", "TE", "TE"]
    pts = np.array([[20, 19, 10, 9, 8, 7, 1]], float)
    # FLEX goes to TE2 (1 pt), never to QB2 (19)
    assert best_lineup(pts, pos, BR)[0] == 20 + 10 + 9 + 8 + 7 + 1


def test_position_caps():
    assert BR.position_cap("QB") == 2      # QB + bench
    assert BR.position_cap("RB") == 3      # RB + FLEX + bench
    assert BR.position_cap("WR") == 4
    assert BR.position_cap("TE") == 3
    assert not BR.can_add(["QB"], "K")
    assert BR.can_add(["QB"], "QB")
    assert not BR.can_add(["QB", "QB"], "QB")
    assert not BR.can_add(["RB", "RB", "RB"], "RB")
    # QB, RB + 3 WR: FLEX holds WR3; one bench spot left for any position
    assert BR.can_add(["QB", "RB", "WR", "WR", "WR"], "RB")
    assert not BR.can_add(["QB", "WR", "WR", "WR", "WR"], "WR")
    # two non-QB, non-TE fillers used both FLEX and bench -> TE still needed, QB impossible
    assert BR.needs(["RB", "RB", "RB", "WR", "WR"]) == {"QB": True, "RB": False, "WR": False, "TE": True}


def test_min_two_teams():
    roster = ["QB", "RB", "WR", "WR", "TE", "WR"]
    teams = ["BUF"] * 6
    assert not BR.can_add(roster, "RB", teams, "BUF")     # 7th pick from the same team -> 1 team
    assert BR.can_add(roster, "RB", teams, "MIA")
    assert BR.can_add(roster[:5], "RB", teams[:5], "BUF")  # one pick left can still add a team
    assert BR.feasible(roster, teams)                       # incomplete roster is fine


def test_main_slate_from_fixture():
    import gzip
    fx = json.loads(gzip.decompress((Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz").read_bytes()))
    from ranker.config import load_priors
    from ranker.normalize import build_player_table
    df, meta = build_player_table(fx["bodies"], 2026, 14, load_priors())
    slates, warn = build_slates(meta["games"], ["main", "primetime", "sunday", "full", "game"])
    by = {s.id: s for s in slates}
    assert by["primetime"].teams == {"MIN", "NE", "BUF", "GB", "PIT", "JAC"}
    assert by["primetime"].teams.isdisjoint(by["main"].teams)
    # primetime locks at TNF kickoff (Thu 8:15 PM ET), main at Sunday 1:00 PM ET
    from datetime import datetime
    from ranker.slate import ET
    assert datetime.fromtimestamp(by["primetime"].lock_ts, ET).strftime("%a %H:%M") == "Thu 20:15"
    assert datetime.fromtimestamp(by["main"].lock_ts, ET).strftime("%a %H:%M") == "Sun 13:00"
    assert by["primetime"].locked(by["primetime"].lock_ts) and not by["main"].locked(by["primetime"].lock_ts)
    assert len(by["main"].teams) == 24 and len(by["sunday"].teams) == 26 and len(by["full"].teams) == 30
    assert {"MIN", "NE", "BUF", "GB", "PIT", "JAC"}.isdisjoint(by["main"].teams)  # TNF, SNF, MNF out
    assert len([s for s in slates if "-" in s.id]) == 15
    assert not warn
