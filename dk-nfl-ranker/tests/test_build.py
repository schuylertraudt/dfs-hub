import copy
import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ranker.build import run
from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.export import mark_stale, publish_slate, read_bin, to_int16, update_index, write_bin
from ranker.field import (field_adp, group_best, leaderboard_threshold, replacement_counts, roster_scores,
                          simulate_pods, snake_picks)
from ranker.lineup import best_lineup
from ranker.normalize import build_player_table
from ranker.rank import availability_curves, draft_order, pre_rank
from ranker.sim import prepare, simulate
from ranker.slate import build_slates, slate_players

FIX = Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz"
BR = load_contest("dk_battle_royale")


def small_priors():
    p = copy.deepcopy(load_priors())
    p["sim"]["n_sims"] = 600
    p["field_model"]["n_pods"] = 80
    p["rank"].update(n_base=20, my_drafts_per_slot=4)
    return p


@pytest.fixture(scope="module")
def fx():
    return json.loads(gzip.decompress(FIX.read_bytes()))


@pytest.fixture(scope="module")
def slate_state(fx):
    pri = small_priors()
    df, meta = build_player_table(copy.deepcopy(fx["bodies"]), 2026, 14, pri)
    out = {}
    for sl in build_slates(meta["games"], ["main", "primetime"])[0]:
        pool = prepare(df, slate_players(df[df["position"].isin(BR.positions)], sl).index, BR.scoring, pri)
        res = simulate(pool, BR.scoring, pri, seed=3)
        adp = field_adp(pool, res.points.mean(0), BR)
        rng = np.random.default_rng(3)
        field = simulate_pods(pool, adp, BR, 80, 3.0, rng)
        out[sl.id] = (pool, res, adp, field)
    return out


# ---- sims.bin ----------------------------------------------------------------

def test_sims_bin_round_trip(tmp_path):
    x = np.random.default_rng(0).gamma(2.0, 6.0, size=(500, 37)).astype(np.float32)
    x[0, 0] = 0.0
    x[1, 1] = 4000.0                       # clipped at int16 max / 10
    write_bin(tmp_path / "s.bin", x)
    assert (tmp_path / "s.bin").stat().st_size == 500 * 37 * 2
    y = read_bin(tmp_path / "s.bin", (500, 37))
    assert y[1, 1] == pytest.approx(3276.7)
    m = np.ones_like(x, bool)
    m[1, 1] = False
    assert np.abs(y - x)[m].max() <= 0.05 + 1e-6
    raw = np.frombuffer((tmp_path / "s.bin").read_bytes(), dtype="<i2")
    assert raw[37] == to_int16(x[1, 0])    # row-major: second row starts at element 37


# ---- field model -------------------------------------------------------------

def test_field_adp_keeps_positional_ecr_order(slate_state):
    pool, res, adp, _ = slate_state["main"]
    for pos, g in pool.assign(adp=adp).groupby("position"):
        live = g[g["p_play"] > 0].sort_values("ecr_rank")
        assert (np.diff(live["adp"].to_numpy()) > 0).all(), pos
    assert sorted(adp) == list(range(1, len(pool) + 1))
    # a full pod rosters 42 players: dedicated slots, then FLEX and bench from RB/WR/TE
    means = res.points.mean(0)
    vals = {q: np.sort(means[(pool["position"] == q).to_numpy() & (pool["p_play"] > 0).to_numpy()])[::-1]
            for q in BR.positions}
    n = replacement_counts(BR, vals)
    assert sum(n.values()) == BR.pod_size * BR.roster_size
    assert n["QB"] == 6 and n["TE"] >= 6 and n["RB"] >= 6 and n["WR"] >= 12
    assert n["RB"] + n["WR"] + n["TE"] == 36                      # 6 x (RB, WR, WR, TE, FLEX, BN)
    # value over replacement: not every starting QB goes before the top RB/WR
    qbs = pool.assign(adp=adp)[pool["position"] == "QB"]["adp"].sort_values()
    assert qbs.iloc[2] > 6


def test_replacement_counts_flex_and_bench():
    vals = {"QB": np.array([25.0] * 10), "RB": np.array([20.0] * 30),
            "WR": np.array([10.0] * 30), "TE": np.array([30.0] * 30)}
    n = replacement_counts(BR, vals)
    # FLEX and bench go to the best remaining flex-eligible position (TE here), never to QB
    assert n == {"QB": 6, "RB": 6, "WR": 12, "TE": 18}


@pytest.mark.parametrize("slate", ["main", "primetime"])
def test_field_draft_respects_roster_limits(slate_state, slate):
    pool, _, _, field = slate_state[slate]
    pos, teams = pool["position"].to_numpy(), pool["team"].to_numpy()
    assert field.short_rosters == 0
    assert field.rosters.shape == (80 * BR.pod_size, BR.roster_size)
    for r in field.rosters:
        assert (r >= 0).all() and len(set(r)) == BR.roster_size
        assert BR.feasible(Counter(pos[r]), list(teams[r]))
        c = Counter(pos[r])
        assert c["QB"] >= 1 and c["TE"] >= 1 and c["QB"] <= 2 and c["RB"] <= 3 and c["WR"] <= 4
    for pod in range(80):                    # each player at most once per pod
        members = field.rosters[pod * BR.pod_size:(pod + 1) * BR.pod_size].ravel()
        assert len(set(members)) == len(members)
    pk = field.pick_no
    assert ((pk > 0).sum(1) == BR.pod_size * BR.rounds).all()


def test_snake_picks():
    assert snake_picks(BR, 0) == [1, 12, 13, 24, 25, 36, 37]
    assert snake_picks(BR, 5) == [6, 7, 18, 19, 30, 31, 42]


def test_fast_group_scorer_matches_solver(slate_state):
    pool, res, _, field = slate_state["main"]
    pos = pool["position"].to_numpy()
    rs = field.rosters[:40]
    fast = roster_scores(res.points, rs, pos, BR)
    ref = np.stack([best_lineup(res.points[:, r], list(pos[r]), BR) for r in rs], 1)
    assert np.allclose(fast, ref, atol=1e-3)


def test_threshold_is_field_quantile(slate_state):
    pool, res, _, field = slate_state["primetime"]
    T, scores = leaderboard_threshold(res.points, field, pool["position"].to_numpy(), BR)
    assert T.shape == (res.points.shape[0],)
    frac_above = (scores >= T[:, None]).mean(1)
    assert np.allclose(frac_above.mean(), BR.target_percentile, atol=0.005)
    assert (T > np.median(scores, axis=1)).all()


# ---- ranking -------------------------------------------------------------------

def test_pre_rank_and_draft_order(slate_state):
    pool, res, adp, field = slate_state["primetime"]
    pos = pool["position"].to_numpy()
    T, _ = leaderboard_threshold(res.points, field, pos, BR)
    rng = np.random.default_rng(1)
    val = pre_rank(pool, res.points, T, adp, field, BR, 20, 0.2, rng)
    dead = pool["p_play"].to_numpy() == 0
    if dead.any():
        assert val["value_rank"][dead].min() > val["value_rank"][~dead].max()
    assert sorted(val["value_rank"]) == list(range(1, len(pool) + 1))
    order = draft_order(pool, val["rank_score"].to_numpy(), adp, field, BR, 4, 3.0, 0.02, rng)
    assert sorted(order["pre_rank"]) == list(range(1, len(pool) + 1))
    by_rank = order.sort_values("pre_rank")
    assert np.isfinite(by_rank["order_key"]).all()
    assert (np.diff(by_rank["order_key"].to_numpy()) >= 0).all()
    assert (val["gain_se"] >= 0).all() and (val["gain_se"] > 0).any()


def test_scrubs_ordered_by_ceiling(slate_state):
    """Regression: near-zero-value players used to be ordered by sim noise and leverage, putting
    0-point backups (Gilliam) over real producers. Players I never draft now fall back to
    max(field ADP, shrunk value rank), and the shrinkage prior is ceiling over replacement."""
    pool, res, adp, field = slate_state["primetime"]
    pos = pool["position"].to_numpy()
    T, _ = leaderboard_threshold(res.points, field, pos, BR)
    rng = np.random.default_rng(3)
    val = pre_rank(pool, res.points, T, adp, field, BR, 20, 0.2, rng)
    gmax = float(np.abs(val["gain"]).max()) or 1.0
    ceil = np.percentile(res.points, 90, axis=0)
    order = draft_order(pool, val["rank_score"].to_numpy(), adp, field, BR, 4, 3.0, 0.05, rng,
                        points=res.points, T=T, gain_scale=gmax, ceiling=ceil,
                        value_se=val["rank_score_se"].to_numpy())
    alive = pool["p_play"].to_numpy() > 0
    tail = order[(order["my_share"].to_numpy() == 0) & alive]
    tc = ceil[pool.index.get_indexer(tail.index)]
    if len(tail) >= 10:
        from scipy.stats import spearmanr
        assert spearmanr(tail["tail_score"], tc).statistic > 0.5


def test_ownership_weight_blends_fixed_threshold(slate_state):
    pool, res, adp, field = slate_state["main"]
    pos = pool["position"].to_numpy()
    T, scores = leaderboard_threshold(res.points, field, pos, BR)
    Tf = float(np.quantile(scores, 1 - BR.target_percentile))
    a = pre_rank(pool, res.points, T, adp, field, BR, 10, 0.2, np.random.default_rng(5))
    b = pre_rank(pool, res.points, T, adp, field, BR, 10, 0.2, np.random.default_rng(5),
                 T_fixed=Tf, ownership_weight=1.0)
    c = pre_rank(pool, res.points, T, adp, field, BR, 10, 0.2, np.random.default_rng(5),
                 T_fixed=Tf, ownership_weight=0.0)
    assert np.allclose(a["gain"], b["gain"])                 # weight 1 = the ownership-aware gain
    assert not np.allclose(a["gain"], c["gain"])
    assert np.isfinite(c["gain"]).all() and (c["gain_se"] >= 0).all()


def test_unwanted_players_never_above_wanted(slate_state):
    """Regression: field ADP used to pull players I never draft and whose value is negative
    (Corum, ADP 18) above players I draft with clearly positive value."""
    pool, res, adp, field = slate_state["main"]
    pos = pool["position"].to_numpy()
    T, _ = leaderboard_threshold(res.points, field, pos, BR)
    rng = np.random.default_rng(4)
    val = pre_rank(pool, res.points, T, adp, field, BR, 20, 0.2, rng)
    gmax = float(np.abs(val["gain"]).max()) or 1.0
    order = draft_order(pool, val["rank_score"].to_numpy(), adp, field, BR, 4, 3.0, 0.05, rng,
                        points=res.points, T=T, gain_scale=gmax,
                        ceiling=np.percentile(res.points, 90, axis=0),
                        value_se=val["rank_score_se"].to_numpy(), share_full=0.5)
    share, ts = order["my_share"].to_numpy(), order["tail_score"].to_numpy()
    unwanted = (share == 0) & (ts < 0) & (ts > -1e8)
    wanted = (share >= 0.5) & (ts > 0)
    if unwanted.any() and wanted.any():
        assert order["pre_rank"].to_numpy()[unwanted].min() > np.median(order["pre_rank"].to_numpy()[wanted])


@pytest.mark.parametrize("slate", ["main", "primetime"])
def test_draft_order_builds_sane_rosters(slate_state, slate):
    """Regression: the simulated drafter used to take 3 TEs (scarcity without roster needs),
    then 2 QBs (flat bench discount). A best-ball BR roster wants one QB and one or two TEs."""
    pool, res, adp, field = slate_state[slate]
    pos = pool["position"].to_numpy()
    T, _ = leaderboard_threshold(res.points, field, pos, BR)
    rng = np.random.default_rng(2)
    val = pre_rank(pool, res.points, T, adp, field, BR, 20, 0.2, rng)
    gmax = float(np.abs(val["gain"]).max()) or 1.0
    order = draft_order(pool, val["rank_score"].to_numpy(), adp, field, BR, 6, 3.0, 0.05, rng,
                        points=res.points, T=T, gain_scale=gmax)
    per_roster = order.groupby(pos)["my_share"].sum()
    assert per_roster.sum() == pytest.approx(BR.roster_size, abs=0.05)
    assert per_roster["QB"] <= 1.3
    assert per_roster["TE"] <= 2.0 + 1e-9                 # was ~3: TE, FLEX and bench
    assert per_roster["RB"] >= 1.0 and per_roster["WR"] >= 2.0


def test_availability_curves(slate_state):
    _, _, adp, field = slate_state["main"]
    a = availability_curves(field, 42)
    assert np.allclose(a[:, 0], 1.0)
    assert (np.diff(a, axis=1) <= 1e-12).all()             # survival only falls
    first = int(np.argmin(adp))
    assert a[first, 12] < 0.05                               # ADP 1 is gone by pick 12


# ---- export / publish -------------------------------------------------------------

def _players(n, ranks):
    return pd.DataFrame({"name": [f"p{i}" for i in range(n)], "pre_rank": ranks}, index=pd.Index(range(100, 100 + n)))


def test_publish_rank_change_and_index(tmp_path):
    pts = np.ones((10, 3), np.float32)
    publish_slate(tmp_path, "s1", _players(3, [1, 2, 3]), pts, np.ones(10), {"x": 1})
    update_index(tmp_path, {"dir": "s1", "lock_ts": 5})
    p = publish_slate(tmp_path, "s1", _players(3, [3, 1, 2]), pts, np.ones(10), {"x": 2})
    pl = json.loads((p / "players.json").read_text())
    assert [x["rank_change"] for x in pl] == [-2, 1, 1]           # previous minus current
    meta = json.loads((p / "meta.json").read_text())
    assert meta["files"]["sims"]["shape"] == [10, 3] and meta["previous_build_found"]
    assert not list(tmp_path.glob(".staging-*")) and not list(tmp_path.glob(".old-*"))
    update_index(tmp_path, {"dir": "gone", "lock_ts": 1})
    idx = update_index(tmp_path)
    assert [s["dir"] for s in idx["slates"]] == ["s1"]              # missing dirs dropped


def test_publish_rank_change_new_player(tmp_path):
    pts = np.ones((10, 3), np.float32)
    publish_slate(tmp_path, "s1", _players(2, [1, 2]), np.ones((10, 2), np.float32), np.ones(10), {})
    p = publish_slate(tmp_path, "s1", _players(3, [2, 1, 3]), pts, np.ones(10), {})   # id 102 is new
    pl = json.loads((p / "players.json").read_text())
    assert [x["rank_change"] for x in pl] == [-1, 1, None]
    assert [x["prev_pre_rank"] for x in pl] == [1, 2, None]


def test_mark_stale_keeps_build(tmp_path):
    publish_slate(tmp_path, "s1", _players(2, [1, 2]), np.ones((4, 2), np.float32), np.ones(4), {"warnings": []})
    update_index(tmp_path, {"dir": "s1", "lock_ts": 5, "season": 2026, "week": 14})
    assert mark_stale(tmp_path, "API down", 2026, 14) == ["s1"]
    meta = json.loads((tmp_path / "s1" / "meta.json").read_text())
    assert meta["stale"] and meta["freshness_warnings"][0]["message"] == "API down"
    assert (tmp_path / "s1" / "sims.bin").exists()
    assert json.loads((tmp_path / "index.json").read_text())["slates"][0]["stale"]


def test_end_to_end_build(fx, tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    for tag, body in fx["bodies"].items():
        (snap / f"{tag}.json").write_text(json.dumps({"body": body}))
    (snap / "manifest.json").write_text(json.dumps(fx["manifest"]))
    out = tmp_path / "out"
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    built = run(from_snapshot=snap, out_root=out, now=now, priors=small_priors())
    assert len(built) == 2
    idx = json.loads((out / "index.json").read_text())
    assert [s["slate"] for s in idx["slates"]] == ["primetime", "main"]   # sorted by lock
    for s in idx["slates"]:
        d = out / s["dir"]
        meta = json.loads((d / "meta.json").read_text())
        players = json.loads((d / "players.json").read_text())
        S, N = meta["files"]["sims"]["shape"]
        assert S == 600 and N == len(players) == s["n_players"]
        sims = read_bin(d / "sims.bin", (S, N))
        means = np.array([p["mean"] for p in players])
        assert np.allclose(sims.mean(0), means, atol=0.06)
        assert [p["pre_rank"] for p in players] == list(range(1, N + 1))
        assert read_bin(d / "thresholds.bin", (S,)).mean() == pytest.approx(meta["threshold"]["mean"], abs=0.06)
        assert any("not verified" in w for w in meta["warnings"])
        assert {"id", "name", "team", "opp", "position", "injury_status", "p_play", "mean", "p50", "p90", "p99",
                "ecr_rank", "field_adp", "pre_rank", "ecr_tier"} <= set(players[0])
    # after primetime locks, a rebuild leaves it alone
    later = datetime(2026, 12, 11, 2, tzinfo=timezone.utc)
    built2 = run(from_snapshot=snap, out_root=out, now=later, priors=small_priors())
    assert len(built2) == 1 and built2[0].endswith("main")
