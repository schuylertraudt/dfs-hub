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
from ranker.autopick import Engine, boards_for
from ranker.field import field_adp, group_best, replacement_counts, roster_scores, snake_picks
from ranker.lineup import best_lineup
from ranker.normalize import build_player_table
from ranker.sim import prepare, simulate
from ranker.slate import build_slates, slate_players

FIX = Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz"
BR = load_contest("dk_battle_royale")


def small_priors():
    p = copy.deepcopy(load_priors())
    p["sim"]["n_sims"] = 600
    p["autopick"].update(threshold_pods=60, drafts_per_slot=3, test_drafts_per_slot=3, max_passes=1,
                         time_budget_s=20)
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
        eng = Engine(pool, BR)
        field = np.vstack([eng.run(boards_for(adp, 3.0, 0.0, BR.pod_size, rng), record=False)[0] for _ in range(80)])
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
    assert field.shape == (80 * BR.pod_size, BR.roster_size)
    for r in field:
        assert (r >= 0).all() and len(set(r)) == BR.roster_size
        assert BR.feasible(Counter(pos[r]), list(teams[r]))
        c = Counter(pos[r])
        assert c["QB"] >= 1 and c["TE"] >= 1 and c["QB"] <= 2 and c["RB"] <= 3 and c["WR"] <= 4
    for pod in range(80):                    # each player at most once per pod
        members = field[pod * BR.pod_size:(pod + 1) * BR.pod_size].ravel()
        assert len(set(members)) == len(members)


def test_snake_picks():
    assert snake_picks(BR, 0) == [1, 12, 13, 24, 25, 36, 37]
    assert snake_picks(BR, 5) == [6, 7, 18, 19, 30, 31, 42]


def test_fast_group_scorer_matches_solver(slate_state):
    pool, res, _, field = slate_state["main"]
    pos = pool["position"].to_numpy()
    rs = field[:40]
    fast = roster_scores(res.points, rs, pos, BR)
    ref = np.stack([best_lineup(res.points[:, r], list(pos[r]), BR) for r in rs], 1)
    assert np.allclose(fast, ref, atol=1e-3)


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
    built = run(from_snapshot=snap, out_root=out, now=now, priors=small_priors(), data_dir=tmp_path / "nodata")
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
        tiers = [p["tier"] for p in sorted(players, key=lambda p: p["pre_rank"])]
        assert tiers[0] == 1 and tiers == sorted(tiers)            # contiguous along the list
        assert all(p["pos_tier"] >= 1 for p in players)
        assert {"id", "name", "team", "opp", "position", "injury_status", "p_play", "mean", "p50", "p90", "p99",
                "ecr_rank", "field_adp", "pre_rank", "ecr_tier", "my_share", "field_drafted"} <= set(players[0])
        sc = meta["scorecard"]
        assert sc["published"] in sc["held_out"]
        best_base = max(v["p_top1"] for k, v in sc["held_out"].items() if k != "optimized")
        assert sc["held_out"][sc["published"]]["p_top1"] >= best_base - 1e-9
        assert meta["field_model"]["adp_noise_sd"] > 0
    # DK ADP uploaded for main: field drafts from it, and a DK-format ranking file is published
    data = tmp_path / "data"
    from ranker import dk_adp
    dk_adp.save(data, "main", (Path(__file__).parent / "fixtures" / "dk_predraft_main.csv").read_text(),
                now=now.timestamp())
    run(from_snapshot=snap, out_root=out, now=now, priors=small_priors(), slates=["main"], data_dir=data)
    d = out / "2026-w14-dk_battle_royale-main"
    meta = json.loads((d / "meta.json").read_text())
    players = json.loads((d / "players.json").read_text())
    assert meta["dk_adp"]["matched_ranked"] >= 0.8 and meta["scorecard"]["adp_source"] == "DraftKings"
    assert meta["files"]["dk_rankings"] == "dk_rankings.csv"
    rows = (d / "dk_rankings.csv").read_text().splitlines()
    assert rows[0] == "ID,Name,Position,ADP,Team" and len(rows) == 601
    # the page rebuilds the same file from dk_template.json in any list's order
    tpl = json.loads((d / meta["files"]["dk_template"]).read_text())
    rank = {p["id"]: p["pre_rank"] for p in players}
    ranked = sorted((r for r in tpl["rows"] if r["pid"] in rank), key=lambda r: rank[r["pid"]])
    rest = [r for r in tpl["rows"] if r["pid"] not in rank]
    fmt = lambda v: "" if v is None else str(v)
    rebuilt = [",".join(tpl["columns"])] + [",".join(fmt(r[c]) for c in tpl["columns"]) for r in ranked + rest]
    assert [x.split(",")[0] for x in rebuilt] == [x.split(",")[0] for x in rows]          # same DK IDs, same order
    assert len(tpl["rows"]) == 600 and sum(r["pid"] is not None for r in tpl["rows"]) == meta["dk_adp"]["pool_matched"]
    top = min(players, key=lambda p: p["pre_rank"])
    assert rows[1].split(",")[1] == top["name"]
    jsn = next(p for p in players if p["name"] == "Jaxon Smith-Njigba")
    assert jsn["field_adp"] == 1 and jsn["dk_adp"] == pytest.approx(1.441, abs=0.01)
    # a file uploaded long before the slate is ignored, with a warning
    dk_adp.save(data, "main", (Path(__file__).parent / "fixtures" / "dk_predraft_main.csv").read_text(),
                now=now.timestamp() - 30 * 86400)
    run(from_snapshot=snap, out_root=out, now=now, priors=small_priors(), slates=["main"], data_dir=data)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["dk_adp"] is None and any("DK ADP file was uploaded before" in w for w in meta["warnings"])
    assert not (d / "dk_rankings.csv").exists()
    assert meta["settings"]["ceiling"]["value"] == "top1" and meta["rank"]["target_percentile"] == 0.01
    T1 = meta["threshold"]["mean"]

    # other settings combinations (ranker.variants), for the first two projection settings
    from ranker import variants
    jobs = variants.jobs_for(out, now.timestamp())
    jobs = [j for j in jobs if j["dir"].endswith("main")][:2]
    assert jobs[0]["group"] == {"volatility": "half", "injuries": "fp"} and len(jobs[0]["ceilings"]) == 3
    assert jobs[1]["group"]["injuries"] == "status" or jobs[1]["group"]["volatility"] != "half"
    for j in jobs:
        variants.run_group({**j, "priors": small_priors()})
    idx = json.loads((d / "variants.json").read_text())
    assert idx["build"] == meta["built_utc"] and idx["total"] == 24 and len(idx["done"]) == 1 + 3 + 4
    ids = {p["id"] for p in players}
    for k, info in idx["done"].items():
        if k == variants.DEFAULT_KEY:
            continue
        rows = json.loads((d / info["file"]).read_text())
        assert {r["id"] for r in rows} == ids and sorted(r["pre_rank"] for r in rows) == list(range(1, len(ids) + 1))
    top20 = {r["id"]: r for r in json.loads((d / "variants" / "top20.half.fp.json").read_text())}
    assert all(top20[p["id"]]["mean"] == pytest.approx(p["mean"], abs=0.01) for p in players)   # same sims
    g = jobs[1]["group"]
    tag = f"{g['volatility']}.{g['injuries']}"
    S_, N_ = meta["files"]["sims"]["shape"]
    assert read_bin(d / "variants" / f"sims-{tag}.bin", (S_, N_)).shape == (S_, N_)
    assert read_bin(d / "variants" / f"thr-{tag}.bin", (S_,)).mean() == pytest.approx(meta["threshold"]["mean"], rel=0.15)
    if g["injuries"] == "status":
        vrows = json.loads((d / "variants" / f"top1.{tag}.json").read_text())
        q = {p["id"] for p in players if p["injury_status"] == "Q"}
        assert all(r["p_play"] == pytest.approx(0.75) for r in vrows if r["id"] in q)
    # a new build resets the index and keeps the old lists as starting points; a stale run writes nothing
    run(from_snapshot=snap, out_root=out, now=now, priors=small_priors(), slates=["main"], data_dir=data)
    assert (d / "variants_prev" / "top20.half.fp.json").exists() and not (d / "variants").exists()
    assert variants.run_group({**jobs[0], "priors": small_priors()}) == []
    # a failing group is recorded in variants.json for the page
    jobs = [j for j in variants.jobs_for(out, now.timestamp()) if j["dir"].endswith("main")]
    variants.run_group_safe({**jobs[0], "priors": {"broken": True}})
    idx = json.loads((d / "variants.json").read_text())
    assert "KeyError" in idx["errors"]["half.fp"]
    assert "errors" not in json.loads((variants.jobs_for(out, now.timestamp()) and d / "variants.json").read_text())
    assert not (d / "variants").exists()

    # after primetime locks, a rebuild leaves it alone
    later = datetime(2026, 12, 11, 2, tzinfo=timezone.utc)
    built2 = run(from_snapshot=snap, out_root=out, now=later, priors=small_priors(), data_dir=tmp_path / "nodata")
    assert len(built2) == 1 and built2[0].endswith("main")
