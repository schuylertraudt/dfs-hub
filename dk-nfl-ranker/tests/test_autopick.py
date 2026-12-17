import copy
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ranker.autopick import (Engine, Scorer, ListState, affected, boards_for, build_list, evaluate, field_models,
                             list_from_rank, make_bank, moved, optimize, score, draw_pods, HitObjective, settle,
                             value_order)
from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.field import field_adp
from ranker.normalize import build_player_table
from ranker.sim import prepare, simulate
from ranker.slate import build_slates, slate_players

FIX = Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz"
BR = load_contest("dk_battle_royale")
FIELDS = [{"name": "ecr", "order": "ecr", "sd": 2.0, "slope": 0.25},
          {"name": "projection", "order": "projection", "sd": 2.0, "slope": 0.25}]


@pytest.fixture(scope="module")
def setup():
    pri = copy.deepcopy(load_priors())
    pri["sim"]["n_sims"] = 600
    fx = json.loads(gzip.decompress(FIX.read_bytes()))
    df, meta = build_player_table(copy.deepcopy(fx["bodies"]), 2026, 14, pri)
    out = {}
    for sl in build_slates(meta["games"], ["main", "primetime"])[0]:
        pool = prepare(df, slate_players(df[df["position"].isin(BR.positions)], sl).index, BR.scoring, pri)
        P = simulate(pool, BR.scoring, pri, seed=3).points
        out[sl.id] = (pool, P, field_adp(pool, P.mean(0), BR))
    return out


def _bank(pool, P, adp, per_slot=3, seed=1):
    eng = Engine(pool, BR)
    fields = field_models(pool, P, BR, FIELDS, adp)
    rng = np.random.default_rng(seed)
    obj = HitObjective(P, pool["position"].to_numpy(), BR, 5.0)
    obj.fit(fields, draw_pods(eng, fields, BR, 40, rng))
    bank = make_bank(fields, BR, per_slot, rng)
    sc = Scorer(obj, BR, np.arange(P.shape[0]))
    return eng, fields, bank, sc


@pytest.mark.parametrize("slate", ["main", "primetime"])
def test_engine_rosters_legal(setup, slate):
    pool, P, adp = setup[slate]
    eng = Engine(pool, BR)
    pos, teams = pool["position"].to_numpy(), pool["team"].to_numpy()
    rng = np.random.default_rng(0)
    L = list_from_rank(adp)
    for me in (-1, 0, 5):
        for _ in range(10):
            ros, mine, masks = eng.run(boards_for(adp, 2.0, 0.25, BR.pod_size, rng), me, L)
            assert (ros >= 0).all() and len(set(ros.ravel())) == ros.size      # every pick made, once
            for r in ros:
                c = Counter(pos[r])
                assert BR.feasible(c, list(teams[r]))
                assert c["QB"] == 1 or c["QB"] == 2
                assert c["TE"] >= 1
            if me >= 0:
                assert (mine >= 0).all() and set(mine) == set(ros[me])


def test_engine_my_pick_is_highest_listed_legal(setup):
    pool, P, adp = setup["main"]
    eng = Engine(pool, BR)
    rng = np.random.default_rng(1)
    L = rng.permutation(len(pool))
    rank = np.empty(len(L), int)
    rank[L] = np.arange(len(L))
    for _ in range(10):
        _, mine, masks = eng.run(boards_for(adp, 2.0, 0.25, BR.pod_size, rng), 2, L)
        for r, i in enumerate(mine):
            legal = np.nonzero(masks[r])[0]
            assert i == legal[np.argmin(rank[legal])]


def test_affected_finds_exactly_the_changed_drafts(setup):
    pool, P, adp = setup["primetime"]
    eng, fields, bank, sc = _bank(pool, P, adp)
    st = evaluate(eng, bank, sc, list_from_rank(adp))
    rng = np.random.default_rng(7)
    for _ in range(25):
        a = int(rng.integers(0, 40))
        b = int(np.clip(a + rng.integers(-12, 13), 0, len(pool) - 1))
        if a == b:
            continue
        L1 = moved(st.L, a, b)
        aff = set(affected(st, a, b).tolist())
        for d in range(len(bank.fid)):
            _, mine, _ = eng.run(bank.boards[d], int(bank.slot[d]), L1)
            assert (d in aff) == (not np.array_equal(mine, st.choices[d])), (a, b, d)


def test_optimize_never_lowers_training_score_and_settle_keeps_it(setup):
    pool, P, adp = setup["primetime"]
    eng, fields, bank, sc = _bank(pool, P, adp, per_slot=4)
    L0 = list_from_rank(value_order(P.mean(0), pool, BR))
    j0 = score(evaluate(eng, bank, sc, L0), bank)
    st, n = optimize(eng, bank, sc, L0, min_z=0.5, max_passes=2, time_budget_s=30)
    j1 = score(st, bank)
    assert j1 >= j0 - 1e-12
    # the incremental state matches a fresh evaluation of the final list
    fresh = evaluate(eng, bank, sc, st.L)
    assert np.array_equal(fresh.choices, st.choices) and abs(score(fresh, bank) - j1) < 1e-12
    reach = min(int(st.rank[st.choices[st.choices >= 0]].max()) + 6, len(pool) - 1)
    settle(st, adp, reach)
    again = evaluate(eng, bank, sc, st.L)
    assert np.array_equal(again.choices, fresh.choices)
    assert sorted(st.L.tolist()) == list(range(len(pool)))


@pytest.mark.parametrize("slate", ["main", "primetime"])
def test_build_list_publishes_a_sane_autopick_list(setup, slate):
    """The published list is a permutation, never scores below the best baseline on held-out
    drafts, and drafts best-ball-sane rosters (one QB, at most two TEs most of the time)."""
    pool, P, adp = setup[slate]
    cfg = {"fields": FIELDS, "threshold_pods": 60, "hit_softness": 5.0, "drafts_per_slot": 4,
           "test_drafts_per_slot": 4, "min_z": 2.0, "max_passes": 2, "time_budget_s": 30}
    r = build_list(pool, P, BR, adp, cfg, seed=9)
    assert sorted(r.table["pre_rank"]) == list(range(1, len(pool) + 1))
    ho = r.scorecard["held_out"]
    assert ho[r.source]["p_top1"] >= max(v["p_top1"] for k, v in ho.items() if k != "optimized") - 1e-9
    prof = ho[r.source]["rosters"]
    assert prof["QB"].get("1", 0) >= 0.8
    assert prof["TE"].get("1", 0) + prof["TE"].get("2", 0) >= 0.95
    assert r.T.shape == (P.shape[0],)
    share = r.table["my_share"].to_numpy()
    assert share.sum() == pytest.approx(BR.roster_size, abs=0.01)
    dead = pool["p_play"].to_numpy() == 0
    if dead.any():                               # certain scratches never drafted
        assert share[dead].max() == 0


def test_build_list_previous_list_is_a_baseline(setup):
    pool, P, adp = setup["primetime"]
    cfg = {"fields": FIELDS[:1], "threshold_pods": 30, "hit_softness": 5.0, "drafts_per_slot": 2,
           "test_drafts_per_slot": 2, "min_z": 2.0, "max_passes": 1, "time_budget_s": 10}
    prev = list(np.argsort(adp))[:-3]            # three players missing from the last build
    r = build_list(pool, P, BR, adp, cfg, seed=2, prev_list=prev)
    assert "previous" in r.scorecard["held_out"]


def test_segment_finds_steps():
    from ranker.autopick import segment
    x = np.array([5.0, 5.1, 4.9, 3.0, 3.1, 2.9, 3.0, 1.0, 1.1])
    assert segment(x, 0.5).tolist() == [1, 1, 1, 2, 2, 2, 2, 3, 3]
    assert segment(x, 1e6).tolist() == [1] * 9
    assert segment(np.zeros(0), 1.0).tolist() == []


def test_list_tiers_overall_and_position():
    from ranker.autopick import list_tiers
    L = np.array([0, 1, 2, 3, 4, 5, 6])
    v = np.array([1.0, 0.98, 0.5, 0.49, 0.1, 0.0, 0.0])
    pos = np.array(["WR", "RB", "WR", "RB", "WR", "QB", "QB"])
    tier, pt = list_tiers(L, v, pos, reach=4, kappa=0.1)
    assert tier.tolist() == [1, 1, 2, 2, 3, 4, 4]                # players past the reach: one last tier
    assert pt[[0, 2, 4]].tolist() == [1, 2, 3] and pt[[1, 3]].tolist() == [1, 2] and pt[[5, 6]].tolist() == [1, 1]
