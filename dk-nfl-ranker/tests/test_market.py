import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import poisson

from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.market import CHANGED, apply_market, game_lines, implied, market_table, ou_estimate, poisson_mean
from ranker.normalize import build_player_table
from ranker.scoring import score_table

FIX = Path(__file__).parent / "fixtures"
BR = load_contest("dk_battle_royale")


@pytest.fixture(scope="module")
def bp():
    return json.loads(gzip.decompress((FIX / "bp_2026_w14.json.gz").read_bytes()))


@pytest.fixture(scope="module")
def table():
    fx = json.loads(gzip.decompress((FIX / "fp_2026_w14.json.gz").read_bytes()))
    df, _ = build_player_table(copy.deepcopy(fx["bodies"]), 2026, 14, load_priors())
    return df


def test_implied_and_devig():
    assert implied(-110) == pytest.approx(110 / 210)
    assert implied(150) == pytest.approx(0.4)
    o = {"selections": [{"selection": "over", "books": [{"book": 0, "line": 1.5, "cost": -150}]},
                        {"selection": "under", "books": [{"book": 0, "line": 1.5, "cost": 120}]}]}
    line, p = ou_estimate(o)
    io, iu = 150 / 250, 100 / 220
    assert line == 1.5 and p == pytest.approx(io / (io + iu))


def test_poisson_mean_inverts():
    for line, lam in ((0.5, 0.7), (1.5, 1.8), (4.5, 5.2)):
        p = poisson.sf(int(line), lam)
        assert poisson_mean(line, p) == pytest.approx(lam, rel=1e-4)


def test_market_table_from_fixture(bp):
    mk = market_table(bp["bp_offers"])
    assert len(mk) > 200
    young = mk.loc[22900]                                   # Bryce Young: 247.5 yd, 1.5 TD (-154)
    assert 230 < young["pass_yds"] < 270
    assert 1.6 < young["pass_td"] < 2.2
    assert (mk["anytime_td"].dropna() > 0).all()


def test_apply_market_blends_only_covered_players(table, bp):
    cfg = load_priors()["market"]
    none, s0 = apply_market(table, None, cfg)
    assert not s0["used"] and (none["market_stats"] == 0).all()
    for c in CHANGED:
        assert np.allclose(none[c].fillna(0), table[c].fillna(0))
    out, s = apply_market(table, bp["bp_offers"], cfg)
    assert s["used"] and s["players_covered"] > 150
    cov = out["market_stats"] > 0
    for c in CHANGED:
        assert np.allclose(out.loc[~cov, c].fillna(0), table.loc[~cov, c].fillna(0))
    pri = load_priors()
    a = score_table(table, BR.scoring, pri)["dk_mean"]
    b = score_table(out, BR.scoring, pri)["dk_mean"]
    assert np.corrcoef(a[cov], b[cov])[0, 1] > 0.9          # the market moves players, it does not reshuffle
    assert (b[cov] != a[cov]).mean() > 0.9


def test_game_lines(bp):
    g = game_lines(bp["bp_offers"], bp["bp_events"])
    assert len(g) >= 10
    assert all(30 < x["total"] < 65 for x in g if "total" in x)
