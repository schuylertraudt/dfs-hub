import numpy as np
import pandas as pd
import pytest

from ranker.config import load_priors
from ranker.contest import load_scoring
from ranker.normalize import STAT_COLUMNS
from ranker.scoring import (bonus_points, expected_pa_points, linear_points, pa_points, score_table,
                            total_bonus)

PRIORS = load_priors()
SC = load_scoring("dk_nfl")


def row(position="WR", **stats):
    r = {c: 0.0 for c in STAT_COLUMNS}
    r.update(stats)
    r["position"] = position
    return pd.DataFrame([r])


def test_dk_offense_linear():
    df = row("QB", pass_yds=250, pass_td=2, pass_int=1, rush_yds=30, rush_td=1, fumbles=1, two_pt=1)
    # 10 + 8 - 1 + 3 + 6 - 0.5 (fumble lost = 0.5 x fumbles) + 2
    assert linear_points(df, SC, PRIORS).iat[0] == pytest.approx(27.5)


def test_dk_ppr_receiver():
    df = row("WR", rec=6, rec_yds=80, rec_td=1, ret_td=0.1)
    assert linear_points(df, SC, PRIORS).iat[0] == pytest.approx(6 + 8 + 6 + 0.6)


def test_fumble_lost_rate_from_priors():
    pri = {**PRIORS, "stats": {"fumble_lost_rate": 1.0}}
    assert linear_points(row(fumbles=2), SC, pri).iat[0] == pytest.approx(-2)


def test_kicker_and_dst_linear():
    assert linear_points(row("K", fg=2, xp=3), SC, PRIORS).iat[0] == pytest.approx(2 * 3.5 + 3)
    dst = row("DST", dst_sack=3, dst_int=1, dst_fr=1, dst_td=0.5, dst_safety=0.1, dst_ff=5, dst_yds_allowed=300)
    # forced fumbles and yards allowed are not DK-scored
    assert linear_points(dst, SC, PRIORS).iat[0] == pytest.approx(3 + 2 + 2 + 3 + 0.2)


def test_unknown_stat_in_scoring_raises():
    bad = {**SC, "linear": {**SC["linear"], "nonexistent": 1}}
    with pytest.raises(KeyError):
        linear_points(row(), bad, PRIORS)


# ---- yardage bonuses -------------------------------------------------------

def test_bonus_thresholds_inclusive():
    y = np.array([0, 99.9, 100, 150, 299.99, 300, 450])
    assert bonus_points(y, 100, 3).tolist() == [0, 0, 3, 3, 3, 3, 3]
    assert bonus_points(y, 300, 3).tolist() == [0, 0, 0, 0, 0, 3, 3]


def test_total_bonus_combines_stats():
    yd = {"pass_yds": np.array([310, 200]), "rush_yds": np.array([105, 99]), "rec_yds": np.array([0, 100])}
    assert total_bonus(yd, SC).tolist() == [6, 3]


def test_bonus_not_applied_to_mean():
    # a 320-yd projected passer gets no bonus in the linear mean
    assert linear_points(row("QB", pass_yds=320), SC, PRIORS).iat[0] == pytest.approx(12.8)


# ---- DST points allowed ----------------------------------------------------

def test_pa_brackets():
    pa = np.array([0, 0.4, 1, 6, 7, 13, 14, 20, 21, 27, 28, 34, 35, 60, -3])
    assert pa_points(pa, SC).tolist() == [10, 10, 7, 7, 4, 4, 1, 1, 0, 0, -1, -1, -4, -4, 10]


def test_expected_pa_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for mu in (10.0, 20.0, 27.0):
        mc = pa_points(rng.normal(mu, 9.5, 400_000), SC).mean()
        assert expected_pa_points(np.array([mu]), 9.5, SC)[0] == pytest.approx(mc, abs=0.02)


def test_score_table_only_dst_gets_pa():
    df = pd.concat([row("WR", rec=5), row("DST", dst_pa=17)], ignore_index=True)
    out = score_table(df, SC, PRIORS)
    assert out["dk_pa_exp"].iat[0] == 0
    assert out["dk_pa_exp"].iat[1] != 0
    assert np.allclose(out["dk_mean"], out["dk_linear"] + out["dk_pa_exp"])
