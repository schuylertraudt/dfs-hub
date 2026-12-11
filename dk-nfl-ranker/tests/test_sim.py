import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.correlation import (assign_roles, build_matrix, copula_rho, is_psd, nearest_correlation, pair_type,
                                points_corr)
from ranker.normalize import STAT_COLUMNS, build_player_table
from ranker.sim import cv_scale, marginal_quantile, prepare, simulate, slate_seed
from ranker.slate import build_slates, slate_players

PRIORS = load_priors()
BR = load_contest("dk_battle_royale")
FIX = Path(__file__).parent / "fixtures" / "fp_2026_w14.json.gz"


@pytest.fixture(scope="module")
def week():
    fx = json.loads(gzip.decompress(FIX.read_bytes()))
    return build_player_table(fx["bodies"], 2026, 14, PRIORS)


def pool_for(week, slate_id):
    df, meta = week
    sl = {s.id: s for s in build_slates(meta["games"], [slate_id])[0]}[slate_id]
    idx = slate_players(df[df["position"].isin(BR.positions)], sl).index
    return prepare(df, idx, BR.scoring, PRIORS)


# ---- PSD repair --------------------------------------------------------------

def test_psd_repair_fixes_invalid_matrix():
    A = np.array([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1.0]])
    assert not is_psd(A)
    X = nearest_correlation(A)
    assert is_psd(X) and np.allclose(np.diag(X), 1) and np.allclose(X, X.T)
    # nearer than naive eigenvalue clipping + rescaling
    w, V = np.linalg.eigh(A)
    N = (V * np.clip(w, 1e-8, None)) @ V.T
    d = np.sqrt(np.diag(N))
    N = N / np.outer(d, d)
    assert np.linalg.norm(X - A) <= np.linalg.norm(N - A) + 1e-6


def test_psd_repair_known_answer():
    # Higham (2002) example: nearest correlation matrix to this 4x4
    A = np.array([[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2.0]])
    X = nearest_correlation(A, tol=1e-12, max_iter=5000)
    ref = np.array([[1.0000, -0.8084, 0.1916, 0.1068], [-0.8084, 1.0000, -0.6562, 0.1916],
                    [0.1916, -0.6562, 1.0000, -0.8084], [0.1068, 0.1916, -0.8084, 1.0000]])
    assert np.allclose(X, ref, atol=2e-4)


def test_valid_matrix_unchanged():
    A = np.array([[1, 0.3], [0.3, 1.0]])
    assert np.array_equal(nearest_correlation(A), A)


# ---- roles and priors --------------------------------------------------------

def test_roles_by_within_team_ecr(week):
    pool = pool_for(week, "main")
    det = pool[pool["team"] == "DET"].sort_values("ecr_rank")
    roles = det.set_index("name")["role"]
    assert roles["Jared Goff"] == "QB1" and roles["Amon-Ra St. Brown"] == "WR1" and roles["Jahmyr Gibbs"] == "RB1"
    for pos, depth in {"QB": 1, "RB": 2, "WR": 3, "TE": 1}.items():
        assert (pool.groupby("team")["role"].apply(lambda s: s.str.startswith(pos).sum()) <= depth).all()


def test_out_players_take_no_role():
    df = pd.DataFrame({"team": ["A", "A"], "position": ["WR", "WR"], "ecr_rank": [1, 2], "p_play": [0.0, 0.98]})
    assert assign_roles(df).tolist() == [None, "WR1"]


def test_pair_types():
    assert pair_type("WR1", "QB1", True) == "QB-WR1"
    assert pair_type("WR2", "WR3", True) == "WR-WR"
    assert pair_type("RB2", "RB1", True) == "RB1-RB2"
    assert pair_type("TE1", "RB1", True) is None
    assert pair_type("QB1", "QB1", False) == "QB-QB"
    assert pair_type("WR1", "QB1", False) == "QB-WR1"
    assert pair_type("WR2", "QB1", False) is None


def test_matrix_values_from_priors(week):
    pool = pool_for(week, "primetime")
    C, pairs = build_matrix(pool, PRIORS, pool["role"])
    same = PRIORS["correlation"]["same_team"]
    for _, r in pairs.iterrows():
        key = r["type"].removeprefix("opp:")
        src = PRIORS["correlation"]["opponent"] if r["type"].startswith("opp:") else same
        assert C[r["i"], r["j"]] == src[key]
    # players from different games are uncorrelated
    t = pool["team"].to_numpy()
    o = pool["opp"].to_numpy()
    i, j = np.nonzero(C - np.eye(len(C)))
    assert all(t[a] == t[b] or o[a] == t[b] for a, b in zip(i, j))


# ---- marginals -----------------------------------------------------------------

def test_cv_scale_clamped(week):
    df, _ = week
    s = cv_scale(df, PRIORS)
    lo, hi = PRIORS["cv_scale"]["clamp"]
    assert s.between(lo, hi).all()
    assert (s[df["ecr_imputed"]] == 1.0).all()
    by = dict(zip(df["name"], s))
    assert by["Bryce Young"] == hi          # rank_std 1.71, well above QB neighbours
    assert by["Brock Purdy"] == lo          # rank_std 0.47
    assert by["Joe Burrow"] == pytest.approx(1 + PRIORS["cv_scale"]["shrink"] * (1.15 / 0.94 - 1))


def test_qb_cv_follows_rushing(week):
    """QB volatility comes from rushing share, not expert disagreement: a pocket passer with a
    wide ECR spread (Young) is no longer the most volatile QB."""
    from ranker.contest import load_contest
    from ranker.scoring import score_table
    sc = load_contest("dk_battle_royale").scoring
    df, _ = week
    df = score_table(df, sc, PRIORS)
    s = cv_scale(df, PRIORS, sc)
    by = dict(zip(df["name"], s))
    lo, hi = PRIORS["cv_scale"]["clamp"]
    assert s.between(lo, hi).all()
    assert by["Bryce Young"] < 1.0 < by["Jayden Daniels"]
    assert by["Josh Allen"] > by["Jared Goff"]


@pytest.mark.parametrize("mean,cv", [(20.0, 0.40), (12.0, 0.55), (9.0, 0.65), (6.0, 0.75), (8.0, 1.1)])
def test_copula_marginals_within_3pct(mean, cv):
    # Correlated block (QB + 3 WR + TE) so the copula path is exercised, not just iid draws.
    pool = pd.DataFrame({"team": ["A"] * 5, "opp": ["B"] * 5, "position": ["QB", "WR", "WR", "WR", "TE"],
                         "ecr_rank": [1, 1, 2, 3, 1], "p_play": [1.0] * 5, "mean_base": [mean] * 5, "cv": [cv] * 5})
    for c in STAT_COLUMNS:
        pool[c] = 0.0
    pool["role"] = assign_roles(pool)
    res = simulate(pool, BR.scoring, PRIORS, n_sims=20000, seed=7)
    x = res.base.astype(float)
    assert np.allclose(x.mean(0) / mean, 1, atol=0.03)
    assert np.allclose(x.std(0) / x.mean(0) / cv, 1, atol=0.03)
    # priors are DK-points correlations (target_space: points)
    pc = np.corrcoef(x, rowvar=False)
    assert pc[0, 1] == pytest.approx(0.45, abs=0.02) and pc[0, 4] == pytest.approx(0.35, abs=0.02)
    assert pc[1, 2] == pytest.approx(-0.05, abs=0.02)


def test_zero_mass_equals_miss_probability():
    u = np.random.default_rng(0).random((200_000, 3))
    x = marginal_quantile(u, np.array([10.0, 10.0, 0.0]), np.array([0.5, 0.5, 0.5]), np.array([0.75, 0.0, 1.0]))
    assert (x[:, 0] == 0).mean() == pytest.approx(0.25, abs=0.005)
    assert (x[:, 1] == 0).all()          # p_play 0
    assert (x[:, 2] == 0).all()          # mean 0
    played = x[:, 0][x[:, 0] > 0]
    assert played.mean() == pytest.approx(10.0, rel=0.01)


def test_bonus_from_simulated_yardage():
    # QB projecting exactly 300 pass yds: bonus fires when his outcome >= his mean,
    # i.e. P(lognormal >= mean) = 1 - Phi(sigma/2).
    from scipy.stats import norm
    pool = pd.DataFrame({"team": ["A"], "opp": ["B"], "position": ["QB"], "ecr_rank": [1], "p_play": [1.0],
                         "mean_base": [20.0], "cv": [0.4]})
    for c in STAT_COLUMNS:
        pool[c] = 0.0
    pool["pass_yds"] = 300.0
    pool["role"] = assign_roles(pool)
    res = simulate(pool, BR.scoring, PRIORS, n_sims=50000, seed=3)
    bonus = (res.points - res.base).astype(float)[:, 0]
    sig = np.sqrt(np.log1p(0.4 ** 2))
    assert set(np.unique(bonus.round(4))) <= {0.0, 3.0}
    assert (bonus > 0).mean() == pytest.approx(1 - norm.cdf(sig / 2), abs=0.01)
    assert np.all((bonus > 0) == (res.base[:, 0] >= 20.0 - 1e-4))


# ---- whole slate ---------------------------------------------------------------

def test_slate_simulation_deterministic_and_sane(week):
    pool = pool_for(week, "primetime")
    a = simulate(pool, BR.scoring, PRIORS, n_sims=2000, seed=11)
    b = simulate(pool, BR.scoring, PRIORS, n_sims=2000, seed=11)
    c = simulate(pool, BR.scoring, PRIORS, n_sims=2000, seed=12)
    assert np.array_equal(a.points, b.points) and not np.array_equal(a.points, c.points)
    assert a.points.shape == (2000, len(pool)) and a.points.dtype == np.float32
    assert np.isfinite(a.points).all() and (a.points >= 0).all()
    out = pool["p_play"].to_numpy() == 0
    assert (a.points[:, out] == 0).all()
    assert slate_seed(1, 2026, 14, "x", "main") != slate_seed(1, 2026, 14, "x", "primetime")


@pytest.mark.parametrize("target,cv1,p1,cv2,p2", [(0.45, 0.4, 0.98, 0.65, 0.98), (-0.2, 0.55, 0.98, 0.8, 0.75),
                                                  (0.35, 0.3, 1.0, 1.1, 0.98)])
def test_points_space_calibration(target, cv1, p1, cv2, p2):
    rho = copula_rho(target, cv1, p1, cv2, p2)
    assert abs(rho) > abs(target)                       # skew + zero mass attenuate, so copula rho is larger
    assert points_corr(rho, cv1, p1, cv2, p2) == pytest.approx(target, abs=2e-3)
    # Monte Carlo check of the quadrature
    rng = np.random.default_rng(5)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 400_000)
    from scipy.special import ndtr
    a = marginal_quantile(ndtr(z[:, :1]), np.array([1.0]), np.array([cv1]), np.array([p1]))[:, 0]
    b = marginal_quantile(ndtr(z[:, 1:]), np.array([1.0]), np.array([cv2]), np.array([p2]))[:, 0]
    assert np.corrcoef(a, b)[0, 1] == pytest.approx(target, abs=0.01)


def test_no_correlation_for_certain_scratch():
    assert copula_rho(0.45, 0.4, 0.0, 0.6, 0.98) == 0.0


def test_uncorrelated_sims_keep_marginals(week):
    """The pre-rank's sims switch correlation off; each player's own distribution is unchanged."""
    from ranker.contest import load_contest
    from ranker.sim import prepare, simulate
    from ranker.slate import build_slates, slate_players
    br = load_contest("dk_battle_royale")
    df, meta = week
    sl = build_slates(meta["games"], ["primetime"])[0][0]
    pool = prepare(df, slate_players(df[df["position"].isin(br.positions)], sl).index, br.scoring, PRIORS)
    a = simulate(pool, br.scoring, PRIORS, n_sims=4000, seed=1).points
    b = simulate(pool, br.scoring, PRIORS, n_sims=4000, seed=1, correlated=False).points
    qb = int(np.argmax((pool["position"] == "QB").to_numpy() * pool["mean_base"].to_numpy()))
    mates = np.nonzero(((pool["team"] == pool["team"].iloc[qb]) & (pool["position"] == "WR")).to_numpy())[0]
    wr = mates[np.argmax(pool["mean_base"].to_numpy()[mates])]
    assert np.corrcoef(a[:, qb], a[:, wr])[0, 1] > 0.25
    assert abs(np.corrcoef(b[:, qb], b[:, wr])[0, 1]) < 0.06
    live = pool["mean_base"].to_numpy() > 3
    assert np.allclose(a.mean(0)[live], b.mean(0)[live], rtol=0.06)
