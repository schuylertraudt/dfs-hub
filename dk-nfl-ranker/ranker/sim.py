"""Correlated weekly DK point simulation (Gaussian copula).

Per player:
  mean  m    = DK linear rescoring of the projected stat line (FantasyPros blended with
               betting-market props, see market.py; pre-bonus), blended toward the mean the
               player's ECR rank implies (projection.ecr_blend; ecr_blend_no_market without props)
  CV         = position prior x scale, scale = ecr_std / median ecr_std of the
               position's ECR-ranked players within +/-window ranks
               (denominator floored at std_floor, scale clamped). Imputed-rank
               players (no ECR spread) use scale 1.
  base X     = 0 with probability 1 - p_play, else Lognormal(mean m, sd m x CV)
  bonuses    = simulated yardage = projected yardage x X / m (comonotone with
               the player's own outcome), scored with the contest's 300/100/100
               bonuses. Total = X + bonus.
  m <= 0     -> always 0.

Copula: Z ~ N(0, C) with C the repaired prior matrix (built per game block),
U = Phi(Z); U < 1 - p_play -> did not play; otherwise the lognormal quantile of
(U - (1 - p)) / p. Low draws therefore map to "missed the game", which keeps
teammates' outcomes coherent (a QB scratch drags his receivers down).

    python -m ranker.sim <snapshot_dir> [--contest dk_battle_royale] [--slate main]
"""

from __future__ import annotations

import argparse
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .correlation import (assign_roles, block_components, build_matrix, calibrate_to_points,
                          nearest_correlation)
from .scoring import score_table, total_bonus

BONUS_YARDS = ("pass_yds", "rush_yds", "rec_yds")


@dataclass
class SimResult:
    players: pd.DataFrame            # slate pool, row order = sims columns
    points: np.ndarray               # (S, N) float32 DK points incl. bonuses
    base: np.ndarray                 # (S, N) float32 pre-bonus points
    z: np.ndarray                    # (S, N) float32 correlated standard normals
    corr_prior: np.ndarray           # raw prior matrix
    corr_used: np.ndarray            # copula matrix actually sampled (calibrated, repaired)
    pairs: pd.DataFrame
    seed: int
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# marginals
# --------------------------------------------------------------------------- #

def cv_scale(full: pd.DataFrame, priors: dict, scoring: dict | None = None) -> pd.Series:
    """Volatility multiplier on the position's prior CV. Computed on the full week table.

    RB/WR/TE: expert disagreement. raw = the player's ECR rank spread / the median spread of
    same-position players within +/-window ranks; scale = 1 + shrink x (raw - 1), clamped. Experts
    disagreeing about a player is weak evidence that his weekly outcome is more volatile, so the
    effect is shrunk and capped.
    QB (when scoring is given): rushing share of projected points, the source of a QB's extra
    upside. scale = 1 + qb_rush_slope x (share - median share of ECR-ranked QBs), clamped."""
    cfg = priors["cv_scale"]
    w, (lo, hi), floor = int(cfg["window"]), cfg["clamp"], float(cfg["std_floor"])
    shrink = float(cfg.get("shrink", 1.0))
    out = pd.Series(1.0, index=full.index)
    for pos, g in full.groupby("position"):
        ranked = g[~g["ecr_imputed"].astype(bool) & g["ecr_std"].notna()]
        rk, sd = ranked["ecr_rank"].to_numpy(), ranked["ecr_std"].to_numpy(float)
        for idx, r, s in zip(ranked.index, rk, sd):
            near = sd[np.abs(rk - r) <= w]
            denom = max(float(np.median(near)), floor)
            out[idx] = float(np.clip(1 + shrink * (s / denom - 1), lo, hi))
    slope = cfg.get("qb_rush_slope")
    if scoring is not None and slope is not None and "dk_mean" in full:
        lin = scoring.get("linear", {})
        qb = full["position"] == "QB"
        m = full["dk_mean"].where(full["dk_mean"] > 0)
        share = ((full["rush_yds"].fillna(0) * float(lin.get("rush_yds", 0))
                  + full["rush_td"].fillna(0) * float(lin.get("rush_td", 0))) / m).clip(0, 1)
        ref = qb & ~full["ecr_imputed"].astype(bool) & share.notna()
        if ref.any():
            center = float(share[ref].median())
            v = (1 + float(slope) * (share - center)).clip(lo, hi).fillna(1.0)
            out[qb] = v[qb]
    return out


def ecr_implied_mean(full: pd.DataFrame) -> pd.Series:
    """Projected mean the expert consensus implies: the position's k-th highest projection,
    for the player ECR ranks k-th. Computed per position over the ECR-ranked players of the
    whole week (ECR ranks span all games). NaN for imputed-rank players."""
    out = pd.Series(np.nan, index=full.index)
    for _, g in full.groupby("position"):
        ranked = g[~g["ecr_imputed"].astype(bool)]
        if ranked.empty:
            continue
        curve = np.sort(ranked["dk_mean"].to_numpy(float))[::-1]
        order = ranked["ecr_rank"].rank(method="first").to_numpy(int)   # 1..n within the position
        out[ranked.index] = curve[np.clip(order - 1, 0, len(curve) - 1)]
    return out


def blend_with_ecr(full: pd.DataFrame, weight) -> pd.DataFrame:
    """Pull each projection toward the mean its ECR rank implies. Points come from FP projections
    and the field drafts by ECR; where they disagree, the gap would otherwise read as pure
    leverage (the field ignoring a strong player) even though it is mostly the experts knowing
    something the projection doesn't. Scales the projected yardage by the same ratio so bonuses
    stay consistent."""
    full = full.copy()
    full["proj_mean"] = full["dk_mean"]
    implied = ecr_implied_mean(full)
    full["ecr_mean"] = implied
    w = np.broadcast_to(np.asarray(weight, float), (len(full),))
    if not (w > 0).any():
        return full
    m = full["dk_mean"].to_numpy(float)
    imp = implied.to_numpy(float)
    new = np.where(np.isfinite(imp) & (m > 0), (1 - w) * m + w * np.maximum(imp, 0.0), m)
    ratio = np.where(m > 0, new / np.where(m > 0, m, 1.0), 1.0)
    full["dk_mean"] = new
    for k in BONUS_YARDS:
        if k in full:
            full[k] = full[k].to_numpy(float) * ratio
    return full


def lognormal_params(mean: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s2 = np.log1p(cv ** 2)
    mu = np.log(np.where(mean > 0, mean, 1.0)) - s2 / 2
    return mu, np.sqrt(s2)


def marginal_quantile(u: np.ndarray, mean: np.ndarray, cv: np.ndarray, p_play: np.ndarray) -> np.ndarray:
    """Inverse CDF of the zero-inflated lognormal. u: (S, N) uniforms."""
    mu, sig = lognormal_params(mean, cv)
    q0 = 1.0 - p_play
    played = u >= q0
    u_cond = np.where(played, (u - q0) / np.where(p_play > 0, p_play, 1.0), 0.5)
    u_cond = np.clip(u_cond, 1e-12, 1 - 1e-12)
    x = np.exp(mu + sig * ndtri(u_cond))
    return np.where(played & (mean > 0), x, 0.0)


def prepare(full: pd.DataFrame, pool_index, scoring: dict, priors: dict) -> pd.DataFrame:
    """Score the week, compute CVs on the full table, return the pool rows."""
    full = score_table(full, scoring, priors)
    pj = priors.get("projection", {})
    w = float(pj.get("ecr_blend", 0.0))
    if "market_stats" in full:
        # players with betting-market lines lean less on ECR
        w = np.where(full["market_stats"].to_numpy() > 0, w, float(pj.get("ecr_blend_no_market", w)))
    full = blend_with_ecr(full, w)
    full["cv_scale"] = cv_scale(full, priors, scoring)
    full["cv"] = full["position"].map({k: float(v) for k, v in priors["cv"].items()}) * full["cv_scale"]
    pool = full.loc[pool_index].copy()
    pool["mean_base"] = pool["dk_mean"].clip(lower=0.0)
    pool["role"] = assign_roles(pool)
    return pool


# --------------------------------------------------------------------------- #
# simulation
# --------------------------------------------------------------------------- #

def slate_seed(base_seed: int, *keys) -> int:
    return (int(base_seed) + zlib.crc32("|".join(map(str, keys)).encode())) % (2 ** 32)


def correlated_normals(C: np.ndarray, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    n = len(C)
    Z = np.empty((n_sims, n))
    for comp in block_components(C):
        B = C[np.ix_(comp, comp)]
        if len(comp) == 1:
            Z[:, comp] = rng.standard_normal((n_sims, 1))
            continue
        w, V = np.linalg.eigh(B)
        L = V * np.sqrt(np.clip(w, 0, None))
        Z[:, comp] = rng.standard_normal((n_sims, len(comp))) @ L.T
    return Z


def simulate(pool: pd.DataFrame, scoring: dict, priors: dict, n_sims: int | None = None,
             seed: int | None = None, correlated: bool = True) -> SimResult:
    n_sims = int(n_sims or priors["sim"]["n_sims"])
    seed = int(priors["sim"]["seed"] if seed is None else seed)
    rng = np.random.default_rng(seed)
    C_raw, pairs = build_matrix(pool, priors, pool["role"])
    space = priors["correlation"].get("target_space", "copula")
    C_cop = (calibrate_to_points(C_raw, pairs, pool["cv"].to_numpy(float), pool["p_play"].to_numpy(float))
             if space == "points" and len(pairs) else C_raw)
    C = nearest_correlation(C_cop) if correlated else np.eye(len(pool))
    Z = correlated_normals(C, n_sims, rng)
    U = ndtr(Z)
    mean = pool["mean_base"].to_numpy(float)
    cv = pool["cv"].to_numpy(float)
    p = pool["p_play"].to_numpy(float)
    base = marginal_quantile(U, mean, cv, p)
    ratio = np.where(mean > 0, base / np.where(mean > 0, mean, 1.0), 0.0)
    yards = {k: ratio * pool[k].to_numpy(float)[None, :] for k in BONUS_YARDS if k in pool}
    pts = base + total_bonus(yards, scoring)
    return SimResult(pool, pts.astype(np.float32), base.astype(np.float32), Z.astype(np.float32),
                     C_raw, C, pairs, seed,
                     {"n_sims": n_sims, "n_players": len(pool), "psd_repair_frobenius": float(np.linalg.norm(C - C_cop)), "corr_target_space": space,
                      "n_corr_pairs": len(pairs)})


# --------------------------------------------------------------------------- #
# sanity report
# --------------------------------------------------------------------------- #

def sanity_report(res: SimResult) -> str:
    P, base, Z = res.points, res.base.astype(float), res.z.astype(float)
    df = res.players.copy()
    played = base > 0
    df["sim_mean"] = P.mean(0)
    df["sim_base_mean_cond"] = np.where(played.any(0), (base * played).sum(0) / np.maximum(played.sum(0), 1), 0)
    sd_cond = np.sqrt(np.maximum(((base ** 2) * played).sum(0) / np.maximum(played.sum(0), 1)
                                 - df["sim_base_mean_cond"].to_numpy() ** 2, 0))
    df["sim_cv_cond"] = np.where(df["sim_base_mean_cond"] > 0, sd_cond / df["sim_base_mean_cond"].where(lambda s: s > 0, 1), 0)
    df["sim_zero"] = (base == 0).mean(0)
    df["bonus_mean"] = P.mean(0) - base.mean(0)
    df["p90"] = np.percentile(P, 90, axis=0)
    live = df[(df["mean_base"] > 1) & (df["p_play"] > 0)]
    lines = [f"sims={P.shape[0]} players={P.shape[1]} corr pairs={res.meta['n_corr_pairs']} "
             f"PSD repair |C-C0|_F={res.meta['psd_repair_frobenius']:.4f} seed={res.seed} "
             f"target space={res.meta['corr_target_space']}", ""]
    lines.append("Marginals (players with mean > 1 and p_play > 0). Conditional on playing; targets from the lognormal fit.")
    lines.append(f"{'pos':4}{'n':>4}{'tgt mean':>10}{'sim mean':>10}{'err%':>7}{'tgt CV':>8}{'sim CV':>8}{'err%':>7}"
                 f"{'zero':>7}{'1-p':>7}{'bonus':>7}{'max|err| mean%/CV%':>21}")
    for pos, g in live.groupby("position"):
        em = (g["sim_base_mean_cond"] / g["mean_base"] - 1) * 100
        ec = (g["sim_cv_cond"] / g["cv"] - 1) * 100
        lines.append(f"{pos:4}{len(g):>4}{g['mean_base'].mean():>10.2f}{g['sim_base_mean_cond'].mean():>10.2f}"
                     f"{em.mean():>+7.2f}{g['cv'].mean():>8.3f}{g['sim_cv_cond'].mean():>8.3f}{ec.mean():>+7.2f}"
                     f"{g['sim_zero'].mean():>7.3f}{(1 - g['p_play']).mean():>7.3f}{g['bonus_mean'].mean():>7.2f}"
                     f"{em.abs().max():>12.2f}/{ec.abs().max():.2f}")
    lines.append("")
    lines.append("Correlations by pair type: prior | copula value used | recovered in copula space (Z) | recovered in DK points (Pearson)")
    if len(res.pairs):
        pr = res.pairs.copy()
        pr["used"] = res.corr_used[pr["i"], pr["j"]]
        zc = np.corrcoef(Z, rowvar=False)
        with np.errstate(invalid="ignore", divide="ignore"):
            pc = np.corrcoef(P.astype(float), rowvar=False)
        pr["z"] = zc[pr["i"], pr["j"]]
        pr["pts"] = pc[pr["i"], pr["j"]]
        for t, g in pr.groupby("type"):
            lines.append(f"  {t:14} n={len(g):3}  prior={g['prior'].mean():+.3f}  used={g['used'].mean():+.3f}  "
                         f"z={g['z'].mean():+.3f}  pts={g['pts'].mean():+.3f}")
        other = np.abs(zc[np.triu_indices_from(zc, 1)][res.corr_used[np.triu_indices_from(zc, 1)] == 0])
        lines.append(f"  uncorrelated pairs: n={len(other)} mean|z corr|={other.mean():.4f} (sampling noise ~ {1 / np.sqrt(P.shape[0]):.4f})")
    lines.append("")
    top = df.sort_values("sim_mean", ascending=False).head(12)
    lines.append("Top 12 by simulated mean:")
    lines.append(top[["name", "position", "team", "role", "mean_base", "cv", "p_play", "sim_mean", "bonus_mean", "p90"]]
                 .round(3).to_string())
    return "\n".join(lines)


def main(argv=None) -> int:
    import json
    from pathlib import Path

    from .config import load_priors
    from .contest import load_contest
    from .slate import build_slates, slate_players

    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--contest", default="dk_battle_royale")
    ap.add_argument("--slate", action="append")
    ap.add_argument("--sims", type=int)
    a = ap.parse_args(argv)
    priors = load_priors()
    contest = load_contest(a.contest)
    full = pd.read_csv(a.snapshot / "normalized_players.csv", index_col=0)
    meta = json.loads((a.snapshot / "normalized_meta.json").read_text())
    slates, warns = build_slates(meta["games"], a.slate or contest.slates)
    for w in warns:
        print("WARNING:", w)
    for sl in slates:
        pool_idx = slate_players(full[full["position"].isin(contest.positions)], sl).index
        pool = prepare(full, pool_idx, contest.scoring, priors)
        res = simulate(pool, contest.scoring, priors, a.sims,
                       slate_seed(priors["sim"]["seed"], meta["season"], meta["week"], contest.name, sl.id))
        print(f"\n===== {contest.name} / {sl.label} =====")
        print(sanity_report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
