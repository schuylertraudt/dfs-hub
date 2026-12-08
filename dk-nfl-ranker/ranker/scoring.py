"""Contest scoring.

The mean is the linear rescoring of FP's projected stat line. Yardage bonuses
and DST points-allowed brackets are nonlinear, so they are applied to simulated
yardage / points allowed (Phase 3), never to the projected mean. The DST
points-allowed term has an expected value here because DST has no other way to
get one; it uses Normal(def_pa, sd) clipped at 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

DERIVED = {"fumbles_lost"}


def add_derived(df: pd.DataFrame, priors: dict) -> pd.DataFrame:
    out = df.copy()
    out["fumbles_lost"] = out["fumbles"] * float(priors["stats"]["fumble_lost_rate"])
    return out


def linear_points(df: pd.DataFrame, scoring: dict, priors: dict) -> pd.Series:
    d = add_derived(df, priors)
    missing = [k for k in scoring["linear"] if k not in d.columns]
    if missing:
        raise KeyError(f"scoring references stats not in table: {missing}")
    w = pd.Series(scoring["linear"], dtype=float)
    return d[w.index].fillna(0.0).mul(w, axis=1).sum(axis=1)


# ---- yardage bonuses -------------------------------------------------------

def bonus_points(yards: np.ndarray, threshold: float, points: float) -> np.ndarray:
    return np.where(np.asarray(yards) >= threshold, float(points), 0.0)


def total_bonus(yardage: dict[str, np.ndarray], scoring: dict) -> np.ndarray:
    """yardage: {stat: array} of simulated yardage (same shape). Missing stats score 0."""
    out = None
    for b in scoring.get("bonuses", []):
        y = yardage.get(b["stat"])
        if y is None:
            continue
        v = bonus_points(y, b["threshold"], b["points"])
        out = v if out is None else out + v
    if out is None:
        shape = next(iter(yardage.values())).shape if yardage else ()
        out = np.zeros(shape)
    return out


# ---- DST points allowed ------------------------------------------------------

def _brackets(scoring: dict) -> tuple[np.ndarray, np.ndarray]:
    br = scoring["dst_points_allowed"]
    return np.array([b["max"] for b in br], float), np.array([b["points"] for b in br], float)


def pa_points(points_allowed: np.ndarray, scoring: dict) -> np.ndarray:
    """Bracket score for (simulated) points allowed; rounded to whole points, floored at 0."""
    ub, pts = _brackets(scoring)
    pa = np.clip(np.rint(np.asarray(points_allowed, float)), 0, None)
    idx = np.minimum(np.searchsorted(ub, pa, side="left"), len(pts) - 1)
    return pts[idx]


def expected_pa_points(mean_pa: np.ndarray, sd: float, scoring: dict) -> np.ndarray:
    ub, pts = _brackets(scoring)
    mean_pa = np.atleast_1d(np.asarray(mean_pa, float))
    # P(round(max(PA,0)) <= ub_k) = Phi((ub_k + 0.5 - mu)/sd)
    cdf = norm.cdf((ub[None, :] + 0.5 - mean_pa[:, None]) / sd)
    cdf[:, -1] = 1.0
    probs = np.diff(np.concatenate([np.zeros((len(mean_pa), 1)), cdf], axis=1), axis=1)
    return probs @ pts


# ---- table -------------------------------------------------------------------

def score_table(df: pd.DataFrame, scoring: dict, priors: dict) -> pd.DataFrame:
    """Adds dk_linear, dk_pa_exp and dk_mean (pre-bonus) columns."""
    out = df.copy()
    out["dk_linear"] = linear_points(df, scoring, priors)
    out["dk_pa_exp"] = 0.0
    dst = out["position"] == "DST"
    if dst.any() and "dst_points_allowed" in scoring:
        out.loc[dst, "dk_pa_exp"] = expected_pa_points(out.loc[dst, "dst_pa"].to_numpy(),
                                                       float(priors["dst"]["points_allowed_sd"]), scoring)
    out["dk_mean"] = out["dk_linear"] + out["dk_pa_exp"]
    return out
