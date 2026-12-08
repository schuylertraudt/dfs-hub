"""Correlation priors -> player correlation matrix.

Depth roles come from within-team ECR order (positional rank): QB1, RB1-2,
WR1-3, TE1. Players with p_play == 0 get no role (they score 0 regardless), so
the next man up takes it. Pairs and values come from priors.yaml:

  same team : QB-WR1, QB-WR2, QB-WR3, QB-TE1, QB-RB1 (QB = QB1),
              WR-WR (every pair of a team's ranked WRs), RB1-RB2
  opponents : QB-QB (QB1 vs QB1), QB-WR1 (each QB1 with the other team's WR1)

The assembled matrix need not be positive semidefinite; nearest_correlation()
repairs it (Higham 2002, alternating projections with Dykstra's correction).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLE_DEPTH = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}


def assign_roles(df: pd.DataFrame) -> pd.Series:
    roles = pd.Series([None] * len(df), index=df.index, dtype=object)
    live = df[df["p_play"] > 0]
    for (team, pos), g in live.groupby(["team", "position"]):
        depth = ROLE_DEPTH.get(pos, 0)
        for k, idx in enumerate(g.sort_values("ecr_rank").index[:depth], start=1):
            roles[idx] = f"{pos}{k}"
    return roles


def pair_type(ra, rb, same_team: bool) -> str | None:
    """Prior key for a pair of roles, or None if uncorrelated."""
    if not isinstance(ra, str) or not isinstance(rb, str):
        return None
    a, b = sorted([ra, rb])  # QB1 < RB1 < TE1 < WR1 lexicographically
    if same_team:
        if a == "QB1" and b in ("WR1", "WR2", "WR3", "TE1", "RB1"):
            return f"QB-{b}"
        if a.startswith("WR") and b.startswith("WR"):
            return "WR-WR"
        if {a, b} == {"RB1", "RB2"}:
            return "RB1-RB2"
        return None
    if a == "QB1" and b == "QB1":
        return "QB-QB"
    if a == "QB1" and b == "WR1":
        return "QB-WR1"
    return None


def build_matrix(df: pd.DataFrame, priors: dict, roles: pd.Series | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """Returns (raw correlation matrix in df order, pair table with types)."""
    roles = assign_roles(df) if roles is None else roles
    same = priors["correlation"]["same_team"]
    opp = priors["correlation"].get("opponent", {})
    n = len(df)
    C = np.eye(n)
    teams = df["team"].to_numpy()
    opps = df["opp"].to_numpy()
    r = [x if isinstance(x, str) else None for x in roles.reindex(df.index)]
    rows = []
    for i in range(n):
        if r[i] is None:
            continue
        for j in range(i + 1, n):
            if r[j] is None:
                continue
            if teams[i] == teams[j]:
                t = pair_type(r[i], r[j], True)
                v = same.get(t) if t else None
            elif opps[i] == teams[j]:
                t = pair_type(r[i], r[j], False)
                v = opp.get(t) if t else None
                t = f"opp:{t}" if t else None
            else:
                continue
            if v is not None:
                C[i, j] = C[j, i] = float(v)
                rows.append((i, j, t, float(v)))
    pairs = pd.DataFrame(rows, columns=["i", "j", "type", "prior"])
    return C, pairs


# --------------------------------------------------------------------------- #
# PSD repair
# --------------------------------------------------------------------------- #

def is_psd(A: np.ndarray, tol: float = 1e-10) -> bool:
    return bool(np.linalg.eigvalsh((A + A.T) / 2).min() >= -tol)


def _proj_psd(A: np.ndarray, eps: float) -> np.ndarray:
    w, V = np.linalg.eigh((A + A.T) / 2)
    return (V * np.maximum(w, eps)) @ V.T


def nearest_correlation(A: np.ndarray, eps: float = 1e-8, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Nearest correlation matrix (unit diagonal, PSD) in Frobenius norm."""
    A = (np.asarray(A, float) + np.asarray(A, float).T) / 2
    if is_psd(A, 0) and np.allclose(np.diag(A), 1):
        return A.copy()
    Y = A.copy()
    dS = np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        X = _proj_psd(R, eps)
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        if np.linalg.norm(Y_new - Y, "fro") / max(np.linalg.norm(Y, "fro"), 1) < tol:
            Y = Y_new
            break
        Y = Y_new
    # final cleanup: guarantee PSD with unit diagonal
    X = _proj_psd(Y, eps)
    d = np.sqrt(np.diag(X))
    return X / np.outer(d, d)


def block_components(C: np.ndarray) -> list[np.ndarray]:
    """Index groups connected by nonzero off-diagonal entries (games)."""
    n = len(C)
    seen = np.zeros(n, bool)
    adj = (np.abs(C) > 0) & ~np.eye(n, dtype=bool)
    comps = []
    for s in range(n):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for m in np.nonzero(adj[k] & ~seen)[0]:
                seen[m] = True
                stack.append(m)
        comps.append(np.array(sorted(comp)))
    return comps
