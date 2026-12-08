"""ECR tiers. The API has no tier field, so tiers are derived from expert spread.

Within a position, walk players in ECR order. A player joins the current tier
while rank_ave - rank_ave(tier head) <= k * max(rank_std(tier head), std_floor);
otherwise he starts a new tier. Players with an imputed rank (no ECR) share one
tier after the last ranked tier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def tiers_for_position(avg: np.ndarray, std: np.ndarray, k: float, std_floor: float) -> np.ndarray:
    out = np.empty(len(avg), dtype=int)
    tier, head_avg, head_std = 0, None, None
    for i, (a, s) in enumerate(zip(avg, std)):
        s = std_floor if not np.isfinite(s) else max(s, std_floor)
        if head_avg is None or a - head_avg > k * head_std:
            tier += 1
            head_avg, head_std = a, s
        out[i] = tier
    return out


def assign_tiers(df: pd.DataFrame, cfg: dict) -> pd.Series:
    k, floor = float(cfg["k"]), float(cfg["std_floor"])
    tiers = pd.Series(0, index=df.index, dtype=int)
    for pos, grp in df.groupby("position"):
        ranked = grp[~grp["ecr_imputed"]].sort_values("ecr_rank")
        t = tiers_for_position(ranked["ecr_avg"].to_numpy(float), ranked["ecr_std"].to_numpy(float), k, floor)
        tiers[ranked.index] = t
        imputed = grp[grp["ecr_imputed"]].index
        tiers[imputed] = (t.max() if len(t) else 0) + 1
    return tiers
