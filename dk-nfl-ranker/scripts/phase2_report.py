"""Phase 2 sanity report: DK rescoring of a normalized snapshot vs FP's PPR points,
and the slot solver on each position's top players.
    python -m scripts.phase2_report <snapshot_dir> [contest]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.lineup import best_lineup
from ranker.scoring import score_table

snap = Path(sys.argv[1])
contest = load_contest(sys.argv[2] if len(sys.argv) > 2 else "nfl_snake_classic")
priors = load_priors()
df = pd.read_csv(snap / "normalized_players.csv", index_col=0)
df = score_table(df, contest.scoring, priors)
df["diff"] = df["dk_mean"] - df["fp_pts_ppr"]
pd.set_option("display.width", 160)
print(f"contest={contest.name} verified={contest.verified} laminar={contest.is_laminar()} "
      f"slots={[s.name for s in contest.slots]} bench={contest.bench}")
print("\nDK mean vs FP points_ppr by position (ECR top 24 / top 12 QB,TE,K,DST):")
for pos in ["QB", "RB", "WR", "TE", "K", "DST"]:
    g = df[df.position == pos].sort_values("ecr_rank").head(12 if pos in ("QB", "TE", "K", "DST") else 24)
    print(f"  {pos:3} n={len(g):2}  dk_mean avg={g.dk_mean.mean():6.2f}  fp_ppr avg={g.fp_pts_ppr.mean():6.2f}  "
          f"diff mean={g['diff'].mean():+.2f} min={g['diff'].min():+.2f} max={g['diff'].max():+.2f}")
cols = ["name", "team", "opp", "ecr_rank", "fp_pts_ppr", "dk_linear", "dk_pa_exp", "dk_mean", "diff"]
print("\nQB top 5:\n", df[df.position == "QB"].sort_values("ecr_rank").head(5)[cols].round(2).to_string())
print("\nDST top 5:\n", df[df.position == "DST"].sort_values("ecr_rank").head(5)[cols + ["dst_pa"]].round(2).to_string())
inc = df[df.position.isin(contest.positions)]
top = pd.concat([inc[inc.position == p].nlargest(n, "dk_mean") for p, n in
                 {"QB": 1, "RB": 3, "WR": 4, "TE": 1, "K": 1, "DST": 1}.items() if p in contest.positions])
total, a = best_lineup(top["dk_mean"].to_numpy()[None, :], top["position"].tolist(), contest, return_assignment=True)
print(f"\nSolver on top-by-mean players ({len(top)}): total={total[0]:.2f}")
for j, s in enumerate(contest.slots):
    i = a[0][j]
    print(f"  {s.name:4} x{s.multiplier:g}  " + (f"{top.iloc[i]['name']} ({top.iloc[i]['position']}) {top.iloc[i]['dk_mean']:.2f}" if i >= 0 else "-"))
