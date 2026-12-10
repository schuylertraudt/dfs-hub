"""Rank stability: rebuild one slate from a saved snapshot with several seeds and
report how much pre_rank moves on identical data. Seed-to-seed movement is pure
model noise (simulation, field drafts, swap bases, my simulated drafts).

    python -m scripts.stability data/raw/2026-w14/<snapshot> --slate primetime --seeds 3

Reports, over the top-N players by average pre_rank:
  spearman  rank correlation between each pair of seeds (1.0 = identical order)
  moves     median and max |pre_rank difference| per player across seeds
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ranker.build import build_slate
from ranker.config import load_priors
from ranker.contest import load_contest
from ranker.ingest import ingest
from ranker.slate import build_slates


def ranks_by_seed(snapshot: Path, slate_id: str, seeds, contest_name="dk_battle_royale", priors=None):
    priors = priors or load_priors()
    contest = load_contest(contest_name)
    full, meta, _ = ingest(None, None, snapshot, priors)
    sl = [s for s in build_slates(meta["games"], [slate_id])[0]][0]
    out, secs = {}, []
    for seed in seeds:
        t0 = time.time()
        players, *_ = build_slate(full, meta, contest, sl, priors, seed)
        secs.append(time.time() - t0)
        out[seed] = players[["name", "position", "pre_rank", "mean", "p90"]]
    return out, secs


def stability(ranks: dict, top_n: int = 40) -> dict:
    seeds = list(ranks)
    m = np.vstack([ranks[s]["pre_rank"].sort_index().to_numpy() for s in seeds])   # (K, N) by player id
    avg = m.mean(0)
    top = np.argsort(avg)[:top_n]
    rho = [spearmanr(m[a, top], m[b, top])[0] for a, b in itertools.combinations(range(len(seeds)), 2)]
    moves = m[:, top].max(0) - m[:, top].min(0)
    return {"spearman_min": float(min(rho)), "spearman_mean": float(np.mean(rho)),
            "move_median": float(np.median(moves)), "move_max": int(moves.max()),
            "worst": [(ranks[seeds[0]].sort_index()["name"].iloc[i], m[:, i].tolist())
                      for i in top[np.argsort(-moves)][:5]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--slate", default="primetime")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    ranks, secs = ranks_by_seed(a.snapshot, a.slate, range(101, 101 + a.seeds))
    s = stability(ranks, a.top)
    print(f"{a.slate}: build {np.mean(secs):.1f} s/seed; top {a.top}: spearman min {s['spearman_min']:.3f} "
          f"mean {s['spearman_mean']:.3f}; rank moves median {s['move_median']:.0f} max {s['move_max']}")
    for name, r in s["worst"]:
        print(f"   {name:24} {r}")


if __name__ == "__main__":
    main()
