"""End-to-end build: ingest -> per slate: simulate, field model, threshold,
ranks -> publish to out/.

    python -m ranker.build                              # live: resolve week, fetch, build all slates
    python -m ranker.build --from-snapshot DIR          # rebuild from saved raw data
    python -m ranker.build --contest dk_battle_royale --slate main --out out

A slate whose first game has kicked off is not rebuilt (its last good build
stays published) unless --allow-locked. On API failure nothing is rebuilt and
every published slate of the week gets a freshness warning.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_priors
from .contest import contest_warnings, load_contest
from .export import mark_stale, publish_slate, slate_dir_name, update_index
from .field import ADP_METHOD, field_adp, leaderboard_threshold, simulate_pods
from .fp_client import FPError
from .ingest import ingest
from .normalize import IngestError
from .rank import draft_order, pre_rank
from .sim import prepare, simulate, slate_seed
from .slate import build_slates, slate_players

PLAYER_FIELDS = ["name", "short_name", "team", "opp", "home", "kickoff_ts", "position", "role",
                 "injury_status", "injury_type", "practice", "p_play", "mean", "p50", "p90", "p99",
                 "ecr_rank", "ecr_tier", "field_adp", "value_rank", "pre_rank", "gain", "leverage",
                 "ceiling_rank", "my_share", "my_median_pick", "field_drafted", "ecr_imputed", "cv"]


def build_slate(full: pd.DataFrame, norm_meta: dict, contest, slate, priors: dict, seed: int) -> tuple:
    t0 = time.time()
    pool_idx = slate_players(full[full["position"].isin(contest.positions)], slate).index
    pool = prepare(full, pool_idx, contest.scoring, priors)
    res = simulate(pool, contest.scoring, priors, seed=seed)
    P = res.points
    rng = np.random.default_rng(seed + 1)
    fm, rk = priors["field_model"], priors["rank"]
    from . import rank as _rank
    _rank.HIT_SOFTNESS = float(priors["rank"].get("hit_softness", 0.0))
    noise = float(priors["field"]["adp_noise_sd"])
    slope = float(priors["field"].get("adp_noise_slope", 0.0))
    adp = field_adp(pool, P.mean(0), contest)
    field = simulate_pods(pool, adp, contest, int(fm["n_pods"]), noise, rng, noise_slope=slope)
    pos = pool["position"].to_numpy()
    T, field_scores = leaderboard_threshold(P, field, pos, contest)
    T_fixed = float(np.quantile(field_scores, 1.0 - contest.target_percentile))
    val = pre_rank(pool, P, T, adp, field, contest, int(rk["n_base"]), float(rk["leverage_weight"]), rng,
                   T_fixed=T_fixed, ownership_weight=float(rk.get("ownership_weight", 1.0)))
    gmax = float(np.abs(val["gain"]).max()) or 1.0
    order = draft_order(pool, val["rank_score"].to_numpy(), adp, field, contest, int(rk["my_drafts_per_slot"]),
                        noise, float(rk["min_share"]), rng, points=P, T=T, gain_scale=gmax,
                        ceiling=np.percentile(P, 90, axis=0), share_full=float(rk.get("share_full", 0.25)),
                        value_se=val["rank_score_se"].to_numpy(), noise_slope=slope)

    df = pool.copy()
    df["mean"] = P.mean(0)
    for q in (50, 90, 99):
        df[f"p{q}"] = np.percentile(P, q, axis=0)
    df["field_adp"] = adp
    df["field_drafted"] = (field.pick_no > 0).mean(0).round(4)   # share of simulated pods that draft him
    df["kickoff_ts"] = df["kickoff_ts"].astype("Int64")
    df = df.join(val[["gain", "leverage", "ceiling_rank", "value_rank"]]).join(
        order[["pre_rank", "my_share", "my_median_pick"]])
    df = df.sort_values("pre_rank")
    cols = list(df.index)
    pts = P[:, [pool.index.get_loc(i) for i in cols]]
    players = df[[c for c in PLAYER_FIELDS if c in df.columns]]

    warnings = list(norm_meta.get("warnings", [])) + contest_warnings(contest)
    if field.short_rosters:
        warnings.append(f"field model: {field.short_rosters} picks could not be filled legally (thin pool)")
    meta = {
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "build_seconds": round(time.time() - t0, 1),
        "season": norm_meta["season"], "week": norm_meta["week"],
        "contest": {"name": contest.name, "label": contest.label, "verified": contest.verified,
                    "pod_size": contest.pod_size, "rounds": contest.rounds,
                    "slots": [{"name": s.name, "eligible": sorted(s.eligible), "multiplier": s.multiplier}
                              for s in contest.slots],
                    "bench": contest.bench, "lineup_mode": contest.lineup_mode, "min_teams": contest.min_teams,
                    "positions": list(contest.positions), "field_size": contest.field_size,
                    "target_percentile": contest.target_percentile, "scoring": contest.scoring},
        "slate": {"id": slate.id, "label": slate.label, "teams": sorted(slate.teams),
                  "lock_ts": slate.lock_ts, "last_kickoff_ts": slate.last_kickoff_ts},
        "adp_method": ADP_METHOD,
        "field_model": {"adp_noise_sd": noise, "adp_noise_slope": slope, "n_pods": int(fm["n_pods"]),
                        "rosters_scored": int(field_scores.shape[1])},
        "threshold": {"mean": float(T.mean()), "p10": float(np.percentile(T, 10)),
                      "p50": float(np.percentile(T, 50)), "p90": float(np.percentile(T, 90)),
                      "field_roster_mean": float(field_scores.mean())},
        "rank": {"value": "gain / max|gain| + leverage_weight x (field ADP - ceiling rank) / N",
                 "pre_rank": "simulated drafts from every slot, full-horizon lookahead over my remaining picks", **rk},
        "sim": {**res.meta, "seed": seed, "correlation_target_space": priors["correlation"].get("target_space")},
        "freshness": {**norm_meta.get("freshness", {}), "fetched_utc": norm_meta.get("fetched_utc"),
                      "snapshot": norm_meta.get("snapshot")},
        "warnings": warnings,
        "stale": False,
    }
    return players, pts, T, meta


def run(season=None, week=None, from_snapshot=None, contest_name="dk_battle_royale", slates=None,
        out_root: Path | None = None, allow_locked=False, now: datetime | None = None,
        priors: dict | None = None) -> list[str]:
    priors = priors or load_priors()
    contest = load_contest(contest_name)
    out_root = Path(out_root or ROOT / "out")
    now = now or datetime.now(timezone.utc)
    full, norm_meta, _snap = ingest(season, week, from_snapshot, priors)
    built, sl_list, warns = [], *build_slates(norm_meta["games"], slates or contest.slates)
    norm_meta.setdefault("warnings", []).extend(warns)
    for sl in sl_list:
        name = slate_dir_name(norm_meta["season"], norm_meta["week"], contest.name, sl.id)
        if sl.locked(now.timestamp()) and not allow_locked:
            print(f"skip {name}: locked at {datetime.fromtimestamp(sl.lock_ts, timezone.utc).isoformat()}")
            continue
        seed = slate_seed(priors["sim"]["seed"], norm_meta["season"], norm_meta["week"], contest.name, sl.id)
        players, pts, T, meta = build_slate(full, norm_meta, contest, sl, priors, seed)
        path = publish_slate(out_root, name, players, pts, T, meta)
        update_index(out_root, {
            "dir": name, "label": f"{contest.label} - {sl.label}", "contest": contest.name, "slate": sl.id,
            "season": norm_meta["season"], "week": norm_meta["week"], "lock_ts": sl.lock_ts,
            "built_utc": meta["built_utc"], "verified": contest.verified, "n_players": int(pts.shape[1]),
            "n_sims": int(pts.shape[0]), "warnings": len(meta["warnings"]), "stale": False})
        built.append(str(path))
        print(f"built {name}: {pts.shape[1]} players x {pts.shape[0]} sims in {meta['build_seconds']} s")
    return built


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--from-snapshot", type=Path)
    ap.add_argument("--contest", default="dk_battle_royale")
    ap.add_argument("--slate", action="append")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--allow-locked", action="store_true")
    a = ap.parse_args(argv)
    try:
        run(a.season, a.week, a.from_snapshot, a.contest, a.slate, a.out, a.allow_locked)
    except (FPError, IngestError) as e:
        touched = mark_stale(Path(a.out or ROOT / "out"), f"data refresh failed: {e}")
        print(f"build failed: {e}; kept last good builds, marked stale: {touched}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
