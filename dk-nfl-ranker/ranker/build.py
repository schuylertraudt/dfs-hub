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
import copy
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, load_priors
from .contest import contest_warnings, load_contest
from .export import mark_stale, publish_slate, slate_dir_name, update_index
from . import dk_adp, settings as settings_mod
from dataclasses import replace
from .autopick import build_list, field_thresholds, value_order
from .field import ADP_METHOD, field_adp
from .fp_client import FPError
from .ingest import ingest
from .normalize import IngestError
from .sim import prepare, simulate, slate_seed
from .slate import build_slates, slate_players

PLAYER_FIELDS = ["name", "short_name", "team", "opp", "home", "kickoff_ts", "position", "role",
                 "injury_status", "injury_type", "practice", "p_play", "mean", "p50", "p90", "p99",
                 "ecr_rank", "ecr_tier", "field_adp", "dk_adp", "proj_rank", "pre_rank", "tier", "pos_tier", "value", "my_share", "my_median_pick",
                 "field_drafted", "market_stats", "ecr_imputed", "cv"]


def previous_list(out_root: Path | None, name: str, pool: pd.DataFrame, settings: dict | None = None) -> list | None:
    """Last published pre-rank of this slate, as pool row indices (a starting point for the search).
    None when it was built under different ranking settings: it answers a different question, and the
    keep-previous rule would otherwise hold the old order against the change."""
    if out_root is None:
        return None
    f = Path(out_root) / name / "players.json"
    if not f.exists():
        return None
    try:
        recs = json.loads(f.read_text())
        meta = json.loads((f.parent / "meta.json").read_text()) if (f.parent / "meta.json").exists() else {}
    except ValueError:
        return None
    if settings is not None:
        old = {k: v.get("value") for k, v in (meta.get("settings") or {}).items()
               if k in settings_mod.SCHEMA} or settings_mod.defaults()
        if old != settings:
            return None
    loc = {int(i): k for k, i in enumerate(pool.index)}
    return [loc[int(r["id"])] for r in sorted(recs, key=lambda r: r.get("pre_rank") or 1e9) if int(r["id"]) in loc]


def deviations(df: pd.DataFrame, n: int = 12) -> list[dict]:
    """Players the list moves furthest from field ADP, among those it actually drafts."""
    d = df[df["my_share"] >= 0.05].assign(delta=lambda x: x["field_adp"] - x["pre_rank"])
    d = d.reindex(d["delta"].abs().sort_values(ascending=False).index).head(n)
    return [{"name": r["name"], "position": r["position"], "team": r["team"], "pre_rank": int(r["pre_rank"]),
             "field_adp": int(r["field_adp"]), "my_share": float(r["my_share"]),
             "my_median_pick": None if pd.isna(r["my_median_pick"]) else float(r["my_median_pick"])}
            for _, r in d.iterrows()]


def real_adp(pool: pd.DataFrame, slate, adp_file, model_adp: np.ndarray, warnings: list,
             max_age_s: float | None = 6.5 * 86400) -> tuple:
    """(field ADP rank, DK ADP values, DK rows per pool player, DK frame, info) from an uploaded DK
    file, or None when there is none or it does not fit this slate (stale or another slate).
    max_age_s: how long before lock the file may have been uploaded (None: any time)."""
    if adp_file is None:
        return None
    dk, info = adp_file
    age_ok = slate.lock_ts is None or max_age_s is None or info.get("uploaded_ts", 0) >= slate.lock_ts - max_age_s
    rows = dk_adp.match(dk, pool)
    with_adp = dk.index[dk["ADP"].notna()]
    covered = float(pd.Series(with_adp).isin(rows.dropna().astype(int)).mean())
    if not age_ok:
        warnings.append("DK ADP file was uploaded before this week's slate; using model ADP. Upload this week's file.")
        return None
    if covered < 0.8:
        warnings.append(f"DK ADP file matches only {covered:.0%} of its ranked players to this slate; "
                        "using model ADP. Upload the file for this slate.")
        return None
    rank, val = dk_adp.adp_rank(pool, dk, rows, model_adp)
    info = {**info, "matched_ranked": round(covered, 3), "pool_matched": int(rows.notna().sum())}
    return rank, val, rows, dk, info


def sized_for_slate(contest, slate_id: str, pool: pd.DataFrame) -> tuple:
    """(contest, note). The room size for this slate: `slate_overrides.<slate>.pod_size` in the
    contest file when set, else the configured size capped to what the pool can fill. A room
    drafts pod_size * rounds players and each roster needs its required positions, so a 2-game
    slate (36 players, 5 QBs) cannot hold rooms of 6 x 7: at most 80% of the pool is drafted and
    each drafter needs a player of each required position."""
    ov = ((contest.raw.get("slate_overrides") or {}).get(slate_id) or {})
    if ov.get("pod_size"):
        n = int(ov["pod_size"])
        return replace(contest, pod_size=n), (f"room size {n} (contest file, {slate_id})" if n != contest.pod_size else None)
    counts = pool["position"].value_counts()
    need = {q for sl in contest.slots if len(sl.eligible) == 1 for q in sl.eligible}
    n = contest.pod_size
    while n > 2 and (n * contest.rounds > 0.8 * len(pool) or any(counts.get(q, 0) < n for q in need)):
        n -= 1
    if n == contest.pod_size:
        return contest, None
    return replace(contest, pod_size=n), (f"{len(pool)} players on this slate: rooms of {n} instead of "
                                          f"{contest.pod_size}; set slate_overrides.{slate_id}.pod_size in the "
                                          f"contest file to DK's room size")


def build_slate(full: pd.DataFrame, norm_meta: dict, contest, slate, priors: dict, seed: int,
                prev_list_fn=None, log=None, adp_file=None) -> tuple:
    t0 = time.time()
    pool_idx = slate_players(full[full["position"].isin(contest.positions)], slate).index
    pool = prepare(full, pool_idx, contest.scoring, priors)
    contest, size_note = sized_for_slate(contest, slate.id, pool)
    # published sims (live draft tab): correlated, so stacks count once you hold a teammate
    res = simulate(pool, contest.scoring, priors, seed=seed)
    P = res.points
    cfg = priors["autopick"]
    warnings = list(norm_meta.get("warnings", [])) + contest_warnings(contest) + ([size_note] if size_note else [])
    model_adp = field_adp(pool, P.mean(0), contest)
    real = real_adp(pool, slate, adp_file, model_adp, warnings)
    adp = real[0] if real else model_adp
    prev = prev_list_fn(pool) if prev_list_fn else None
    # pre-rank sims: same marginals, correlation on only if autopick.correlated. A static list can't
    # condition on the roster you've built, so stacking is left to the live tab.
    corr = bool(cfg.get("correlated", False))
    P_rank = P if corr else simulate(pool, contest.scoring, priors, seed=seed + 7, correlated=False).points
    # the list optimizes for the "ceiling" setting's finish; the published cutoff stays the contest's
    target = float(cfg.get("target_percentile", contest.target_percentile))
    ap = build_list(pool, P_rank, replace(contest, target_percentile=target), adp, cfg, seed + 1,
                    prev_list=prev, log=log, real_adp=real is not None)
    T = ap.T if corr and target == contest.target_percentile else \
        field_thresholds(ap.pods, P, pool["position"].to_numpy(), contest)

    df = pool.copy()
    df["mean"] = P.mean(0)
    for q in (50, 90, 99):
        df[f"p{q}"] = np.percentile(P, q, axis=0)
    df["field_adp"] = adp.astype(int)
    df["dk_adp"] = real[1] if real else np.nan
    df["proj_rank"] = value_order(P.mean(0), pool, contest).astype(int)
    df["kickoff_ts"] = df["kickoff_ts"].astype("Int64")
    df = df.join(ap.table)
    df = df.sort_values("pre_rank")
    cols = list(df.index)
    n_pub = min(int(priors["sim"].get("n_publish", P.shape[0])), P.shape[0])
    pts = P[:n_pub, [pool.index.get_loc(i) for i in cols]]
    T = T[:n_pub]
    players = df[[c for c in PLAYER_FIELDS if c in df.columns]]

    card = ap.scorecard
    extra = {}
    if real:
        _, _, rows, dk, info = real
        extra["dk_rankings.csv"] = dk_adp.rankings_csv(dk, rows, ap.table["pre_rank"].to_numpy())
        extra["dk_template.json"] = dk_adp.template_json(dk, rows)
    if card["published"] not in ("optimized", "previous"):
        warnings.append(f"optimized list did not beat the {card['published']} baseline on held-out drafts; "
                        f"published the {card['published']} order")
    card["deviations"] = deviations(df)
    f0 = cfg["fields"][0]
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
        "adp_method": ("DraftKings ADP from the uploaded pre-draft rankings file; players without one follow "
                       "in model order (" + ADP_METHOD + ")") if real else ADP_METHOD,
        "dk_adp": ({k: v for k, v in real[4].items()} if real else None),
        # the live page's availability model uses the first field model's board noise
        "field_model": {"adp_noise_sd": float(f0["sd"]), "adp_noise_slope": float(f0["slope"]),
                        "models": card["fields"]},
        "threshold": {"mean": float(T.mean()), "p10": float(np.percentile(T, 10)),
                      "p50": float(np.percentile(T, 50)), "p90": float(np.percentile(T, 90)),
                      "method": "per sim: top-1% cutoff of each field model's simulated rosters, averaged"},
        "rank": {"pre_rank": "list optimized for P(top 1%) when drafted top-down, over simulated drafts "
                             "against an ensemble of field models; " + ("correlated" if corr else
                             "uncorrelated (no stacking)") + " sims; checked on held-out drafts and sims",
                 **{k: v for k, v in cfg.items() if k != "fields"}},
        "scorecard": card,
        "market": {k: v for k, v in norm_meta.get("market", {}).items() if k != "games"},
        "games": norm_meta.get("market", {}).get("games", []),
        "sim": {**res.meta, "seed": seed, "correlation_target_space": priors["correlation"].get("target_space")},
        "freshness": {**norm_meta.get("freshness", {}), "fetched_utc": norm_meta.get("fetched_utc"),
                      "snapshot": norm_meta.get("snapshot")},
        "warnings": warnings,
        "stale": False,
    }
    return players, pts, T, meta, extra


def run(season=None, week=None, from_snapshot=None, contest_name="dk_battle_royale", slates=None,
        out_root: Path | None = None, allow_locked=False, now: datetime | None = None,
        priors: dict | None = None, data_dir: Path | None = None, ingested=None,
        keep: dict | None = None) -> list[str]:
    """`ingested` reuses an earlier ingest; `keep`, if given, receives this run's ingest under "ingested"."""
    contest = load_contest(contest_name)
    out_root = Path(out_root or ROOT / "out")
    data_dir = Path(data_dir or ROOT / "data")
    # the published list uses the default settings; ranker.variants adds the other combinations
    st = settings_mod.defaults()
    priors = settings_mod.apply(priors or load_priors(), st)
    now = now or datetime.now(timezone.utc)
    full, norm_meta, _snap = ingested or ingest(season, week, from_snapshot, priors)
    if keep is not None:
        keep["ingested"] = (full, copy.deepcopy(norm_meta), _snap)
    built, sl_list, warns = [], *build_slates(norm_meta["games"], slates or contest.slates)
    norm_meta.setdefault("warnings", []).extend(warns)
    for sl in sl_list:
        name = slate_dir_name(norm_meta["season"], norm_meta["week"], contest.name, sl.id)
        if sl.locked(now.timestamp()) and not allow_locked:
            print(f"skip {name}: locked at {datetime.fromtimestamp(sl.lock_ts, timezone.utc).isoformat()}")
            continue
        seed = slate_seed(priors["sim"]["seed"], norm_meta["season"], norm_meta["week"], contest.name, sl.id)
        try:
            adp_file = dk_adp.load(data_dir, sl.id)
        except dk_adp.ADPError as e:
            adp_file = None
            norm_meta["warnings"].append(f"DK ADP file for {sl.id} unreadable: {e}")
        players, pts, T, meta, extra = build_slate(
            full, norm_meta, contest, sl, priors, seed,
            prev_list_fn=lambda pool, n=name: previous_list(out_root, n, pool, st),
            log=lambda m, n=name: print(f"[{n}] {m}", flush=True), adp_file=adp_file)
        meta["settings"] = settings_mod.describe(st)
        path = publish_slate(out_root, name, players, pts, T, meta, extra)
        update_index(out_root, {
            "dir": name, "label": f"{contest.label} - {sl.label}", "contest": contest.name, "slate": sl.id,
            "season": norm_meta["season"], "week": norm_meta["week"], "lock_ts": sl.lock_ts,
            "built_utc": meta["built_utc"], "verified": contest.verified, "n_players": int(pts.shape[1]),
            "n_sims": int(pts.shape[0]), "warnings": len(meta["warnings"]), "stale": False})
        built.append(str(path))
        sc = meta["scorecard"]
        ho = sc["held_out"]
        print(f"built {name}: {pts.shape[1]} players x {pts.shape[0]} sims in {meta['build_seconds']} s; "
              f"published {sc['published']} list, held-out P(top {100 * priors['autopick']['target_percentile']:g}%) "
              + ", ".join(f"{k} {v['p_top1']:.2f}%" for k, v in ho.items()))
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
    ap.add_argument("--no-playoffs", action="store_true", help="skip the playoff best ball build")
    a = ap.parse_args(argv)
    try:
        keep: dict = {}
        run(a.season, a.week, a.from_snapshot, a.contest, a.slate, a.out, a.allow_locked, keep=keep)
    except (FPError, IngestError) as e:
        touched = mark_stale(Path(a.out or ROOT / "out"), f"data refresh failed: {e}")
        print(f"build failed: {e}; kept last good builds, marked stale: {touched}", file=sys.stderr)
        return 2
    if not a.no_playoffs and a.contest == "dk_battle_royale" and not a.slate:
        # playoff best ball rides on the same snapshot while its draft window is open
        from . import playoffs
        try:
            playoffs.run(out_root=a.out, ingested=keep.get("ingested"))
        except Exception as e:          # noqa: BLE001 - Battle Royale is already published
            import traceback
            traceback.print_exc()
            # Battle Royale is published: the run counts as a success; the playoffs slate keeps its last build
            print(f"playoffs build failed: {type(e).__name__}: {e}", file=sys.stderr)
            mark_stale(Path(a.out or ROOT / "out"), f"playoff build failed: {type(e).__name__}: {e}", kind="playoffs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
