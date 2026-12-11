"""Fetch a weekly FantasyPros snapshot and build the normalized player table.

    python -m ranker.ingest                      # resolve season/week, fetch, normalize
    python -m ranker.ingest --week 14
    python -m ranker.ingest --from-snapshot data/raw/2026-w14/20261208T030000Z

A snapshot is a directory of raw API responses (one JSON per call, see
fp_client) plus manifest.json. Normalization always reads from disk, so a live
build and an offline rebuild of a saved snapshot run the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT, load_priors
from .bp_client import BPClient, BPError, fetch_bp
from .fp_client import FPClient, FPError
from .market import apply_market, game_lines
from .normalize import IngestError, build_player_table

ECR_POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]


def default_season(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 3 else now.year - 1


def resolve_week(client: FPClient, season: int, now: datetime | None = None) -> tuple[int, dict]:
    """FP's 'current week' stays on the in-progress week through MNF.
    Once every kickoff of that week has started, target week + 1."""
    now = now or datetime.now(timezone.utc)
    r = client.get(f"nfl/{season}/consensus-rankings",
                   {"position": "QB", "scoring": "PPR", "type": "weekly"}, tag="week_probe")
    if not r.ok or not isinstance(r.data, dict):
        raise FPError(f"week probe failed: {r.error}")
    api_week = int(r.data.get("week") or 0)
    if api_week <= 0:
        raise FPError(f"week probe returned week={r.data.get('week')!r} (offseason?)")
    kicks = [int(p["player_game_kickoff_ts"]) for p in r.data.get("players", []) if p.get("player_game_kickoff_ts")]
    all_started = bool(kicks) and max(kicks) <= now.timestamp()
    week = api_week + 1 if all_started else api_week
    return week, {"api_week": api_week, "api_week_all_kickoffs_started": all_started, "target_week": week}


def fetch_snapshot(client: FPClient, season: int, week: int, snap_dir: Path, extra: dict | None = None) -> Path:
    client.raw_dir = snap_dir
    calls = []

    def get(path, params, tag):
        r = client.get(path, params, tag=tag)
        calls.append({"tag": tag, "path": path, "params": r.params, "status": r.status,
                      "elapsed_s": r.elapsed_s, "error": r.error})
        if not r.ok:
            raise FPError(f"{tag}: {r.error}")
        return r

    get("nfl/players", {}, "players")
    get(f"nfl/{season}/projections", {"position": "ALL", "week": week}, "projections")
    for pos in ECR_POSITIONS:
        get(f"nfl/{season}/consensus-rankings",
            {"position": pos, "week": week, "type": "weekly", "scoring": "PPR"}, f"ecr_{pos}")
    get("nfl/injuries", {"week": week}, "injuries")
    manifest = {"season": season, "week": week, "fetched_utc": datetime.now(timezone.utc).isoformat(),
                "calls": calls, **(extra or {})}
    (snap_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return snap_dir


def load_snapshot(snap_dir: Path) -> tuple[dict, dict]:
    """Return ({tag: body}, manifest)."""
    manifest = json.loads((snap_dir / "manifest.json").read_text())
    bodies = {}
    for f in snap_dir.glob("*.json"):
        if f.name in ("manifest.json", "normalized_meta.json"):
            continue
        bodies[f.stem] = json.loads(f.read_text())["body"]
    return bodies, manifest


def ingest(season: int | None = None, week: int | None = None, from_snapshot: Path | None = None,
           priors: dict | None = None):
    priors = priors or load_priors()
    if from_snapshot is None:
        client = FPClient.from_env()
        season = season or default_season()
        info = {}
        if week is None:
            week, info = resolve_week(client, season)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        snap = ROOT / "data" / "raw" / f"{season}-w{week:02d}" / ts
        fetch_snapshot(client, season, week, snap, {"week_resolution": info})
        # betting markets are optional: without them the build runs on FantasyPros alone
        try:
            bp = fetch_bp(BPClient.from_env(), season, week, snap)
        except BPError as e:
            bp = {"error": str(e)}
        m = json.loads((snap / "manifest.json").read_text())
        m["bettingpros"] = bp
        (snap / "manifest.json").write_text(json.dumps(m, indent=1))
    else:
        snap = Path(from_snapshot)
    bodies, manifest = load_snapshot(snap)
    table, meta = build_player_table(bodies, manifest["season"], manifest["week"], priors)
    table, mk = apply_market(table, bodies.get("bp_offers"), priors.get("market", {}))
    bp_err = (manifest.get("bettingpros") or {}).get("error")
    if bp_err:
        mk["reason"] = f"BettingPros fetch failed: {bp_err}"
    if not mk["used"]:
        meta["warnings"].append(f"betting markets not used ({mk['reason']}); projections are FantasyPros + ECR only")
    mk["games"] = game_lines(bodies.get("bp_offers"), bodies.get("bp_events"))
    meta["market"] = mk
    meta["snapshot"] = str(snap)
    meta["fetched_utc"] = manifest.get("fetched_utc")
    table.to_csv(snap / "normalized_players.csv")
    (snap / "normalized_meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return table, meta, snap


def summary(table, meta) -> str:
    lines = [f"season={meta['season']} week={meta['week']} players={len(table)}"]
    lines.append("by position: " + ", ".join(f"{k}={v}" for k, v in table["position"].value_counts().items()))
    mk = meta.get("market", {})
    lines.append(f"betting markets: {'used, ' + str(mk.get('players_covered')) + ' players' if mk.get('used') else 'not used'}")
    lines.append(f"imputed ECR: {int(table['ecr_imputed'].sum())}  "
                 f"injured (p_play<0.98): {int((table['p_play'] < 0.98).sum())}  p_play=0: {int((table['p_play'] == 0).sum())}")
    for k, v in meta["counts"].items():
        lines.append(f"  {k}: {v}")
    for w in meta["warnings"]:
        lines.append(f"WARNING: {w}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--from-snapshot", type=Path)
    a = ap.parse_args(argv)
    try:
        table, meta, snap = ingest(a.season, a.week, a.from_snapshot)
    except (FPError, IngestError) as e:
        print(f"ingest failed: {e}", file=sys.stderr)
        return 2
    print(summary(table, meta))
    print(f"snapshot: {snap}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
