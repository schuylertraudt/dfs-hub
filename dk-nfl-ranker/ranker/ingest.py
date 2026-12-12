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
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT, load_priors
from .bp_client import BPClient, BPError, Budget, fetch_bp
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


BP_FILES = ("bp_events.json", "bp_offers.json")
BP_DEFAULT_CALLS = 40          # assumed cost of a fetch when no earlier one this week says otherwise


def _ts(iso: str | None) -> float | None:
    try:
        return datetime.fromisoformat(iso).timestamp()
    except (TypeError, ValueError):
        return None


def latest_bp(week_dir: Path, exclude: Path | None = None) -> tuple[Path, float, int | None] | None:
    """Newest snapshot of this week holding BettingPros lines: (dir, fetched ts, calls that fetch made)."""
    best = None
    for d in Path(week_dir).iterdir() if Path(week_dir).is_dir() else []:
        if d == exclude or not (d / "bp_offers.json").exists():
            continue
        try:
            ts = _ts(json.loads((d / "bp_offers.json").read_text()).get("fetched_utc"))
            bp = json.loads((d / "manifest.json").read_text()).get("bettingpros") or {}
        except (OSError, ValueError):
            continue
        calls = bp.get("calls") if not bp.get("reused_from") else None
        # newest lines; between copies of the same fetch, the snapshot that made it
        if ts is not None and (best is None or (ts, calls is not None) > (best[1], best[2] is not None)):
            best = (d, ts, calls)
    return best


def refresh_bp(season: int, week: int, snap: Path, cfg: dict, data_dir: Path | None = None,
               clock=None, client_fn=None) -> dict:
    """BettingPros lines for this snapshot, within the daily call budget. Fetches when the last
    fetch of the week is older than bp_min_refresh_min and the budget covers a full fetch;
    otherwise (or when the fetch fails) copies the last fetched lines into the snapshot.
    Returns the manifest entry."""
    clock = clock or (lambda: datetime.now(timezone.utc).timestamp())
    now = clock()
    budget = Budget(Path(data_dir or ROOT / "data") / "bp_calls.json", int(cfg.get("bp_daily_limit", 100)),
                    int(cfg.get("bp_reserve", 5)), now=clock)
    prev = latest_bp(snap.parent, exclude=snap)

    def reuse(reason: str) -> dict:
        if prev is None:
            return {"error": reason, "budget": budget.status()}
        for f in BP_FILES:
            if (prev[0] / f).exists():
                shutil.copy2(prev[0] / f, snap / f)
        return {"reused_from": prev[0].name, "fetched_utc": datetime.fromtimestamp(prev[1], timezone.utc).isoformat(),
                "reason": reason, "budget": budget.status()}

    if prev is not None and now - prev[1] < float(cfg.get("bp_min_refresh_min", 90)) * 60:
        return reuse(f"lines fetched {int((now - prev[1]) / 60)} min ago")
    need = int(prev[2] or BP_DEFAULT_CALLS) if prev else BP_DEFAULT_CALLS
    if budget.remaining() < need:
        return reuse(f"daily call budget: {max(budget.remaining(), 0)} calls left, a fetch takes about {need}")
    try:
        bp = fetch_bp((client_fn or BPClient.from_env)(budget=budget), season, week, snap, now)
    except BPError as e:
        return reuse(f"fetch failed: {e}")
    return {**bp, "budget": budget.status()}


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
           priors: dict | None = None, write: bool = True):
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
        bp = refresh_bp(season, week, snap, priors.get("market", {}))
        m = json.loads((snap / "manifest.json").read_text())
        m["bettingpros"] = bp
        (snap / "manifest.json").write_text(json.dumps(m, indent=1))
    else:
        snap = Path(from_snapshot)
    bodies, manifest = load_snapshot(snap)
    table, meta = build_player_table(bodies, manifest["season"], manifest["week"], priors)
    table, mk = apply_market(table, bodies.get("bp_offers"), priors.get("market", {}))
    bpm = manifest.get("bettingpros") or {}
    bp_err = bpm.get("error")
    if bp_err:
        mk["reason"] = f"BettingPros fetch failed: {bp_err}"
    fetched = _ts(bpm.get("fetched_utc"))
    mk["lines_fetched_utc"] = bpm.get("fetched_utc")
    mk["lines_reused"] = bpm.get("reason") if bpm.get("reused_from") else None
    mk["bp_budget"] = bpm.get("budget")
    built = _ts(manifest.get("fetched_utc"))
    if mk["used"] and fetched and built and built - fetched > 12 * 3600:
        meta["warnings"].append(f"betting lines are {(built - fetched) / 3600:.0f} h old "
                                f"({bpm.get('reason') or 'reused'})")
    if not mk["used"]:
        meta["warnings"].append(f"betting markets not used ({mk['reason']}); projections are FantasyPros + ECR only")
    mk["games"] = game_lines(bodies.get("bp_offers"), bodies.get("bp_events"))
    meta["market"] = mk
    meta["snapshot"] = str(snap)
    meta["fetched_utc"] = manifest.get("fetched_utc")
    if write:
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
