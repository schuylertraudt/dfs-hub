"""Publish a slate to out/.

out/{season}-w{week}-{contest}-{slate}/   (playoff best ball: out/{season}-{contest}-playoffs/, one per season)
    meta.json        build info, contest, slate, ADP method, freshness, warnings, file layout
    dk_rankings.csv  (when a DK pre-draft rankings file was uploaded) DK's file in pre_rank order
    players.json     one object per player, in sims column order (= pre_rank order)
    sims.bin         Int16 little-endian, DK points x 10, row-major [n_sims][n_players]
    thresholds.bin   Int16 little-endian, leaderboard threshold x 10 per sim [n_sims]
out/index.json       available slates

A slate directory is written to a staging dir and swapped in, so a reader never
sees a half-written build. Rank changes are taken from the previous build of the
same slate.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SCALE = 10
INT16_MAX = 32767


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x, np.float64) * SCALE), -INT16_MAX, INT16_MAX).astype("<i2")


def write_bin(path: Path, x: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(to_int16(x)).tobytes())


def read_bin(path: Path, shape: tuple) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype="<i2").reshape(shape).astype(np.float32) / SCALE


def slate_dir_name(season: int, week: int, contest: str, slate: str) -> str:
    return f"{season}-w{week:02d}-{contest}-{slate}"


def _clean(v):
    if v is pd.NA:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return v


def players_records(df: pd.DataFrame) -> list[dict]:
    recs = []
    for fp_id, r in df.iterrows():
        recs.append({k: _clean(v) for k, v in {"id": int(fp_id), **r.to_dict()}.items()})
    return recs


def publish_slate(out_root: Path, name: str, players: pd.DataFrame, points: np.ndarray, thresholds: np.ndarray,
                  meta: dict, extra_files: dict | None = None) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    final = out_root / name
    stage = out_root / f".staging-{name}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()

    prev = {}
    if (final / "players.json").exists():
        try:
            prev = {p["id"]: p.get("pre_rank") for p in json.loads((final / "players.json").read_text())}
        except (ValueError, KeyError, TypeError):
            prev = {}
    players = players.copy()
    prev_rank = [prev.get(int(i)) for i in players.index]
    # nullable Int64: a plain list with None becomes float NaN in pandas
    players["prev_pre_rank"] = pd.array(prev_rank, dtype="Int64")
    players["rank_change"] = pd.array([None if p is None else int(p) - int(c)
                                       for p, c in zip(prev_rank, players["pre_rank"])], dtype="Int64")

    # last build's variant lists (ranker.variants): starting points and rank changes for the next ones
    if (final / "variants").is_dir():
        (stage / "variants_prev").mkdir()
        for f in (final / "variants").glob("*.json"):
            shutil.copy2(f, stage / "variants_prev" / f.name)

    S, N = points.shape
    write_bin(stage / "sims.bin", points)
    write_bin(stage / "thresholds.bin", thresholds)
    (stage / "players.json").write_text(json.dumps(players_records(players), separators=(",", ":")))
    for fname, text in (extra_files or {}).items():
        (stage / fname).write_text(text)
    meta = {**meta, "files": {
        **{k.split(".")[0]: k for k in (extra_files or {})},
        "players": "players.json",
        "sims": {"file": "sims.bin", "dtype": "int16-le", "scale": SCALE, "shape": [S, N],
                 "layout": "row-major: sims x players; column j = players.json[j]"},
        "thresholds": {"file": "thresholds.bin", "dtype": "int16-le", "scale": SCALE, "shape": [S]},
    }, "previous_build_found": bool(prev)}
    (stage / "meta.json").write_text(json.dumps(meta, indent=1, default=_clean))

    old = out_root / f".old-{name}"
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(stage, final)
    if old.exists():
        shutil.rmtree(old)
    return final


def update_index(out_root: Path, entry: dict | None = None) -> dict:
    """Insert/replace an entry, drop entries whose directory is gone, sort by lock time."""
    path = out_root / "index.json"
    idx = {"slates": []}
    if path.exists():
        try:
            idx = json.loads(path.read_text())
        except ValueError:
            pass
    slates = [s for s in idx.get("slates", []) if (out_root / s["dir"]).exists()]
    if entry:
        slates = [s for s in slates if s["dir"] != entry["dir"]] + [entry]
    slates.sort(key=lambda s: (s.get("lock_ts") or 0, s["dir"]))
    idx = {"generated_utc": datetime.now(timezone.utc).isoformat(), "slates": slates}
    tmp = out_root / ".index.json.tmp"
    tmp.write_text(json.dumps(idx, indent=1))
    os.replace(tmp, path)
    return idx


def mark_stale(out_root: Path, message: str, season: int | None = None, week: int | None = None,
               kind: str | None = None) -> list[str]:
    """API failure: keep the last good builds, add a freshness warning to each (only those of
    `kind`, e.g. "playoffs", when given)."""
    touched = []
    path = out_root / "index.json"
    if not path.exists():
        return touched
    idx = json.loads(path.read_text())
    stamp = datetime.now(timezone.utc).isoformat()
    for s in idx.get("slates", []):
        if season is not None and (s.get("season"), s.get("week")) != (season, week):
            continue
        if kind is not None and s.get("kind") != kind:
            continue
        mp = out_root / s["dir"] / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        m.setdefault("freshness_warnings", []).append({"at_utc": stamp, "message": message})
        m["stale"] = True
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=1))
        os.replace(tmp, mp)
        s["stale"] = True
        touched.append(s["dir"])
    tmp = out_root / ".index.json.tmp"
    tmp.write_text(json.dumps(idx, indent=1))
    os.replace(tmp, path)
    return touched


def prune(out_root: Path, now_ts: float, keep_days: float = 10.0) -> list[str]:
    """Remove published slates that locked more than keep_days ago, and leftover staging dirs."""
    import shutil
    removed = []
    path = out_root / "index.json"
    if path.exists():
        idx = json.loads(path.read_text())
        for s in idx.get("slates", []):
            lock = s.get("lock_ts")
            if lock and now_ts - lock > keep_days * 86400:
                shutil.rmtree(out_root / s["dir"], ignore_errors=True)
                removed.append(s["dir"])
    for d in out_root.glob(".staging-*"):
        if d.is_dir() and now_ts - d.stat().st_mtime > 3600:
            shutil.rmtree(d, ignore_errors=True)
    if removed:
        update_index(out_root)          # drops entries whose directory is gone
    return removed
