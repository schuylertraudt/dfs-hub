"""Scheduled rebuilds. Cron calls this every 15 minutes; it builds only when a run
in SCHEDULE (US Eastern time) is due and has not yet succeeded.

    python -m ranker.schedule              # cron entry point
    python -m ranker.schedule --force      # build now regardless of schedule
    python -m ranker.schedule --next       # print the next scheduled runs

Timezone and DST are handled here (zoneinfo), so the crontab itself is a plain
"*/15 * * * *" and does not depend on the server's timezone.

A due run is attempted on each tick until it succeeds, up to MAX_ATTEMPTS, while
inside WINDOW. On API failure the last good builds stay published and get a
freshness warning (ranker.build / export.mark_stale). After a successful build,
slates that locked more than KEEP_DAYS ago and raw snapshots older than
RAW_KEEP_DAYS are deleted, and ranker.variants starts in the background to add the
lists for the other ranking settings (a new build stops a running one).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import ROOT

ET = ZoneInfo("America/New_York")
# (weekday Mon=0, hour, minute) in ET
SCHEDULE = [
    (2, 18, 0),   # Wed 18:00: first build of the week
    (3, 16, 0),   # Thu 16:00: last build before Primetime locks at TNF kickoff
    (4, 20, 0),   # Fri 20:00: after final injury reports
    (6, 9, 0),    # Sun 09:00
    (6, 11, 0),   # Sun 11:00: last build before the 13:00 lock
]
WINDOW = timedelta(minutes=60)
MAX_ATTEMPTS = 4
KEEP_DAYS = 10
RAW_KEEP_DAYS = 60


def scheduled_runs_around(now_utc: datetime) -> list[datetime]:
    """Scheduled ET datetimes in the week before and after now (tz-aware, ET)."""
    now_et = now_utc.astimezone(ET)
    monday = (now_et - timedelta(days=now_et.weekday())).date()
    out = []
    for wk in (-1, 0, 1):
        for dow, h, m in SCHEDULE:
            d = monday + timedelta(days=7 * wk + dow)
            out.append(datetime(d.year, d.month, d.day, h, m, tzinfo=ET))
    return sorted(out)


LOCK_LEAD = timedelta(hours=2)


def lock_runs(out_root: Path | None) -> list[datetime]:
    """A run LOCK_LEAD before each published slate's lock (Friday and Saturday slates in holiday
    weeks lock between the fixed runs). Playoff best ball locks weeks out: not included."""
    try:
        idx = json.loads((Path(out_root) / "index.json").read_text())
    except (OSError, ValueError, TypeError):
        return []
    out = set()
    for s in idx.get("slates", []):
        if s.get("kind") == "playoffs" or not s.get("lock_ts"):
            continue
        r = datetime.fromtimestamp(int(s["lock_ts"]), ET) - LOCK_LEAD
        out.add(r.replace(minute=r.minute - r.minute % 15, second=0, microsecond=0))
    return sorted(out)


def all_runs(now_utc: datetime, out_root: Path | None = None) -> list[datetime]:
    return sorted(set(scheduled_runs_around(now_utc)) | set(lock_runs(out_root)))


def due_run(now_utc: datetime, out_root: Path | None = None) -> datetime | None:
    """Most recent scheduled run with run <= now < run + WINDOW."""
    hits = [r for r in all_runs(now_utc, out_root) if r <= now_utc < r + WINDOW]
    return hits[-1] if hits else None


def next_runs(now_utc: datetime, n: int = 5, out_root: Path | None = None) -> list[datetime]:
    return [r for r in all_runs(now_utc, out_root) if r > now_utc][:n]


def _load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, path)


def prune_raw(raw_root: Path, now_ts: float, keep_days: float = RAW_KEEP_DAYS) -> int:
    n = 0
    if not raw_root.exists():
        return 0
    for week_dir in raw_root.iterdir():
        if not week_dir.is_dir():
            continue
        for snap in week_dir.iterdir():
            if snap.is_dir() and now_ts - snap.stat().st_mtime > keep_days * 86400:
                shutil.rmtree(snap, ignore_errors=True)
                n += 1
        if week_dir.is_dir() and not any(week_dir.iterdir()):
            week_dir.rmdir()
    return n


def build_once(out_root: Path, now_utc: datetime, build_argv: list[str] | None = None) -> int:
    """One build attempt. 0 = success, 2 = API/ingest failure (stale marked), 1 = other error."""
    from . import build
    from .export import mark_stale, prune
    argv = list(build_argv or []) + ["--out", str(out_root)]
    try:
        rc = build.main(argv)            # handles FPError/IngestError itself: marks stale, returns 2
    except Exception as e:              # noqa: BLE001 - any other failure must still leave a visible warning
        traceback.print_exc()
        mark_stale(out_root, f"build error: {type(e).__name__}: {e}")
        return 1
    if rc == 0:
        removed = prune(out_root, now_utc.timestamp(), KEEP_DAYS)
        n_raw = prune_raw(ROOT / "data" / "raw", now_utc.timestamp())
        if removed or n_raw:
            print(f"pruned slates {removed}, raw snapshots {n_raw}")
    return rc


VARIANTS_PID = ROOT / "data" / "variants.pid"


def stop_variants(pid_file: Path = VARIANTS_PID) -> bool:
    """Stop a running ranker.variants (its lists belong to the build being replaced)."""
    import signal
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return False
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return False
    finally:
        pid_file.unlink(missing_ok=True)
    return True


def variants_running(pid_file: Path = VARIANTS_PID) -> bool:
    try:
        pid = int(pid_file.read_text().strip())
    except (OSError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                   # a finished child of this process is a zombie until reaped
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        return True


def start_variants(out_root: Path, pid_file: Path = VARIANTS_PID, log_path: Path = ROOT / "logs" / "variants.log"):
    """Start ranker.variants in the background (own session), after the build lock is released."""
    import subprocess
    if not (out_root / "index.json").exists():
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "ranker.variants", "--out", str(out_root)], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(proc.pid))
    return proc


def acquire_lock(f, wait_s: float = 3.0) -> bool:
    """Exclusive non-blocking lock, retried briefly: ranker.trigger probes the same lock."""
    import time
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="build now, ignoring the schedule")
    ap.add_argument("--next", action="store_true", help="print the next scheduled runs and exit")
    ap.add_argument("--out", type=Path, default=ROOT / "out")
    ap.add_argument("--state", type=Path, default=ROOT / "data" / "schedule_state.json")
    ap.add_argument("--no-variants", action="store_true", help="skip the other settings combinations")
    a = ap.parse_args(argv)
    now = datetime.now(timezone.utc)

    if a.next:
        for r in next_runs(now, 8, a.out):
            print(r.strftime("%a %Y-%m-%d %H:%M %Z"))
        return 0

    run = None if a.force else due_run(now, a.out)
    if not a.force and run is None:
        return 0
    key = "manual" if a.force else run.isoformat()
    state = _load_state(a.state)
    rec = state.get(key, {"attempts": 0, "ok": False})
    if not a.force and (rec["ok"] or rec["attempts"] >= MAX_ATTEMPTS):
        return 0

    a.state.parent.mkdir(parents=True, exist_ok=True)
    lock = open(a.state.with_suffix(".lock"), "w")
    if not acquire_lock(lock):
        print(f"{now.isoformat()} another build is running; skip")
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"=== {now.isoformat()} run {key} attempt {rec['attempts'] + 1}", flush=True)
    if stop_variants():
        print("stopped the previous build's variant lists", flush=True)
    rc = build_once(a.out, now)
    rec = {"attempts": rec["attempts"] + 1, "ok": rc == 0, "last_rc": rc, "last_utc": now.isoformat()}
    state = {k: v for k, v in _load_state(a.state).items()
             if k == "manual" or datetime.fromisoformat(k) > now - timedelta(days=14)}
    state[key] = rec
    _save_state(a.state, state)
    print(f"=== done rc={rc}", flush=True)
    lock.close()
    if rc == 0 and not a.no_variants:
        start_variants(a.out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
