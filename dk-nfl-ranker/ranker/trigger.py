"""Rebuild button backend: a small HTTP service on localhost that nginx exposes,
behind the site's basic auth, as

    GET  /api/status    {"running", "cooldown_s", "last": {...}}
    POST /api/rebuild   starts `python -m ranker.schedule --force` in the background
    POST /api/variants  computes the other ranking-settings lists for the current build
                        (python -m ranker.variants; no API calls), if neither it nor a build is running
    POST /api/adp?slate=main   body = DraftKings pre-draft rankings CSV; validated and saved to
                        data/adp/<slate>.csv for the next build (see dk_adp.py)

It takes no parameters and runs only that one fixed command. Guards:
  * one build at a time (a live child process, or the build lock held by a cron run);
  * COOLDOWN_S between manual builds, so the FantasyPros key can't be burned through;
  * POST needs the header X-DKR: rebuild / adp / variants (matching the path) and, when the browser sends one, an Origin that
    matches the Host. A cross-site page can't set that header without a CORS preflight,
    which this service never approves, so cached basic-auth credentials can't be reused
    from another site.

    python -m ranker.trigger [--host 127.0.0.1] [--port 8099]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import dk_adp
from .bp_client import Budget
from .config import ROOT, load_priors
from . import schedule

COOLDOWN_S = 600


class Trigger:
    def __init__(self, cmd: list[str] | None = None, cwd: Path = ROOT, data_dir: Path = ROOT / "data",
                 log_path: Path = ROOT / "logs" / "build.log", cooldown_s: float = COOLDOWN_S,
                 out_root: Path = ROOT / "out"):
        self.out_root = out_root
        self.variants_pid = data_dir / "variants.pid"
        self.cmd = cmd or [sys.executable, "-m", "ranker.schedule", "--force"]
        self.cwd = cwd
        self.lock_path = data_dir / "schedule_state.lock"
        self.state_path = data_dir / "schedule_state.json"
        self.trig_path = data_dir / "trigger_state.json"
        self.data_dir = data_dir
        self.log_path = log_path
        self.cooldown_s = cooldown_s
        self.proc: subprocess.Popen | None = None
        self.mu = threading.Lock()
        try:
            self.last_trigger = json.loads(self.trig_path.read_text()).get("last_trigger_ts", 0.0)
        except (OSError, ValueError):
            self.last_trigger = 0.0

    def _lock_held(self) -> bool:
        if not self.lock_path.exists():
            return False
        with open(self.lock_path, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
            return False

    def running(self) -> bool:
        if self.proc is not None:
            if self.proc.poll() is None:
                return True
            self.proc = None                   # reaped
        return self._lock_held()

    def status(self) -> dict:
        with self.mu:
            running = self.running()
            cooldown = max(0.0, self.last_trigger + self.cooldown_s - time.time())
        last = None
        try:
            rec = json.loads(self.state_path.read_text()).get("manual")
            if rec:
                last = {"rc": rec.get("last_rc"), "ok": rec.get("ok"), "started_utc": rec.get("last_utc")}
        except (OSError, ValueError):
            pass
        try:
            lim = int(load_priors().get("market", {}).get("bp_daily_limit", 100))
        except Exception:                      # status must answer even with a broken priors file
            lim = 100
        bp = Budget(self.data_dir / "bp_calls.json", lim).status()
        return {"running": running, "cooldown_s": int(round(cooldown)), "last": last, "bp": bp,
                "variants_running": schedule.variants_running(self.variants_pid),
                "started_utc": (datetime.fromtimestamp(self.last_trigger, timezone.utc).isoformat()
                                if self.last_trigger else None)}

    def start_variants(self) -> tuple[int, dict]:
        with self.mu:
            if self.running():
                return 409, {"error": "a build is running; the lists start when it finishes"}
            if schedule.variants_running(self.variants_pid):
                return 409, {"error": "already computing"}
            proc = schedule.start_variants(self.out_root, self.variants_pid, self.log_path.parent / "variants.log")
            if proc is None:
                return 409, {"error": "no build published yet"}
        return 202, {"started": True}

    def start(self) -> tuple[int, dict]:
        with self.mu:
            if self.running():
                return 409, {"error": "a build is already running"}
            wait = self.last_trigger + self.cooldown_s - time.time()
            if wait > 0:
                return 429, {"error": f"rebuilt recently; wait {int(wait) + 1} s", "cooldown_s": int(wait) + 1}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            log = open(self.log_path, "ab")
            try:
                self.proc = subprocess.Popen(self.cmd, cwd=self.cwd, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
            finally:
                log.close()
            self.last_trigger = time.time()
            tmp = self.trig_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"last_trigger_ts": self.last_trigger}))
            os.replace(tmp, self.trig_path)
        return 202, {"started": True}


def make_handler(trig: Trigger):
    class Handler(BaseHTTPRequestHandler):
        server_version = "dkr-trigger"

        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/api/status":
                return self._send(200, trig.status())
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlsplit(self.path)
            if path.path not in ("/api/rebuild", "/api/adp", "/api/variants"):
                return self._send(404, {"error": "not found"})
            if self.headers.get("X-DKR") != path.path.rsplit("/", 1)[1]:
                return self._send(403, {"error": "missing X-DKR header"})
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host", ""):
                return self._send(403, {"error": "cross-origin request refused"})
            n = int(self.headers.get("Content-Length") or 0)
            if path.path in ("/api/rebuild", "/api/variants"):
                if n:
                    self.rfile.read(min(n, 1024))
                code, body = trig.start() if path.path == "/api/rebuild" else trig.start_variants()
                return self._send(code, body)
            if n <= 0 or n > dk_adp.MAX_BYTES:
                return self._send(413, {"error": "send the CSV file (at most 2 MB)"})
            text = self.rfile.read(n).decode("utf-8", errors="replace")
            slate = dict(p.split("=", 1) for p in path.query.split("&") if "=" in p).get("slate", "")
            try:
                info = dk_adp.save(trig.data_dir, slate, text)
            except dk_adp.ADPError as e:
                return self._send(400, {"error": str(e)})
            self._send(200, {"saved": True, **info})

        def log_message(self, fmt, *args):
            sys.stderr.write(f"{self.log_date_time_string()} {fmt % args}\n")

    return Handler


def serve(host: str, port: int, trig: Trigger | None = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(trig or Trigger()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args(argv)
    srv = serve(a.host, a.port)
    print(f"dkr-trigger listening on {a.host}:{a.port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
