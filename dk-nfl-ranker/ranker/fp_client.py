"""Minimal FantasyPros public API v2 client.

Every response is snapshotted to data/raw/<run_ts>/ so normalizers are built
and tested against real payloads, never assumed shapes.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

BASE_URL = "https://api.fantasypros.com/public/v2/json"
ROOT = Path(__file__).resolve().parent.parent
RATE_HEADER_RE = re.compile(r"rate|limit|remaining|retry|quota|cache-control|x-cache|apigw", re.I)


class FPError(RuntimeError):
    pass


@dataclass
class FPResponse:
    path: str
    params: dict
    status: int
    elapsed_s: float
    headers: dict
    data: Any
    raw_file: Path | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.error is None


@dataclass
class FPClient:
    api_key: str | None = None
    raw_dir: Path | None = None
    timeout: float = 30.0
    max_retries: int = 4
    # Phase 0: API Gateway throttle (429 TooManyRequestsException, no
    # Retry-After / limit headers). ~10-request burst, ~1 req/s sustained.
    min_interval_s: float = 1.1
    session: requests.Session = field(default_factory=requests.Session)
    base_url: str = BASE_URL
    retry_statuses: tuple = (429, 500, 502, 503, 504)
    on_request: Any = None          # called before every HTTP attempt (BettingPros call budget)
    _last: float = 0.0

    @classmethod
    def from_env(cls, raw_dir: Path | None = None, **kw) -> "FPClient":
        load_dotenv(ROOT / ".env")
        key = os.environ.get("FP_API_KEY")
        if not key:
            raise FPError("FP_API_KEY not set (.env)")
        return cls(api_key=key, raw_dir=raw_dir, **kw)

    def get(self, path: str, params: dict | None = None, tag: str | None = None) -> FPResponse:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"x-api-key": self.api_key or "", "Accept": "application/json"}
        last_err = None
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            if self.on_request is not None:
                self.on_request(path)
            t0 = time.monotonic()
            self._last = t0
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2 ** attempt)
                continue
            elapsed = round(time.monotonic() - t0, 3)
            hdrs = {k: v for k, v in resp.headers.items() if RATE_HEADER_RE.search(k)}
            if resp.status_code in self.retry_statuses and attempt < self.max_retries:
                ra = resp.headers.get("Retry-After")
                time.sleep(float(ra) if ra and ra.isdigit() else 2 * 2 ** attempt)
                last_err = f"HTTP {resp.status_code}"
                continue
            data, err = None, None
            try:
                data = resp.json()
            except ValueError:
                err = f"non-JSON body: {resp.text[:200]!r}"
            if resp.status_code != 200 and err is None:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            r = FPResponse(path, params, resp.status_code, elapsed, hdrs, data, error=err)
            r.raw_file = self._snapshot(path, params, tag, resp)
            return r
        return FPResponse(path, params, 0, 0.0, {}, None, error=last_err)

    def _snapshot(self, path, params, tag, resp) -> Path | None:
        if not self.raw_dir:
            return None
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        slug = tag or re.sub(r"[^A-Za-z0-9]+", "_", path).strip("_")
        if params and not tag:
            slug += "__" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
        f = self.raw_dir / f"{slug}.json"
        body: Any
        try:
            body = resp.json()
        except ValueError:
            body = resp.text
        f.write_text(json.dumps({
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
            "url": resp.url.replace(self.api_key or "\0", "<key>"),
            "path": path, "params": params, "status": resp.status_code,
            "headers": dict(resp.headers), "body": body,
        }, indent=1))
        return f
