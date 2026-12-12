"""BettingPros API v3: player prop and game lines for the week.

    events  GET /v3/events?sport=NFL&season=S&week=W
    offers  GET /v3/offers?sport=NFL&market_id=A:B&event_id=X:Y&page=N   (20 offers a page)

Offers carry player_id = FantasyPros player id. Each response page is saved to the snapshot
(compacted: per selection, every book's main line with cost and fair probability), so a
rebuild from a snapshot reads the same numbers. The key (BP_API_KEY) goes in the x-api-key
header and never reaches the frontend.

The key allows 100 calls a day. Every HTTP attempt is logged to data/bp_calls.json (Budget),
and a fetch stops before it would go over the limit; ingest then reuses the last fetched lines
(ingest.refresh_bp). Only markets that move DK points are fetched, only for games not yet
started, and a 429 is not retried (a retry would spend another call).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .fp_client import ROOT, FPClient, FPError

BASE_URL = "https://api.bettingpros.com/v3"

# market id -> stat column in the player table (78 = anytime TD, split into rush/rec TDs later).
# Read from older snapshots too; 100/333/106 (completions, attempts, rush attempts) score no DK
# points and are no longer fetched.
PROP_MARKETS = {103: "pass_yds", 102: "pass_td", 101: "pass_int", 100: "pass_cmp", 333: "pass_att",
                107: "rush_yds", 106: "rush_att", 105: "rec_yds", 104: "rec", 78: "anytime_td"}
GAME_MARKETS = {1: "moneyline", 2: "total", 3: "spread"}
# one paged request per group; about 1 + 5 + 24 + 1 + 3 = 34 calls for a full week
MARKET_GROUPS = [(103, 102, 101), (107, 105, 104), (78,), (1, 2, 3)]
DAY_S = 86400.0


class BPError(FPError):
    pass


class BudgetExceeded(BPError):
    pass


class Budget:
    """Rolling 24-hour count of BettingPros calls, kept in a JSON file (builds run one at a time,
    under the schedule lock). `reserve` calls are held back for manual checks."""

    def __init__(self, path: Path, limit: int = 100, reserve: int = 5, now=None):
        self.path, self.limit, self.reserve = Path(path), int(limit), int(reserve)
        self.now = now or (lambda: datetime.now(timezone.utc).timestamp())

    def _calls(self) -> list[float]:
        try:
            ts = json.loads(self.path.read_text()).get("calls", [])
        except (OSError, ValueError):
            ts = []
        t = self.now()
        return [float(x) for x in ts if t - float(x) < DAY_S]

    def used(self) -> int:
        return len(self._calls())

    def remaining(self) -> int:
        return self.limit - self.reserve - self.used()

    def record(self, _path: str = "") -> None:
        """on_request hook: refuse once the limit is reached, else log the call."""
        calls = self._calls()
        if len(calls) >= self.limit - self.reserve:
            raise BudgetExceeded(f"BettingPros daily budget used ({len(calls)} calls in 24 h, "
                                 f"limit {self.limit}, {self.reserve} held back)")
        calls.append(self.now())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"limit": self.limit, "calls": calls}))
        os.replace(tmp, self.path)

    def status(self) -> dict:
        calls = self._calls()
        return {"used_24h": len(calls), "limit": self.limit,
                "next_free_utc": (datetime.fromtimestamp(min(calls) + DAY_S, timezone.utc).isoformat()
                                  if calls else None)}


def compact_offer(o: dict) -> dict:
    sels = []
    for s in o.get("selections", []):
        books = []
        for b in s.get("books", []):
            for ln in b.get("lines", []):
                if not ln.get("main") or not ln.get("active", True) or ln.get("is_off"):
                    continue
                m = ln.get("metrics") or {}
                books.append({"book": b.get("id"), "line": ln.get("line"), "cost": ln.get("cost"),
                              "fair": m.get("fair_probability"), "proj": m.get("projection")})
        sels.append({"selection": s.get("selection"), "participant": s.get("participant"),
                     "label": s.get("label"), "books": books})
    parts = [{"id": p.get("id"), "name": p.get("name"),
              "team": (p.get("player") or p.get("team") or {}).get("team") if isinstance(p.get("player"), dict) else None,
              "position": (p.get("player") or {}).get("position")}
             for p in o.get("participants", [])]
    return {"market_id": o.get("market_id"), "event_id": o.get("event_id"), "player_id": o.get("player_id"),
            "team_id": o.get("team_id"), "participants": parts, "selections": sels}


@dataclass
class BPClient(FPClient):
    base_url: str = BASE_URL

    retry_statuses: tuple = (500, 502, 503, 504)      # never retry a 429: it would spend another call
    max_retries: int = 1

    @classmethod
    def from_env(cls, raw_dir: Path | None = None, budget: Budget | None = None, **kw) -> "BPClient":
        load_dotenv(ROOT / ".env")
        key = os.environ.get("BP_API_KEY")
        if not key:
            raise BPError("BP_API_KEY not set (.env)")
        return cls(api_key=key, raw_dir=raw_dir, on_request=budget.record if budget else None, **kw)


def open_events(events: list[dict]) -> list[dict]:
    """Games whose lines can still move: not started, not final."""
    return [e for e in events if str(e.get("status") or "scheduled").lower() == "scheduled"]


def fetch_bp(client: BPClient, season: int, week: int, snap_dir: Path, now: float | None = None) -> dict:
    """Fetch events and offers (games not yet started only), write bp_events.json and
    bp_offers.json to snap_dir. Returns a manifest entry. Raises BPError on failure,
    BudgetExceeded when the daily call budget runs out mid-fetch."""
    client.raw_dir = None
    calls = []
    r = client.get("events", {"sport": "NFL", "season": season, "week": week})
    calls.append({"path": "events", "status": r.status, "error": r.error})
    if not r.ok or not isinstance(r.data, dict):
        raise BPError(f"bp events: {r.error}")
    events = r.data.get("events", [])
    ids = ":".join(str(e["id"]) for e in open_events(events))
    if not ids:
        raise BPError(f"bp events: no open games for season {season} week {week}")
    offers = []
    for group in MARKET_GROUPS:
        page = 1
        while True:
            r = client.get("offers", {"sport": "NFL", "market_id": ":".join(map(str, group)),
                                      "event_id": ids, "page": page})
            calls.append({"path": "offers", "markets": group, "page": page, "status": r.status, "error": r.error})
            if not r.ok or not isinstance(r.data, dict):
                raise BPError(f"bp offers {group} page {page}: {r.error}")
            offers += [compact_offer(o) for o in r.data.get("offers", [])]
            pg = r.data.get("_pagination") or {}
            if page >= int(pg.get("total_pages") or 1) or page >= 200:
                break
            page += 1
    snap_dir.mkdir(parents=True, exist_ok=True)
    stamp = (datetime.fromtimestamp(now, timezone.utc) if now is not None else datetime.now(timezone.utc)).isoformat()
    ev = [{k: e.get(k) for k in ("id", "home", "visitor", "scheduled", "status", "week", "season")} for e in events]
    (snap_dir / "bp_events.json").write_text(json.dumps({"fetched_utc": stamp, "body": ev}))
    (snap_dir / "bp_offers.json").write_text(json.dumps({"fetched_utc": stamp, "body": offers}))
    return {"fetched_utc": stamp, "events": len(ev), "offers": len(offers), "calls": len(calls),
            "errors": [c for c in calls if c["error"]]}
