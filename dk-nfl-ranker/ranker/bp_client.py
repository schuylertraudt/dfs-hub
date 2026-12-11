"""BettingPros API v3: player prop and game lines for the week.

    events  GET /v3/events?sport=NFL&season=S&week=W
    offers  GET /v3/offers?sport=NFL&market_id=A:B&event_id=X:Y&page=N   (20 offers a page)

Offers carry player_id = FantasyPros player id. Each response page is saved to the snapshot
(compacted: per selection, every book's main line with cost and fair probability), so a
rebuild from a snapshot reads the same numbers. The key (BP_API_KEY) goes in the x-api-key
header and never reaches the frontend.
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

# market id -> stat column in the player table (78 = anytime TD, split into rush/rec TDs later)
PROP_MARKETS = {103: "pass_yds", 102: "pass_td", 101: "pass_int", 100: "pass_cmp", 333: "pass_att",
                107: "rush_yds", 106: "rush_att", 105: "rec_yds", 104: "rec", 78: "anytime_td"}
GAME_MARKETS = {1: "moneyline", 2: "total", 3: "spread"}
MARKET_GROUPS = [(103, 102, 101), (100, 333, 106), (107, 105, 104), (78,), (1, 2, 3)]


class BPError(FPError):
    pass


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

    @classmethod
    def from_env(cls, raw_dir: Path | None = None, **kw) -> "BPClient":
        load_dotenv(ROOT / ".env")
        key = os.environ.get("BP_API_KEY")
        if not key:
            raise BPError("BP_API_KEY not set (.env)")
        return cls(api_key=key, raw_dir=raw_dir, **kw)


def fetch_bp(client: BPClient, season: int, week: int, snap_dir: Path) -> dict:
    """Fetch events and offers, write bp_events.json and bp_offers.json to snap_dir.
    Returns a manifest entry. Raises BPError on failure (the build then runs on FP alone)."""
    client.raw_dir = None
    calls = []
    r = client.get("events", {"sport": "NFL", "season": season, "week": week})
    calls.append({"path": "events", "status": r.status, "error": r.error})
    if not r.ok or not isinstance(r.data, dict):
        raise BPError(f"bp events: {r.error}")
    events = r.data.get("events", [])
    ids = ":".join(str(e["id"]) for e in events)
    if not ids:
        raise BPError(f"bp events: none for season {season} week {week}")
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
    stamp = datetime.now(timezone.utc).isoformat()
    ev = [{k: e.get(k) for k in ("id", "home", "visitor", "scheduled", "status", "week", "season")} for e in events]
    (snap_dir / "bp_events.json").write_text(json.dumps({"fetched_utc": stamp, "body": ev}))
    (snap_dir / "bp_offers.json").write_text(json.dumps({"fetched_utc": stamp, "body": offers}))
    return {"fetched_utc": stamp, "events": len(ev), "offers": len(offers), "calls": len(calls),
            "errors": [c for c in calls if c["error"]]}
