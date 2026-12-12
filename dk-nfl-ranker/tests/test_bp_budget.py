import json

import pytest

from ranker.bp_client import MARKET_GROUPS, Budget, BudgetExceeded, fetch_bp
from ranker.fp_client import FPResponse
from ranker.ingest import refresh_bp


class Clock:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeBP:
    """Stands in for BPClient: 3 events (one final), 2 offer pages per market group."""
    def __init__(self, budget=None, fail_at=None):
        self.on_request = budget.record if budget else None
        self.raw_dir = None
        self.params = []
        self.fail_at = fail_at

    def get(self, path, params=None, tag=None):
        if self.on_request:
            self.on_request(path)
        self.params.append((path, dict(params or {})))
        if self.fail_at is not None and len(self.params) >= self.fail_at:
            return FPResponse(path, params, 429, 0.0, {}, {"message": "limit"}, error="HTTP 429")
        if path == "events":
            ev = [{"id": 1, "status": "closed"}, {"id": 2, "status": "scheduled"}, {"id": 3, "status": "scheduled"}]
            return FPResponse(path, params, 200, 0.0, {}, {"events": ev})
        o = {"market_id": int(params["market_id"].split(":")[0]), "event_id": 2, "player_id": 7, "selections": []}
        return FPResponse(path, params, 200, 0.0, {}, {"offers": [o], "_pagination": {"total_pages": 2}})


def test_budget_rolling_window(tmp_path):
    clk = Clock()
    b = Budget(tmp_path / "calls.json", limit=10, reserve=2, now=clk)
    for _ in range(8):
        b.record()
    assert b.used() == 8 and b.remaining() == 0
    with pytest.raises(BudgetExceeded):
        b.record()
    clk.t += 86400 + 1                       # a day later the window has emptied
    assert b.used() == 0 and b.remaining() == 8
    assert Budget(tmp_path / "calls.json", limit=10, now=clk).status()["used_24h"] == 0


def test_fetch_skips_started_games_and_pointless_markets(tmp_path):
    c = FakeBP()
    info = fetch_bp(c, 2026, 14, tmp_path)
    offers = [p for p in c.params if p[0] == "offers"]
    assert all(p[1]["event_id"] == "2:3" for p in offers)
    assert not any("100" in p[1]["market_id"].split(":") for p in offers)
    assert info["calls"] == 1 + 2 * len(MARKET_GROUPS)
    assert json.loads((tmp_path / "bp_offers.json").read_text())["body"]


def test_refresh_reuses_within_interval_and_budget(tmp_path):
    week = tmp_path / "raw" / "2026-w14"
    data = tmp_path / "data"
    clk = Clock()
    cfg = {"bp_daily_limit": 50, "bp_reserve": 2, "bp_min_refresh_min": 90}
    made = []

    def client(budget):
        made.append(FakeBP(budget))
        return made[-1]

    def snap(name):
        d = week / name
        d.mkdir(parents=True)
        return d

    s1 = snap("a")
    bp = refresh_bp(2026, 14, s1, cfg, data, clk, client)
    n = 1 + 2 * len(MARKET_GROUPS)
    assert bp["calls"] == n and bp["budget"]["used_24h"] == n
    (s1 / "manifest.json").write_text(json.dumps({"bettingpros": bp}))

    clk.t += 30 * 60                         # rebuild 30 min later: reuse, no calls
    s2 = snap("b")
    bp2 = refresh_bp(2026, 14, s2, cfg, data, clk, client)
    assert bp2["reused_from"] == "a" and "min ago" in bp2["reason"] and len(made) == 1
    assert (s2 / "bp_offers.json").read_bytes() == (s1 / "bp_offers.json").read_bytes()
    (s2 / "manifest.json").write_text(json.dumps({"bettingpros": bp2}))

    clk.t += 2 * 3600                        # interval passed; the last fetch took 9 calls and 39 are left
    s3 = snap("c")
    bp3 = refresh_bp(2026, 14, s3, cfg, data, clk, client)
    assert bp3.get("calls") == n
    (s3 / "manifest.json").write_text(json.dumps({"bettingpros": bp3}))

    clk.t += 2 * 3600                        # a tighter limit: 20 - 2 - 18 used = 0 left, reuse the newest lines
    s4 = snap("d")
    bp4 = refresh_bp(2026, 14, s4, {**cfg, "bp_daily_limit": 20}, data, clk, client)
    assert bp4["reused_from"] == "c" and "budget" in bp4["reason"] and len(made) == 2


def test_refresh_falls_back_when_fetch_fails(tmp_path):
    week = tmp_path / "raw" / "2026-w14"
    data = tmp_path / "data"
    clk = Clock()
    cfg = {"bp_min_refresh_min": 90}
    s1 = week / "a"
    s1.mkdir(parents=True)
    bp = refresh_bp(2026, 14, s1, cfg, data, clk, lambda budget: FakeBP(budget, fail_at=3))
    assert "429" in bp["error"]              # nothing to fall back to
    assert not (s1 / "bp_offers.json").exists()
    bp = refresh_bp(2026, 14, s1, cfg, data, clk, lambda budget: FakeBP(budget))
    (s1 / "manifest.json").write_text(json.dumps({"bettingpros": bp}))
    clk.t += 3 * 3600
    s2 = week / "b"
    s2.mkdir()
    bp2 = refresh_bp(2026, 14, s2, cfg, data, clk, lambda budget: FakeBP(budget, fail_at=3))
    assert bp2["reused_from"] == "a" and "fetch failed" in bp2["reason"]
    assert (s2 / "bp_offers.json").exists()
