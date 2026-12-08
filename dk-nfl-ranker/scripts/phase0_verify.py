"""Phase 0: FantasyPros API verification.

Hits every endpoint the ranker depends on for the current NFL week, saves raw
responses to data/raw/phase0_<ts>/, and writes a findings report
(data/raw/phase0_<ts>/REPORT.md + findings.json) answering:

  - working parameters for weekly projections and weekly ECR
  - whether a FLEX / overall ranking exists
  - whether any response carries opponent / game info
  - whether probability of playing is populated
  - field names for ECR std-dev / best / worst
  - rate-limit headers or behaviour

    python -m scripts.phase0_verify [--season 2026] [--week 14] [--burst 15]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ranker.fp_client import ROOT, FPClient, FPResponse  # noqa: E402

POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]
AGG_POSITIONS = ["FLEX", "OP", "ALL", "OVR", "SUPERFLEX", "WRTE", "RBWR"]
OPP_KEYS = ("opp", "opponent", "game", "kickoff", "home", "away", "matchup")
STD_KEYS = ("std", "min", "max", "best", "worst", "ave", "avg", "tier")


def players_of(data: Any) -> list[dict]:
    if isinstance(data, dict):
        for k in ("players", "injuries", "data", "rankings"):
            v = data.get(k)
            if isinstance(v, list):
                return v
    if isinstance(data, list):
        return data
    return []


def key_union(rows: list[dict], nested: str | None = None) -> list[str]:
    c: Counter = Counter()
    for r in rows:
        src = r.get(nested, {}) if nested else r
        if isinstance(src, dict):
            c.update(src.keys())
    return sorted(c)


def fill_rate(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    n = sum(1 for r in rows if r.get(key) not in (None, "", [], {}))
    return round(n / len(rows), 3)


def header(d: Any) -> dict:
    if not isinstance(d, dict):
        return {}
    return {k: v for k, v in d.items() if not isinstance(v, (list, dict)) and k != "filters"}


class Phase0:
    def __init__(self, client: FPClient, season: int | None, week: int | None, burst: int):
        self.c = client
        self.season = season
        self.week = week
        self.burst_n = burst
        self.calls: list[dict] = []
        self.f: dict[str, Any] = {}

    def call(self, path: str, params: dict | None = None, tag: str | None = None) -> FPResponse:
        r = self.c.get(path, params, tag)
        rows = players_of(r.data)
        self.calls.append({"path": path, "params": r.params, "status": r.status, "elapsed_s": r.elapsed_s,
                           "rows": len(rows), "header": header(r.data), "error": r.error,
                           "raw_file": r.raw_file.name if r.raw_file else None, "rate_headers": r.headers})
        return r

    # --------------------------------------------------------------------- #
    def resolve_week(self):
        now = datetime.now(timezone.utc)
        self.season = self.season or (now.year if now.month >= 3 else now.year - 1)
        pl = self.call("nfl/players", tag="players")
        self.f["players"] = {
            "status": pl.status, "count": len(players_of(pl.data)), "header": header(pl.data),
            "fields": key_union(players_of(pl.data)),
        }
        rows = players_of(pl.data)
        self.f["players"]["position_counts"] = dict(Counter(r.get("position_id") for r in rows).most_common())
        self.f["players"]["sample"] = next((r for r in rows if r.get("position_id") == "WR"), rows[0] if rows else None)
        # ECR without week returns the season (draft) ranking; with type=weekly we learn the current week.
        if self.week is None:
            r = self.call(f"nfl/{self.season}/consensus-rankings",
                          {"position": "QB", "scoring": "PPR", "type": "weekly"}, tag="ecr_probe_type_weekly_noweek")
            wk = (r.data or {}).get("week") if isinstance(r.data, dict) else None
            players_week = (pl.data or {}).get("week") if isinstance(pl.data, dict) else None
            api_week = int(wk) if wk and str(wk) != "0" else (int(players_week) if players_week else 1)
            # The API's "current week" stays on the in-progress week through MNF.
            # Target the next week once every kickoff of the API week has started.
            kicks = [int(x["player_game_kickoff_ts"]) for x in players_of(r.data) if x.get("player_game_kickoff_ts")]
            all_started = bool(kicks) and max(kicks) <= now.timestamp()
            self.week = api_week + 1 if all_started else api_week
            self.f["week_resolution"] = {"ecr_type_weekly_noweek_week": wk, "players_endpoint_week": players_week,
                                         "api_week_all_kickoffs_started": all_started, "chosen_week": self.week}

    # --------------------------------------------------------------------- #
    def projections(self):
        path = f"nfl/{self.season}/projections"
        out: dict[str, Any] = {"path": path, "by_position": {}}
        for pos in POSITIONS:
            r = self.call(path, {"position": pos, "week": self.week, "scoring": "PPR"}, tag=f"proj_{pos}_w{self.week}")
            rows = players_of(r.data)
            out["by_position"][pos] = {
                "status": r.status, "rows": len(rows), "header": header(r.data),
                "row_fields": key_union(rows), "stat_fields": key_union(rows, "stats"),
                "sample": rows[0] if rows else None,
                "positions_echo_matches": (header(r.data).get("positions") == pos),
            }
        # Parameter sensitivity.
        variants = {
            "no_scoring": {"position": "QB", "week": self.week},
            "scoring_HALF": {"position": "WR", "week": self.week, "scoring": "HALF"},
            "no_week": {"position": "QB"},
            "week_0": {"position": "QB", "week": 0},
            "no_position": {"week": self.week},
            "position_lower": {"position": "qb", "week": self.week},
            "position_DEF": {"position": "DEF", "week": self.week},
        }
        out["variants"] = {}
        for name, p in variants.items():
            r = self.call(path, p, tag=f"proj_variant_{name}")
            rows = players_of(r.data)
            out["variants"][name] = {"params": p, "status": r.status, "rows": len(rows), "header": header(r.data),
                                     "positions_in_rows": dict(Counter(x.get("position_id") for x in rows))}
        out["aggregate_positions"] = {}
        for pos in AGG_POSITIONS[:3]:
            r = self.call(path, {"position": pos, "week": self.week, "scoring": "PPR"}, tag=f"proj_{pos}_w{self.week}")
            rows = players_of(r.data)
            out["aggregate_positions"][pos] = {"status": r.status, "rows": len(rows), "header": header(r.data),
                                               "positions_in_rows": dict(Counter(x.get("position_id") for x in rows))}
        self.f["projections"] = out

    # --------------------------------------------------------------------- #
    def ecr(self):
        path = f"nfl/{self.season}/consensus-rankings"
        out: dict[str, Any] = {"path": path, "by_position": {}}
        base = {"scoring": "PPR", "week": self.week, "type": "weekly"}
        for pos in POSITIONS:
            r = self.call(path, {**base, "position": pos}, tag=f"ecr_{pos}_w{self.week}")
            rows = players_of(r.data)
            out["by_position"][pos] = {
                "status": r.status, "rows": len(rows), "header": header(r.data), "row_fields": key_union(rows),
                "sample": rows[0] if rows else None,
                "fill": {k: fill_rate(rows, k) for k in key_union(rows)
                         if any(s in k.lower() for s in STD_KEYS + OPP_KEYS + ("tier", "rank"))},
            }
        out["aggregate_positions"] = {}
        for pos in AGG_POSITIONS:
            r = self.call(path, {**base, "position": pos}, tag=f"ecr_{pos}_w{self.week}")
            rows = players_of(r.data)
            out["aggregate_positions"][pos] = {
                "status": r.status, "rows": len(rows), "header": header(r.data), "error": r.error,
                "positions_in_rows": dict(Counter(x.get("player_position_id") for x in rows)),
            }
        variants = {
            "week_only_no_type": {"position": "QB", "scoring": "PPR", "week": self.week},
            "type_weekly_no_week": {"position": "QB", "scoring": "PPR", "type": "weekly"},
            "no_week_no_type": {"position": "QB", "scoring": "PPR"},
            "type_WEEKLY_upper": {"position": "QB", "scoring": "PPR", "week": self.week, "type": "WEEKLY"},
            "scoring_STD": {"position": "RB", "scoring": "STD", "week": self.week, "type": "weekly"},
            "scoring_HALF": {"position": "RB", "scoring": "HALF", "week": self.week, "type": "weekly"},
            "no_scoring": {"position": "RB", "week": self.week, "type": "weekly"},
            "type_ros": {"position": "QB", "scoring": "PPR", "type": "ros"},
            "type_draft": {"position": "QB", "scoring": "PPR", "type": "draft"},
            "type_dynasty": {"position": "QB", "scoring": "PPR", "type": "dynasty"},
            "type_adp": {"position": "ALL", "scoring": "PPR", "type": "adp"},
        }
        out["variants"] = {}
        for name, p in variants.items():
            r = self.call(path, p, tag=f"ecr_variant_{name}")
            rows = players_of(r.data)
            out["variants"][name] = {"params": p, "status": r.status, "rows": len(rows), "header": header(r.data),
                                     "error": r.error}
        self.f["ecr"] = out

    # --------------------------------------------------------------------- #
    def injuries(self):
        r = self.call("nfl/injuries", {"week": self.week}, tag="injuries")
        rows = players_of(r.data)
        fields = key_union(rows)
        status_counts = Counter(x.get("status") for x in rows)
        pop = [x.get("probability_of_playing") for x in rows]
        pop_vals = [v for v in pop if v not in (None, "")]
        by_status: dict[str, Any] = {}
        for s in status_counts:
            vals = [x.get("probability_of_playing") for x in rows if x.get("status") == s]
            nonempty = [float(v) for v in vals if v not in (None, "")]
            by_status[str(s)] = {"n": len(vals), "pop_filled": len(nonempty),
                                 "pop_min": min(nonempty) if nonempty else None,
                                 "pop_max": max(nonempty) if nonempty else None}
        self.f["injuries"] = {
            "status": r.status, "rows": len(rows), "header": header(r.data), "fields": fields,
            "fill": {k: fill_rate(rows, k) for k in fields},
            "status_counts": dict(status_counts), "status_short_counts": dict(Counter(x.get("status_short") for x in rows)),
            "probability_of_playing_filled": f"{len(pop_vals)}/{len(rows)}",
            "probability_of_playing_distinct": sorted({str(v) for v in pop_vals})[:40],
            "by_status": by_status,
            "practice_values": sorted({str(x.get(k)) for x in rows for k in ("practice_1", "practice_2", "practice_3")}),
            "sample": rows[0] if rows else None,
        }
        # Parameter sensitivity: without week the API returns the API-current week's report.
        r2 = self.call("nfl/injuries", tag="injuries_no_week_param")
        rows2 = players_of(r2.data)
        self.f["injuries"]["without_week_param"] = {"status": r2.status, "rows": len(rows2),
                                                    "status_counts": dict(Counter(x.get("status") for x in rows2))}
        self.f["injuries"]["designation_vs_probability"] = [
            {k: x.get(k) for k in ("name", "status", "probability_of_playing", "practice_1", "practice_2", "practice_3")}
            for x in rows if x.get("status") not in ("Questionable",) and x.get("probability_of_playing") not in (None, "")
            and float(x["probability_of_playing"]) > 0.5]

    # --------------------------------------------------------------------- #
    def cross_checks(self):
        raw = self.c.raw_dir
        def load(tag):
            p = raw / f"{tag}.json"
            return players_of(json.loads(p.read_text())["body"]) if p.exists() else []
        players = {x.get("player_id"): x for x in load("players")}
        inj = load("injuries")
        out: dict[str, Any] = {}
        for pos in POSITIONS:
            proj = load(f"proj_{pos}_w{self.week}")
            ecr = load(f"ecr_{pos}_w{self.week}")
            pids = {x.get("fpid") for x in proj}
            eids = {x.get("player_id") for x in ecr}
            out[pos] = {
                "proj_rows": len(proj), "ecr_rows": len(ecr),
                "proj_ids_in_players": sum(1 for i in pids if i in players),
                "ecr_ids_in_players": sum(1 for i in eids if i in players),
                "ecr_ids_in_proj": len(eids & pids),
                "ecr_missing_from_proj": sorted(x.get("player_name") for x in ecr if x.get("player_id") not in pids)[:15],
            }
        out["injury_ids_in_players"] = f"{sum(1 for x in inj if x.get('player_id') in players)}/{len(inj)}"
        # Teams playing this week (from ECR opponent fields) -> byes.
        teams, opp = set(), {}
        for pos in POSITIONS:
            for x in load(f"ecr_{pos}_w{self.week}"):
                if x.get("player_opponent_id"):
                    teams.add(x.get("player_team_id"))
                    opp[x.get("player_team_id")] = x.get("player_opponent")
        out["teams_with_opponent"] = len(teams)
        out["team_opponent_map"] = dict(sorted(opp.items()))
        kick = sorted({x.get("player_game_kickoff_ts") for pos in POSITIONS for x in load(f"ecr_{pos}_w{self.week}")
                       if x.get("player_game_kickoff_ts")})
        out["kickoff_ts_range_utc"] = [datetime.fromtimestamp(int(k), timezone.utc).isoformat() for k in (kick[:1] + kick[-1:])]
        out["distinct_kickoffs"] = len(kick)
        self.f["cross_checks"] = out

    # --------------------------------------------------------------------- #
    def rate_limit(self):
        hdr_keys: Counter = Counter()
        for c in self.calls:
            hdr_keys.update(c["rate_headers"].keys())
        burst = []
        if self.burst_n:
            saved, self.c.min_interval_s, self.c.max_retries = self.c.min_interval_s, 0.0, 0
            saved_dir, self.c.raw_dir = self.c.raw_dir, None
            for i in range(self.burst_n):
                # vary a param to defeat CloudFront caching so the origin is actually hit
                r = self.c.get(f"nfl/{self.season}/consensus-rankings",
                               {"position": "TE", "scoring": "PPR", "week": self.week, "type": "weekly", "_cb": f"{i}-{time.time():.0f}"})
                burst.append({"status": r.status, "s": r.elapsed_s, "x-cache": r.headers.get("X-Cache"),
                              "rl": {k: v for k, v in r.headers.items() if "limit" in k.lower() or "remaining" in k.lower()}})
            self.c.min_interval_s, self.c.max_retries, self.c.raw_dir = saved, 4, saved_dir
            time.sleep(15)  # let the throttle bucket refill
        statuses = Counter(c["status"] for c in self.calls)
        self.f["rate_limit"] = {
            "headers_seen_across_calls": dict(hdr_keys),
            "explicit_rate_limit_headers": sorted(k for k in hdr_keys if "limit" in k.lower() or "remaining" in k.lower()),
            "status_counts_main_run": dict(statuses),
            "burst": {"n": self.burst_n, "statuses": dict(Counter(b["status"] for b in burst)),
                      "max_s": max((b["s"] for b in burst), default=None),
                      "x_cache": dict(Counter(str(b["x-cache"]) for b in burst)),
                      "rl_headers": burst[-1]["rl"] if burst else {}},
        }

    def run(self):
        self.resolve_week()
        self.projections()
        self.ecr()
        self.injuries()
        self.cross_checks()
        self.rate_limit()
        self.f["meta"] = {"season": self.season, "week": self.week, "n_calls": len(self.calls),
                          "run_utc": datetime.now(timezone.utc).isoformat()}
        self.f["calls"] = self.calls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--burst", type=int, default=12)
    a = ap.parse_args(argv)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw = ROOT / "data" / "raw" / f"phase0_{ts}"
    p = Phase0(FPClient.from_env(raw_dir=raw), a.season, a.week, a.burst)
    p.run()
    (raw / "findings.json").write_text(json.dumps(p.f, indent=1, default=str))
    print(f"season={p.season} week={p.week} calls={len(p.calls)}")
    print(f"raw + findings: {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
