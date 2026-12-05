"""Phase 1: endpoint verification.

Hits every external data source the project depends on, from the machine it
runs on, and reports: HTTP status, latency, payload shape, rate-limit headers,
and short-burst behaviour. Run it on the production VPS: datacenter-IP
blocking (stats.nba.com in particular) is a property of the egress IP.

    python -m core.verify_endpoints            # full run
    python -m core.verify_endpoints --no-burst # skip burst/rate-limit probing
    python -m core.verify_endpoints --json-only

Never consumes Odds API credits (only /v4/sports, which is free) and never
touches logged-in DraftKings endpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/New_York")

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
NBA_STATS_HEADERS = {
    "User-Agent": BROWSER_UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}
RATE_HEADER_RE = re.compile(r"rate|limit|remaining|retry|x-requests|quota|cache-control|age|x-cache|cf-ray|server", re.I)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def shape(obj: Any, depth: int = 0, max_depth: int = 3, max_keys: int = 14) -> Any:
    """Compact structural description of a JSON value."""
    if isinstance(obj, dict):
        if depth >= max_depth:
            return f"dict[{len(obj)} keys]"
        keys = list(obj.keys())
        out = {k: shape(obj[k], depth + 1, max_depth, max_keys) for k in keys[:max_keys]}
        if len(keys) > max_keys:
            out["..."] = f"+{len(keys) - max_keys} keys"
        return out
    if isinstance(obj, list):
        if not obj:
            return "list[0]"
        if depth >= max_depth:
            return f"list[{len(obj)}]"
        return {f"list[{len(obj)}] of": shape(obj[0], depth + 1, max_depth, max_keys)}
    if isinstance(obj, str):
        return "str" if len(obj) > 40 else f"str:{obj!r}"
    return type(obj).__name__


def find_keys(obj: Any, pattern: re.Pattern, path: str = "", hits: set | None = None, limit: int = 40) -> set:
    """Collect key paths matching pattern (lists collapsed to [])."""
    hits = set() if hits is None else hits
    if len(hits) >= limit:
        return hits
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if pattern.search(str(k)):
                hits.add(p)
            find_keys(v, pattern, p, hits, limit)
    elif isinstance(obj, list):
        for v in obj[:25]:
            find_keys(v, pattern, path + "[]", hits, limit)
    return hits


@dataclass
class Result:
    group: str
    name: str
    url: str
    ok: bool = False
    required: bool = True
    status: int | None = None
    error_kind: str | None = None  # proxy_blocked | timeout | connection | http | parse | skipped
    error: str | None = None
    elapsed_s: float | None = None
    bytes: int | None = None
    content_type: str | None = None
    rate_headers: dict = field(default_factory=dict)
    shape: Any = None
    notes: list = field(default_factory=list)
    burst: dict | None = None


class Verifier:
    def __init__(self, timeout: float, burst: bool, burst_n: int):
        self.timeout = timeout
        self.burst_enabled = burst
        self.burst_n = burst_n
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": BROWSER_UA, "Accept": "application/json, */*"})
        self.results: list[Result] = []
        self.ctx: dict[str, Any] = {}

    # ---- core request -------------------------------------------------------
    def fetch(self, r: Result, *, headers: dict | None = None, params: dict | None = None,
              method: str = "GET", want: str = "json", timeout: float | None = None):
        t0 = time.monotonic()
        try:
            resp = self.s.request(method, r.url, headers=headers, params=params,
                                  timeout=timeout or self.timeout, allow_redirects=True)
        except requests.exceptions.ProxyError as e:
            r.elapsed_s = round(time.monotonic() - t0, 3)
            r.error_kind, r.error = "proxy_blocked", _short(e)
            return None
        except requests.exceptions.Timeout as e:
            r.elapsed_s = round(time.monotonic() - t0, 3)
            r.error_kind, r.error = "timeout", _short(e)
            return None
        except requests.exceptions.RequestException as e:
            r.elapsed_s = round(time.monotonic() - t0, 3)
            r.error_kind, r.error = "connection", _short(e)
            return None
        r.elapsed_s = round(time.monotonic() - t0, 3)
        r.status = resp.status_code
        r.bytes = len(resp.content)
        r.content_type = resp.headers.get("content-type")
        r.rate_headers = {k: v for k, v in resp.headers.items() if RATE_HEADER_RE.search(k)}
        if resp.url != r.url and resp.history:
            r.notes.append(f"redirected -> {resp.url}")
        if not resp.ok:
            r.error_kind, r.error = "http", resp.text[:200].replace("\n", " ")
            return None
        if want == "json":
            try:
                data = resp.json()
            except ValueError:
                r.error_kind, r.error = "parse", f"non-JSON body: {resp.text[:120]!r}"
                return None
            r.shape = shape(data)
            r.ok = True
            return data
        r.ok = True
        return resp

    def add(self, r: Result) -> Result:
        self.results.append(r)
        return r

    def burst(self, r: Result, *, headers: dict | None = None, params: dict | None = None):
        """Fire N back-to-back requests; record status codes and latency drift."""
        if not (self.burst_enabled and r.ok):
            return
        codes, lat = [], []
        for _ in range(self.burst_n):
            t0 = time.monotonic()
            try:
                resp = self.s.get(r.url, headers=headers, params=params, timeout=self.timeout)
                codes.append(resp.status_code)
            except requests.exceptions.Timeout:
                codes.append("timeout")
            except requests.exceptions.RequestException as e:
                codes.append(type(e).__name__)
            lat.append(round(time.monotonic() - t0, 3))
        r.burst = {"n": self.burst_n, "codes": codes, "latency_s": lat,
                   "throttled": any(c in (403, 429, 503, "timeout") for c in codes)}

    # ---- checks ------------------------------------------------------------
    def egress_ip(self):
        r = self.add(Result("meta", "egress IP", "https://api.ipify.org", required=False))
        resp = self.fetch(r, params={"format": "json"})
        if resp:
            self.ctx["ip"] = resp.get("ip")
            r.notes.append(f"ip={resp.get('ip')}")
            r2 = self.add(Result("meta", "egress ASN/org", f"https://ipinfo.io/{resp.get('ip')}/json", required=False))
            info = self.fetch(r2)
            if info:
                r2.notes.append(f"org={info.get('org')} city={info.get('city')} country={info.get('country')}")

    def nba_stats(self):
        now = datetime.now(ET)
        season = nba_season(now)
        base = "https://stats.nba.com/stats"
        checks = [
            ("scoreboardv2", {"GameDate": now.strftime("%Y-%m-%d"), "LeagueID": "00", "DayOffset": "0"}),
            ("leaguegamelog", {"Counter": "1000", "Direction": "DESC", "LeagueID": "00",
                               "PlayerOrTeam": "P", "Season": season, "SeasonType": "Regular Season",
                               "Sorter": "DATE"}),
            ("commonallplayers", {"IsOnlyCurrentSeason": "1", "LeagueID": "00", "Season": season}),
        ]
        for ep, params in checks:
            r = self.add(Result("nba", f"stats.nba.com {ep}", f"{base}/{ep}"))
            data = self.fetch(r, headers=NBA_STATS_HEADERS, params=params, timeout=max(self.timeout, 30))
            if data:
                rs = data.get("resultSets") or data.get("resultSet") or []
                rs = rs if isinstance(rs, list) else [rs]
                r.notes.append("resultSets: " + ", ".join(f"{x.get('name')}({len(x.get('rowSet', []))} rows)" for x in rs))
            if r.error_kind == "timeout":
                r.notes.append("timeout is the classic stats.nba.com datacenter-IP block signature")
        first = next(x for x in self.results if x.name.startswith("stats.nba.com"))
        self.burst(first, headers=NBA_STATS_HEADERS,
                   params={"GameDate": now.strftime("%Y-%m-%d"), "LeagueID": "00", "DayOffset": "0"})
        try:
            import nba_api  # noqa: F401
            self.ctx["nba_api_installed"] = True
        except ImportError:
            self.ctx["nba_api_installed"] = False

    def nba_cdn(self):
        for name, url in [
            ("cdn.nba.com live scoreboard", "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"),
            ("cdn.nba.com season schedule", "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"),
        ]:
            r = self.add(Result("nba", name, url, required=False))
            data = self.fetch(r)
            if data and "scoreboard" in data:
                games = data["scoreboard"].get("games", [])
                r.notes.append(f"{len(games)} games today; gameDate={data['scoreboard'].get('gameDate')}")
                if games:
                    self.ctx["nba_cdn_game_id"] = games[0].get("gameId")
            if r.name.endswith("scoreboard"):
                self.burst(r)
        gid = self.ctx.get("nba_cdn_game_id")
        if gid:
            r = self.add(Result("nba", "cdn.nba.com boxscore",
                                f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{gid}.json", required=False))
            self.fetch(r)
            if r.status == 403:
                r.notes.append("403 before tipoff is normal for live boxscore")

    def espn(self, sport: str, league: str, group: str):
        today = datetime.now(ET).strftime("%Y%m%d")
        sb = self.add(Result(group, f"ESPN {league} scoreboard",
                             f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/scoreboard"))
        data = self.fetch(sb, params={"dates": today} if league == "nba" else None)
        if data:
            events = data.get("events", [])
            with_odds = 0
            for ev in events:
                comp = (ev.get("competitions") or [{}])[0]
                if comp.get("odds"):
                    with_odds += 1
            sb.notes.append(f"{len(events)} events, {with_odds} with odds block")
            if events:
                comp = events[0]["competitions"][0]
                odds = (comp.get("odds") or [{}])[0]
                sb.notes.append(f"sample odds keys: {sorted(odds.keys())[:12]}")
                sb.notes.append(f"sample spread/overUnder: {odds.get('details')!r} / {odds.get('overUnder')!r}")
                self.ctx[f"{league}_event"] = events[0]["id"]
                comps = comp.get("competitors", [])
                if comps:
                    self.ctx[f"{league}_team"] = comps[0]["team"]["id"]
            self.ctx[f"{league}_week"] = (data.get("week") or {}).get("number")
            self.ctx[f"{league}_season"] = (data.get("season") or {}).get("year")
        self.burst(sb, params={"dates": today} if league == "nba" else None)

        inj = self.add(Result(group, f"ESPN {league} injuries",
                              f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/injuries"))
        d = self.fetch(inj)
        if d:
            teams = d.get("injuries", [])
            n = sum(len(t.get("injuries", [])) for t in teams)
            inj.notes.append(f"{len(teams)} teams, {n} injury rows")
            for t in teams:
                for i in t.get("injuries", []):
                    inj.notes.append(f"sample row keys: {sorted(i.keys())}")
                    inj.notes.append(f"sample status/type: {i.get('status')!r} / {(i.get('type') or {}).get('description')!r}")
                    ath = i.get("athlete") or {}
                    if ath.get("links") or ath.get("id"):
                        self.ctx.setdefault(f"{league}_athlete", _athlete_id(ath))
                    break
                else:
                    continue
                break

        ev = self.ctx.get(f"{league}_event")
        if ev:
            r = self.add(Result(group, f"ESPN {league} summary/boxscore",
                                f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/summary"))
            d = self.fetch(r, params={"event": ev})
            if d:
                r.notes.append(f"top keys: {sorted(d.keys())}")
                if "injuries" in d:
                    r.notes.append("summary includes per-game injuries block")

        team = self.ctx.get(f"{league}_team")
        if team:
            r = self.add(Result(group, f"ESPN {league} team roster",
                                f"https://site.api.espn.com/apis/site/v2/sports/{sport}/{league}/teams/{team}/roster",
                                required=False))
            d = self.fetch(r)
            if d and not self.ctx.get(f"{league}_athlete"):
                ath = d.get("athletes") or []
                first = ath[0] if ath else None
                if first and "items" in first:
                    first = first["items"][0]
                if first:
                    self.ctx[f"{league}_athlete"] = first.get("id")

        aid = self.ctx.get(f"{league}_athlete")
        if aid:
            r = self.add(Result(group, f"ESPN {league} athlete gamelog",
                                f"https://site.web.api.espn.com/apis/common/v3/sports/{sport}/{league}/athletes/{aid}/gamelog"))
            d = self.fetch(r)
            if d:
                r.notes.append(f"labels: {d.get('labels')}")

    def nba_injury_report(self):
        """Discover current official injury report PDF URL pattern."""
        now = datetime.now(ET)
        season = nba_season(now)
        page = f"https://official.nba.com/nba-injury-report-{season}-season/"
        r = self.add(Result("nba", "official.nba.com injury report index", page))
        resp = self.fetch(r, want="text")
        links: list[str] = []
        if resp is not None:
            links = sorted(set(re.findall(r'https?://[^"\'\s>]+Injury-Report_[^"\'\s>]+\.pdf', resp.text)))
            r.notes.append(f"{len(links)} PDF links on page")
            if links:
                r.notes.append(f"latest link: {links[-1]}")
                r.notes.append(f"pattern: {_pattern_of(links[-1])}")
        pdf_url = links[-1] if links else None
        if not pdf_url and r.error_kind != "proxy_blocked":
            pdf_url = self._probe_injury_pdf(now)
        pr = self.add(Result("nba", "NBA injury report PDF + pdfplumber parse", pdf_url or "(not found)"))
        if not pdf_url:
            pr.error_kind = "skipped" if r.error_kind == "proxy_blocked" else "http"
            pr.error = "no PDF URL discovered"
            return
        resp = self.fetch(pr, want="bytes")
        if resp is None:
            return
        try:
            import io
            import pdfplumber
            with pdfplumber.open(io.BytesIO(resp.content)) as pdf:
                pr.notes.append(f"{len(pdf.pages)} pages")
                txt = pdf.pages[0].extract_text() or ""
                pr.notes.append("page1 head: " + " | ".join(txt.splitlines()[:4]))
                tbl = pdf.pages[0].extract_table()
                if tbl:
                    pr.notes.append(f"page1 table: {len(tbl)} rows x {len(tbl[0])} cols; header={tbl[0]}")
        except ImportError:
            pr.notes.append("pdfplumber not installed; download verified only")
        except Exception as e:  # parse problems are findings, not crashes
            pr.ok = False
            pr.error_kind, pr.error = "parse", _short(e)

    def _probe_injury_pdf(self, now: datetime) -> str | None:
        base = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
        for back in range(0, 36):
            ts = now - timedelta(hours=back)
            d = ts.strftime("%Y-%m-%d")
            h12 = ts.strftime("%I")
            ampm = ts.strftime("%p")
            cands = [f"{h12}_{m:02d}{ampm}" for m in (45, 30, 15, 0)] + [f"{h12}{ampm}"]
            for t in cands:
                url = base.format(d=d, t=t)
                try:
                    resp = self.s.head(url, timeout=10)
                except requests.exceptions.RequestException:
                    return None
                if resp.status_code == 200:
                    return url
        return None

    def sleeper(self):
        r = self.add(Result("nfl", "Sleeper NFL state", "https://api.sleeper.app/v1/state/nfl"))
        st = self.fetch(r)
        season = week = None
        if st:
            season, week = st.get("season"), st.get("week")
            r.notes.append(f"season={season} week={week} season_type={st.get('season_type')}")
        season = season or self.ctx.get("nfl_season") or datetime.now(ET).year
        week = week or self.ctx.get("nfl_week") or 1
        self.ctx["nfl_season"], self.ctx["nfl_week"] = season, week
        self.burst(r)

        params = [("season_type", "regular")] + [("position[]", p) for p in ("QB", "RB", "WR", "TE", "K", "DEF")]
        for host in ("api.sleeper.com", "api.sleeper.app"):
            pr = self.add(Result("nfl", f"Sleeper projections ({host})",
                                 f"https://{host}/projections/nfl/{season}/{week}", required=False))
            d = self.fetch(pr, params=params)
            if d:
                pr.notes.append(f"{len(d)} rows")
                if d and isinstance(d, list):
                    stats = d[0].get("stats") or {}
                    pr.notes.append(f"sample stat keys: {sorted(stats.keys())[:25]}")
        if not any(x.ok for x in self.results if x.name.startswith("Sleeper projections")):
            for x in self.results:
                if x.name.startswith("Sleeper projections"):
                    x.required = True  # at least one must work

        r = self.add(Result("nfl", "Sleeper player DB", "https://api.sleeper.app/v1/players/nfl"))
        d = self.fetch(r, timeout=60)
        if d:
            sample = next(iter(d.values()))
            r.notes.append(f"{len(d)} players; id-map keys present: "
                           f"{[k for k in ('espn_id', 'sportradar_id', 'yahoo_id', 'fantasy_data_id', 'gsis_id') if k in sample]}")
            r.shape = {"<player_id>": shape(sample, max_depth=1)}

    def fantasypros(self):
        key = os.environ.get("FANTASYPROS_API_KEY")
        season, week = self.ctx.get("nfl_season"), self.ctx.get("nfl_week")
        url = f"https://api.fantasypros.com/public/v2/json/nfl/{season}/projections"
        r = self.add(Result("nfl", "FantasyPros projections", url))
        if not key:
            r.error_kind, r.error = "skipped", "FANTASYPROS_API_KEY not set (.env)"
            return
        d = self.fetch(r, headers={"x-api-key": key}, params={"position": "QB", "week": week, "scoring": "PPR"})
        if d:
            players = d.get("players", [])
            r.notes.append(f"{len(players)} QB rows")
            if players:
                r.notes.append(f"sample stat keys: {sorted((players[0].get('stats') or {}).keys())[:20]}")

    def open_meteo(self):
        r = self.add(Result("nfl", "Open-Meteo forecast", "https://api.open-meteo.com/v1/forecast"))
        d = self.fetch(r, params={"latitude": 44.5013, "longitude": -88.0622,  # Lambeau Field
                                  "hourly": "temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m",
                                  "wind_speed_unit": "mph", "precipitation_unit": "inch",
                                  "timezone": "America/New_York", "forecast_days": 7})
        if d:
            r.notes.append(f"{len(d.get('hourly', {}).get('time', []))} hourly points")
        self.burst(r, params={"latitude": 44.5, "longitude": -88.06, "hourly": "wind_speed_10m"})

    def odds_api(self):
        key = os.environ.get("ODDS_API_KEY")
        r = self.add(Result("optional", "The Odds API /v4/sports (0 credits)",
                            "https://api.the-odds-api.com/v4/sports", required=False))
        if not key:
            r.error_kind, r.error = "skipped", "ODDS_API_KEY not set (optional)"
            return
        d = self.fetch(r, params={"apiKey": key})
        if d:
            keys = {x.get("key") for x in d}
            r.notes.append(f"nba listed={'basketball_nba' in keys} nfl listed={'americanfootball_nfl' in keys}")
            r.notes.append("credits: remaining=%s used=%s last=%s" % (
                r.rate_headers.get("x-requests-remaining"), r.rate_headers.get("x-requests-used"),
                r.rate_headers.get("x-requests-last")))

    def draftkings(self):
        draft_re = re.compile(r"snake|draft|battle ?royale|best ?ball", re.I)
        for sport in ("NBA", "NFL"):
            r = self.add(Result("dk", f"DK lobby getcontests {sport}",
                                "https://www.draftkings.com/lobby/getcontests"))
            d = self.fetch(r, params={"sport": sport})
            if not d:
                continue
            gts = d.get("GameTypes", []) or []
            dgs = d.get("DraftGroups", []) or []
            contests = d.get("Contests", []) or []
            r.notes.append(f"{len(contests)} contests, {len(dgs)} draft groups, {len(gts)} game types")
            r.notes.append("game types: " + "; ".join(f"{g.get('GameTypeId')}={g.get('Name')}" for g in gts[:25]))
            draft_gt = {g.get("GameTypeId") for g in gts if draft_re.search(f"{g.get('Name')} {g.get('Description')}")}
            draft_contests = [c for c in contests if draft_re.search(str(c.get("n", "")))]
            r.notes.append(f"draft-format game types: {sorted(draft_gt)}; draft-format contests by name: {len(draft_contests)}")
            for c in draft_contests[:5]:
                r.notes.append(f"  contest: {c.get('n')!r} dg={c.get('dg')} gameType={c.get('gameType')} "
                               f"m={c.get('m')} entries={c.get('nt')}")
            dg_id = None
            cands = [g for g in dgs if g.get("GameTypeId") in draft_gt]
            if cands:
                dg_id = cands[0].get("DraftGroupId")
            elif draft_contests:
                dg_id = draft_contests[0].get("dg")
            elif dgs:
                dg_id = dgs[0].get("DraftGroupId")
                r.notes.append("no draft-format group found; probing first classic draft group for schema")
            if not dg_id:
                continue
            dr = self.add(Result("dk", f"DK draftables {sport} (dg {dg_id})",
                                 f"https://api.draftkings.com/draftgroups/v1/draftgroups/{dg_id}/draftables"))
            dd = self.fetch(dr)
            if dd:
                players = dd.get("draftables", [])
                dr.notes.append(f"{len(players)} draftables")
                rank_keys = find_keys(dd, re.compile(r"rank|adp|order|projection|fppg", re.I))
                dr.notes.append(f"rank/ADP-like keys: {sorted(rank_keys)}")
                if players:
                    attrs = players[0].get("draftStatAttributes") or []
                    dr.notes.append(f"draftStatAttributes sample: {attrs[:6]}")
            gr = self.add(Result("dk", f"DK draft group detail {sport}",
                                 f"https://api.draftkings.com/draftgroups/v1/{dg_id}", required=False))
            gd = self.fetch(gr)
            if gd:
                gr.notes.append(f"rank/ADP-like keys: {sorted(find_keys(gd, re.compile(r'rank|adp|snake|draft', re.I)))[:20]}")

    # ---- run ----------------------------------------------------------------
    def run(self):
        steps: list[Callable] = [
            self.egress_ip, self.nba_stats, self.nba_cdn,
            lambda: self.espn("basketball", "nba", "nba"), self.nba_injury_report,
            lambda: self.espn("football", "nfl", "nfl"), self.sleeper, self.fantasypros,
            self.open_meteo, self.odds_api, self.draftkings,
        ]
        for step in steps:
            try:
                step()
            except Exception as e:  # a bug in one probe must not hide the rest
                self.add(Result("internal", getattr(step, "__name__", "step"), "", error_kind="parse",
                                error=f"verifier exception: {_short(e)}"))


# --------------------------------------------------------------------------- #

def nba_season(now: datetime) -> str:
    y = now.year if now.month >= 9 else now.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def _short(e: BaseException, n: int = 220) -> str:
    s = f"{type(e).__name__}: {e}"
    return s if len(s) <= n else s[:n] + "..."


def _athlete_id(ath: dict):
    if ath.get("id"):
        return ath["id"]
    for l in ath.get("links", []):
        m = re.search(r"/id/(\d+)", l.get("href", ""))
        if m:
            return m.group(1)
    return None


def _pattern_of(url: str) -> str:
    url = re.sub(r"_(\d{2})(_\d{2})?(AM|PM)", lambda m: "_{hh}" + ("_{mm}" if m.group(2) else "") + "{AMPM}", url)
    return re.sub(r"\d{4}-\d{2}-\d{2}", "{YYYY-MM-DD}", url)


def report(results: list[Result], ctx: dict) -> str:
    lines = []
    w = max(len(r.name) for r in results) + 2
    lines.append(f"{'GROUP':9}{'ENDPOINT':{w}}{'RESULT':22}{'HTTP':6}{'SEC':>7}{'BYTES':>10}")
    lines.append("-" * (9 + w + 22 + 6 + 17))
    for r in results:
        res = "OK" if r.ok else (r.error_kind or "FAIL")
        if not r.ok and not r.required and r.error_kind != "skipped":
            res += " (opt)"
        lines.append(f"{r.group:9}{r.name:{w}}{res:22}{str(r.status or '-'):6}"
                     f"{(r.elapsed_s if r.elapsed_s is not None else '-'):>7}{str(r.bytes or '-'):>10}")
    lines.append("")
    for r in results:
        detail = []
        if r.error and not r.ok:
            detail.append(f"error: {r.error}")
        detail += r.notes
        if r.rate_headers:
            detail.append("headers: " + ", ".join(f"{k}={v}" for k, v in r.rate_headers.items()))
        if r.burst:
            b = r.burst
            detail.append(f"burst x{b['n']}: codes={b['codes']} latency={b['latency_s']} throttled={b['throttled']}")
        if detail:
            lines.append(f"[{r.name}] {r.url}")
            lines += [f"    {d}" for d in detail]
    nba = [r for r in results if r.name.startswith("stats.nba.com")]
    lines.append("")
    if all(r.ok for r in nba):
        verdict = "REACHABLE"
    elif any(r.error_kind == "proxy_blocked" for r in nba):
        verdict = "UNKNOWN - blocked by local egress proxy before reaching NBA"
    elif any(r.error_kind == "timeout" for r in nba):
        verdict = "BLOCKED (timeouts: datacenter-IP block) -> use ESPN fallback"
    else:
        verdict = "BLOCKED/ERROR -> use ESPN fallback"
    lines.append(f"stats.nba.com from {ctx.get('ip', 'unknown IP')}: {verdict}")
    lines.append(f"nba_api installed: {ctx.get('nba_api_installed')}")
    req_fail = [r.name for r in results if r.required and not r.ok and r.error_kind != "skipped"]
    lines.append(f"required failures: {len(req_fail)}" + (f" -> {req_fail}" if req_fail else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=15)
    ap.add_argument("--no-burst", action="store_true")
    ap.add_argument("--burst-n", type=int, default=6)
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "verify")
    a = ap.parse_args(argv)

    load_dotenv(ROOT / ".env")
    v = Verifier(a.timeout, not a.no_burst, a.burst_n)
    started = datetime.now(ET)
    v.run()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"endpoints_{started.strftime('%Y%m%dT%H%M%S')}.json"
    payload = {"started_et": started.isoformat(), "context": v.ctx,
               "results": [asdict(r) for r in v.results]}
    out.write_text(json.dumps(payload, indent=2, default=str))
    if a.json_only:
        print(json.dumps(payload, indent=2, default=str))
    else:
        print(report(v.results, v.ctx))
        print(f"\nfull JSON: {out}")
    return 1 if any(r.required and not r.ok and r.error_kind != "skipped" for r in v.results) else 0


if __name__ == "__main__":
    sys.exit(main())
