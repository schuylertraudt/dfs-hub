"""NFL team futures from BettingPros: make the playoffs, win the division, the conference, the
Super Bowl, plus each team's current record.

    offers GET /v3/offers?sport=NFL&market_id=118:119:120:121&season=S   (4 pages, 10 offers a page)

    118 Super Bowl winner     one offer, a selection per team
    119 conference winner     one offer, a selection per team
    120 division winner       one offer, a selection per team
    121 to make the playoffs  one offer per team (yes / no)

Each fetch is compacted to data/futures/<UTC stamp>.json ({fetched_utc, body: offers}); a build
reuses the newest file when it is younger than playoffs.futures_refresh_h or the BettingPros
budget can't cover a fetch. teams() turns the offers into one row per team of fair
probabilities, made consistent with each other (see its docstring).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .bp_client import BPClient, BPError, Budget, compact_offer
from .config import ROOT

MARKETS = {118: "p_sb", 119: "p_conf", 120: "p_div", 121: "p_make"}
FETCH_CALLS = 4


def implied(cost) -> float:
    c = float(cost)
    return 100.0 / (c + 100.0) if c > 0 else -c / (-c + 100.0)


def power_devig(q) -> np.ndarray:
    """Fair probabilities from implied ones that sum to more than 1: p = q^k with k solving
    sum q^k = 1. Unlike dividing by the sum, this takes more of the margin from long shots,
    whose prices carry most of it (favourite-longshot bias)."""
    from scipy.optimize import brentq
    q = np.clip(np.asarray(q, float), 0.0, 1.0)
    pos = q > 0
    if pos.sum() < 2 or q[pos].sum() <= 0:
        return q / q.sum() if q.sum() > 0 else q
    qq = q[pos]
    f = lambda k: float((qq ** k).sum() - 1.0)
    lo, hi = 0.2, 10.0
    if f(lo) * f(hi) > 0:                 # sum < 1 at k=0.2 or > 1 at k=10: fall back to scaling
        return q / q.sum()
    k = brentq(f, lo, hi)
    out = np.zeros_like(q)
    out[pos] = qq ** k
    return out


def _devig_group(s: pd.Series) -> pd.Series:
    v = s.fillna(0.0).to_numpy(float)
    return pd.Series(power_devig(v), index=s.index) if v.sum() > 0 else s


def _book_probs(sel: dict) -> dict:
    """book id -> implied probability, from a compacted selection (main active lines only).
    Book 0 is BettingPros' own model, not a price, and is skipped."""
    return {b["book"]: implied(b["cost"]) for b in sel.get("books", [])
            if b.get("book") not in (0, None) and b.get("cost") not in (None, 0)}


def compact(offer: dict) -> dict:
    o = compact_offer(offer)
    o["participants"] = [{"id": p.get("id"), "name": p.get("name"),
                          "conference": (p.get("team") or {}).get("conference"),
                          "division": (p.get("team") or {}).get("division"),
                          "record": (p.get("team") or {}).get("record")}
                         for p in offer.get("participants", [])]
    return o


def fetch(client: BPClient, season: int) -> list[dict]:
    offers, page = [], 1
    while True:
        r = client.get("offers", {"sport": "NFL", "market_id": ":".join(map(str, MARKETS)), "season": season,
                                  "page": page})
        if not r.ok or not isinstance(r.data, dict):
            raise BPError(f"bp futures page {page}: {r.error}")
        offers += [compact(o) for o in r.data.get("offers", [])]
        pg = r.data.get("_pagination") or {}
        if page >= int(pg.get("total_pages") or 1) or page >= 10:
            return offers
        page += 1


def latest(fut_dir: Path) -> tuple[Path, float] | None:
    best = None
    for f in sorted(Path(fut_dir).glob("*.json")):
        try:
            ts = datetime.fromisoformat(json.loads(f.read_text())["fetched_utc"]).timestamp()
        except (OSError, ValueError, KeyError):
            continue
        if best is None or ts > best[1]:
            best = (f, ts)
    return best


def refresh(season: int, cfg: dict, market_cfg: dict, data_dir: Path | None = None, clock=None,
            client_fn=None) -> tuple[list[dict], dict]:
    """(offers, info). Fetches when the newest saved futures are older than futures_refresh_h and
    the daily BettingPros budget covers a fetch; otherwise reuses them. Raises BPError when there
    are none to reuse."""
    clock = clock or (lambda: datetime.now(timezone.utc).timestamp())
    now = clock()
    data_dir = Path(data_dir or ROOT / "data")
    fut_dir = data_dir / "futures"
    budget = Budget(data_dir / "bp_calls.json", int(market_cfg.get("bp_daily_limit", 100)),
                    int(market_cfg.get("bp_reserve", 5)), now=clock)
    prev = latest(fut_dir)

    def reuse(reason: str):
        if prev is None:
            raise BPError(f"no team futures saved and none fetched ({reason})")
        body = json.loads(prev[0].read_text())
        return body["body"], {"fetched_utc": body["fetched_utc"], "file": prev[0].name, "reused": reason,
                              "budget": budget.status()}

    if prev is not None and now - prev[1] < float(cfg.get("futures_refresh_h", 6)) * 3600:
        return reuse(f"futures fetched {(now - prev[1]) / 3600:.1f} h ago")
    if budget.remaining() < FETCH_CALLS:
        return reuse(f"daily call budget: {max(budget.remaining(), 0)} calls left")
    try:
        offers = fetch((client_fn or BPClient.from_env)(budget=budget), season)
    except BPError as e:
        return reuse(f"fetch failed: {e}")
    stamp = datetime.fromtimestamp(now, timezone.utc)
    fut_dir.mkdir(parents=True, exist_ok=True)
    name = f"{stamp:%Y%m%dT%H%M%SZ}.json"
    (fut_dir / name).write_text(json.dumps({"fetched_utc": stamp.isoformat(), "body": offers}))
    return offers, {"fetched_utc": stamp.isoformat(), "file": name, "reused": None, "budget": budget.status()}


def load_file(data_dir: Path, name: str) -> list[dict] | None:
    f = Path(data_dir) / "futures" / Path(name).name
    try:
        return json.loads(f.read_text())["body"]
    except (OSError, ValueError, KeyError):
        return None


def teams(offers: list[dict], games_per_season: int = 17) -> pd.DataFrame:
    """One row per team: conference, division, W/L/T, games left, and fair probabilities p_make,
    p_div, p_conf, p_sb, plus `source` notes.

    Per market: each book's implied probability, the median over books, then de-vigged with
    power_devig: the Super Bowl over all teams, conference within each conference, division
    within each division (sum 1); make-playoffs per team from each book's yes / no pair
    (power_devig on the two sides), median over books.
    Consistency, in order:
      * a team with no Super Bowl and no conference price is out (all 0): books drop
        eliminated teams, and a lone stale make-playoffs price is not trusted;
      * a team priced to win its conference but without a make-playoffs price has clinched (1);
      * a division without prices: the team with the most projected wins (W + T/2 + half the
        games left) takes it, ties split;
      * p_div, p_conf <= p_make; then the wild-card mass (p_make - p_div) is rescaled within each
        conference to 3 teams (7 playoff teams, 4 division winners), capped at 1 - p_div.
    """
    rows: dict = {}
    raw: dict = {}
    for o in offers:
        for p in o.get("participants", []):
            if p.get("id") and p.get("conference"):
                rec = p.get("record") or {}
                rows.setdefault(p["id"], {"team": p["id"], "name": p.get("name"), "conference": p["conference"],
                                          "division": f"{p['conference']} {p['division']}",
                                          "W": int(rec.get("W") or 0), "L": int(rec.get("L") or 0),
                                          "T": int(rec.get("T") or 0)})
        m = o.get("market_id")
        if m in (118, 119, 120):
            for s in o.get("selections", []):
                bp = _book_probs(s)
                if s.get("participant") and bp:
                    raw.setdefault(m, {})[s["participant"]] = float(np.median(list(bp.values())))
        elif m == 121 and o.get("participants"):
            t = o["participants"][0]["id"]
            side = {s.get("selection"): _book_probs(s) for s in o.get("selections", [])}
            y, n = side.get("yes", {}), side.get("no", {})
            both = [float(power_devig([y[b], n[b]])[0]) for b in y if b in n]
            if both:
                raw.setdefault(121, {})[t] = float(np.median(both))
            elif y:
                raw.setdefault(121, {})[t] = float(np.median(list(y.values()))) * 0.95
    df = pd.DataFrame(list(rows.values())).set_index("team").sort_index()
    df["games_left"] = (games_per_season - df["W"] - df["L"] - df["T"]).clip(lower=0)
    df["proj_wins"] = df["W"] + 0.5 * df["T"] + 0.5 * df["games_left"]
    for m, col in MARKETS.items():
        df[col] = pd.Series(raw.get(m, {}), dtype=float).reindex(df.index)
    df["source"] = ""
    df["p_sb"] = _devig_group(df["p_sb"]).where(df["p_sb"].notna())
    df["p_conf"] = df.groupby("conference", group_keys=False)["p_conf"].apply(_devig_group).where(df["p_conf"].notna())
    out = df["p_sb"].isna() & df["p_conf"].isna()
    df.loc[out, ["p_make", "p_div", "p_conf", "p_sb"]] = 0.0
    df.loc[out, "source"] = "eliminated (no futures)"
    clinched = df["p_make"].isna() & (df["p_conf"] > 0)
    df.loc[clinched, "p_make"] = 1.0
    df.loc[clinched, "source"] = "clinched (no make-playoffs price)"
    df[["p_sb", "p_conf"]] = df[["p_sb", "p_conf"]].fillna(0.0)
    df["p_make"] = df["p_make"].fillna(0.0)
    for _, g in df.groupby("division"):
        p = g["p_div"]
        if p.notna().any() and p.sum() > 0:
            df.loc[g.index, "p_div"] = _devig_group(p).to_numpy()
        else:
            alive = g[df.loc[g.index, "p_make"] > 0]
            best = alive["proj_wins"].max() if len(alive) else None
            top = alive.index[alive["proj_wins"] == best] if best is not None else g.index
            df.loc[g.index, "p_div"] = 0.0
            df.loc[top, "p_div"] = 1.0 / len(top)
            df.loc[g.index, "source"] = df.loc[g.index, "source"].where(
                df.loc[g.index, "source"] != "", "division: no prices, most projected wins")
    df["p_make"] = np.maximum(df["p_make"], np.maximum(df["p_div"], df["p_conf"]))
    for _, g in df.groupby("conference"):
        wc = (g["p_make"] - g["p_div"]).clip(lower=0)
        cap = 1.0 - g["p_div"]
        for _ in range(20):       # scale to 3 wild cards, respecting the caps
            s = wc.sum()
            if s <= 0 or abs(s - 3.0) < 1e-9:
                break
            free = wc < cap - 1e-12
            fixed = wc[~free].sum()
            if wc[free].sum() <= 0:
                break
            wc = wc.where(~free, wc * (3.0 - fixed) / wc[free].sum()).clip(upper=cap)
        df.loc[g.index, "p_make"] = (g["p_div"] + wc).clip(upper=1.0)
    df["p_wc"] = (df["p_make"] - df["p_div"]).clip(lower=0)
    return df
