"""Slates: which games a contest covers, from kickoff times in the ECR payload.

    main   - Sunday games kicking off 12:00-16:59 ET (DK's main-slate convention)
    sunday - every Sunday game
    primetime - night games kicking off 19:00 ET or later (TNF, SNF, MNF)
    friday / saturday - every game on that day (holiday and late-season weeks); built only in
                weeks that have one, without a warning otherwise
    full   - every game of the week
    game   - one slate per game (single-game / showdown)
    playoffs - the NFL playoffs (playoff best ball; built by ranker.playoffs, not here)

A slate locks at its first kickoff; builds after lock must not publish it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
SLATES = {"main", "primetime", "sunday", "friday", "saturday", "full", "game", "playoffs"}
LABELS = {"main": "Main", "primetime": "Primetime", "sunday": "Sunday", "friday": "Friday", "saturday": "Saturday",
          "full": "Full week", "playoffs": "Playoffs"}
OPTIONAL = {"friday", "saturday"}      # most weeks have no such games: skip quietly


@dataclass
class Slate:
    id: str
    label: str
    teams: frozenset
    first_kickoff_ts: int
    last_kickoff_ts: int

    @property
    def lock_ts(self) -> int:
        return self.first_kickoff_ts

    def locked(self, now_ts: float) -> bool:
        return now_ts >= self.lock_ts


def _et(ts) -> datetime:
    return datetime.fromtimestamp(int(ts), ET)


def _in(kind: str, ts) -> bool:
    t = _et(ts)
    if kind == "full":
        return True
    if kind == "sunday":
        return t.weekday() == 6
    if kind == "friday":
        return t.weekday() == 4
    if kind == "saturday":
        return t.weekday() == 5
    if kind == "main":
        return t.weekday() == 6 and 12 <= t.hour < 17
    if kind == "primetime":
        return t.hour >= 19
    raise ValueError(kind)


def build_slates(games: list[dict], kinds) -> tuple[list[Slate], list[str]]:
    """games: normalize meta['games'] records {team, opp, home, kickoff_ts}."""
    g = pd.DataFrame(games).dropna(subset=["kickoff_ts"])
    out, warnings = [], []
    for kind in kinds:
        if kind == "playoffs":
            continue
        if kind == "game":
            seen = set()
            for _, r in g.sort_values("kickoff_ts").iterrows():
                pair = frozenset({r["team"], r["opp"]})
                if pair in seen:
                    continue
                seen.add(pair)
                home = r["team"] if r["home"] else r["opp"]
                away = r["opp"] if r["home"] else r["team"]
                out.append(Slate(f"{away}-{home}", f"{away} @ {home} {_et(r['kickoff_ts']):%a %-I:%M%p}",
                                 pair, int(r["kickoff_ts"]), int(r["kickoff_ts"])))
            continue
        sel = g[g["kickoff_ts"].map(lambda ts: _in(kind, ts))]
        if sel.empty:
            if kind not in OPTIONAL:
                warnings.append(f"slate {kind}: no games")
            continue
        n = len(sel) // 2
        out.append(Slate(kind, f"{LABELS[kind]} ({n} games)", frozenset(sel["team"]),
                         int(sel["kickoff_ts"].min()), int(sel["kickoff_ts"].max())))
    return out, warnings


def slate_players(table: pd.DataFrame, slate: Slate) -> pd.DataFrame:
    return table[table["team"].isin(slate.teams)]
