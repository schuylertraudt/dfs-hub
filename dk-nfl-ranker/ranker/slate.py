"""Slates: which games a contest covers, from kickoff times in the ECR payload.

    main   - Sunday games kicking off 12:00-16:59 ET (DK's main-slate convention)
    sunday - every Sunday game
    full   - every game of the week
    game   - one slate per game (single-game / showdown)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

ET = ZoneInfo("America/New_York")
SLATES = {"main", "sunday", "full", "game"}


@dataclass
class Slate:
    id: str
    label: str
    teams: frozenset
    first_kickoff_ts: int
    last_kickoff_ts: int


def _et(ts) -> datetime:
    return datetime.fromtimestamp(int(ts), ET)


def _in(kind: str, ts) -> bool:
    t = _et(ts)
    if kind == "full":
        return True
    if kind == "sunday":
        return t.weekday() == 6
    if kind == "main":
        return t.weekday() == 6 and 12 <= t.hour < 17
    raise ValueError(kind)


def build_slates(games: list[dict], kinds) -> tuple[list[Slate], list[str]]:
    """games: normalize meta['games'] records {team, opp, home, kickoff_ts}."""
    g = pd.DataFrame(games).dropna(subset=["kickoff_ts"])
    out, warnings = [], []
    for kind in kinds:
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
            warnings.append(f"slate {kind}: no games")
            continue
        n = len(sel) // 2
        out.append(Slate(kind, f"{kind.capitalize()} ({n} games)", frozenset(sel["team"]),
                         int(sel["kickoff_ts"].min()), int(sel["kickoff_ts"].max())))
    return out, warnings


def slate_players(table: pd.DataFrame, slate: Slate) -> pd.DataFrame:
    return table[table["team"].isin(slate.teams)]
