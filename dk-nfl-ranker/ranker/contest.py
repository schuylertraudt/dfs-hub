"""Contest configs (contests/*.yaml) and roster feasibility.

Feasibility is a bipartite matching: a roster is legal if every player can be
placed in a distinct slot he is eligible for, where bench slots take any
included position. The field draft model uses can_add() to respect roster limits.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import ROOT

CONTESTS = ROOT / "contests"


class ContestError(ValueError):
    pass


@dataclass(frozen=True)
class Slot:
    name: str
    eligible: frozenset
    multiplier: float = 1.0


@dataclass
class Contest:
    name: str
    label: str
    format: str
    verified: bool
    pod_size: int
    rounds: int
    positions: tuple
    slots: tuple
    bench: int
    lineup_mode: str
    max_per_position: dict
    scoring: dict
    min_teams: int = 1
    slates: tuple = ("full",)
    field_size: int = 600
    target_percentile: float = 0.01
    raw: dict = field(repr=False, default_factory=dict)

    # ---------------------------------------------------------------- slots
    @property
    def roster_size(self) -> int:
        return len(self.slots) + self.bench

    @property
    def all_slots(self) -> tuple:
        """Starting slots plus bench slots (bench: any included position, multiplier 0)."""
        bench = tuple(Slot("BN", frozenset(self.positions), 0.0) for _ in range(self.bench))
        return self.slots + bench

    def is_laminar(self) -> bool:
        """Every pair of slot eligibility sets is nested or disjoint, and
        multipliers differ only between slots with identical eligibility.
        The fast greedy solver is exact under these conditions."""
        sets = {s.eligible for s in self.slots}
        for a in sets:
            for b in sets:
                if not (a <= b or b <= a or not (a & b)):
                    return False
        mults = {}
        for s in self.slots:
            mults.setdefault(s.eligible, set()).add(s.multiplier)
        multi = [e for e, m in mults.items() if len(m) > 1 or m != {1.0}]
        # a non-unit multiplier must not share players with a differently-eligible slot
        for e in multi:
            for s in self.slots:
                if s.eligible != e and s.eligible & e:
                    return False
        return True

    # ---------------------------------------------------------------- roster
    def position_cap(self, pos: str) -> int:
        cap = sum(1 for s in self.all_slots if pos in s.eligible)
        if pos in self.max_per_position:
            cap = min(cap, int(self.max_per_position[pos]))
        return cap

    def feasible(self, positions: list[str] | Counter, teams: list[str] | None = None) -> bool:
        """teams (optional, aligned with positions): a complete roster must span
        at least min_teams NFL teams."""
        counts = Counter(positions) if not isinstance(positions, Counter) else positions
        n = sum(counts.values())
        if n > self.roster_size:
            return False
        if teams is not None and len(set(teams)) < self.min_teams:
            # remaining picks must be able to add enough new teams
            if self.roster_size - n < self.min_teams - len(set(teams)):
                return False
        for pos, n in counts.items():
            if pos not in self.positions or n > self.position_cap(pos):
                return False
        return _max_matching(counts, self.all_slots) == sum(counts.values())

    def team_rule_ok(self, n_players: int, n_teams: int) -> bool:
        """Can a roster with n_players spanning n_teams still reach min_teams?"""
        return self.roster_size - n_players >= self.min_teams - n_teams

    def counts_feasible(self, counts: tuple) -> bool:
        """Cached position-only feasibility; counts aligned with self.positions."""
        cache = self.__dict__.setdefault("_feas_cache", {})
        if counts not in cache:
            cache[counts] = self.feasible(Counter({p: n for p, n in zip(self.positions, counts) if n}))
        return cache[counts]

    def can_add(self, positions: list[str] | Counter, pos: str,
                teams: list[str] | None = None, team: str | None = None) -> bool:
        c = Counter(positions)
        c[pos] += 1
        t = None if teams is None or team is None else list(teams) + [team]
        return self.feasible(c, t)

    def needs(self, positions: list[str]) -> dict:
        """For the UI: which positions can still be added."""
        return {p: self.can_add(positions, p) for p in self.positions}


def _max_matching(counts: Counter, slots: tuple) -> int:
    players = [p for p, n in counts.items() for _ in range(n)]
    owner = [-1] * len(slots)

    def augment(i: int, seen: set) -> bool:
        for j, s in enumerate(slots):
            if players[i] in s.eligible and j not in seen:
                seen.add(j)
                if owner[j] == -1 or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    return sum(augment(i, set()) for i in range(len(players)))


# --------------------------------------------------------------------------- #

def load_scoring(name: str) -> dict:
    p = CONTESTS / "scoring" / f"{name}.yaml"
    if not p.exists():
        raise ContestError(f"scoring config not found: {p}")
    return yaml.safe_load(p.read_text())


def load_contest(name_or_path: str | Path) -> Contest:
    p = Path(name_or_path)
    if not p.suffix:
        p = CONTESTS / f"{name_or_path}.yaml"
    raw = yaml.safe_load(p.read_text())
    slots = tuple(Slot(s["name"], frozenset(s["eligible"]), float(s.get("multiplier", 1.0))) for s in raw["slots"])
    c = Contest(
        name=raw["name"], label=raw.get("label", raw["name"]), format=raw["format"],
        verified=bool(raw.get("verified", False)), pod_size=int(raw["pod_size"]), rounds=int(raw["rounds"]),
        positions=tuple(raw["positions_included"]), slots=slots, bench=int(raw.get("bench", 0)),
        lineup_mode=raw.get("lineup_mode", "best_ball"), max_per_position=dict(raw.get("max_per_position") or {}),
        scoring=load_scoring(raw["scoring"]), raw=raw,
        min_teams=int(raw.get("min_teams", 1)), slates=tuple(raw.get("slates") or ("full",)),
        field_size=int((raw.get("leaderboard") or {}).get("field_size", 600)),
        target_percentile=float((raw.get("leaderboard") or {}).get("target_percentile", 0.01)),
    )
    validate_contest(c)
    return c


def validate_contest(c: Contest) -> None:
    errs = []
    if c.rounds != c.roster_size:
        errs.append(f"rounds ({c.rounds}) != slots ({len(c.slots)}) + bench ({c.bench})")
    for s in c.slots:
        extra = s.eligible - set(c.positions)
        if extra:
            errs.append(f"slot {s.name} eligible for excluded positions {sorted(extra)}")
        if s.multiplier <= 0:
            errs.append(f"slot {s.name} multiplier must be > 0")
    if c.lineup_mode not in ("best_ball", "fixed"):
        errs.append(f"lineup_mode {c.lineup_mode!r} not in best_ball|fixed")
    if c.pod_size < 2:
        errs.append("pod_size < 2")
    if c.format not in ("classic", "showdown"):
        errs.append(f"format {c.format!r} not in classic|showdown")
    for pos in c.positions:
        if not any(pos in s.eligible for s in c.all_slots):
            errs.append(f"position {pos} included but no slot takes it")
    from .slate import SLATES
    for sl in c.slates:
        if sl not in SLATES:
            errs.append(f"unknown slate {sl!r} (known: {sorted(SLATES)})")
    if not 0 < c.target_percentile < 1:
        errs.append("leaderboard.target_percentile must be in (0, 1)")
    if c.field_size < c.pod_size:
        errs.append("leaderboard.field_size < pod_size")
    if c.min_teams > c.roster_size:
        errs.append("min_teams > roster size")
    if errs:
        raise ContestError(f"{c.name}: " + "; ".join(errs))


def contest_warnings(c: Contest) -> list[str]:
    w = []
    if not c.verified:
        w.append(f"contest config {c.name} not verified against the DK contest page (VERIFY_FROM_CONTEST_PAGE)")
    return w


def list_contests() -> list[str]:
    return sorted(p.stem for p in CONTESTS.glob("*.yaml"))
