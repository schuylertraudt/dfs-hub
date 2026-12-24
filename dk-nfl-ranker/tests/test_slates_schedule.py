import json
from datetime import datetime, timezone

import pandas as pd

from ranker import schedule, slate
from ranker.build import sized_for_slate
from ranker.contest import load_contest

# week 16, 2026 (Christmas Friday)
ET_GAMES = [("PHI", "HOU", "2026-12-25T01:15Z"), ("CHI", "GB", "2026-12-25T18:00Z"), ("DEN", "BUF", "2026-12-25T21:30Z"),
            ("SEA", "LAR", "2026-12-26T01:15Z"), ("IND", "CIN", "2026-12-26T21:30Z"), ("MIN", "WAS", "2026-12-27T01:00Z"),
            ("ATL", "TB", "2026-12-27T18:00Z"), ("KC", "SF", "2026-12-27T21:25Z")]


def games():
    out = []
    for h, a, t in ET_GAMES:
        ts = int(datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp())
        out += [{"team": h, "opp": a, "home": True, "kickoff_ts": ts}, {"team": a, "opp": h, "home": False, "kickoff_ts": ts}]
    return out


def test_friday_and_saturday_slates():
    sl, w = slate.build_slates(games(), ["main", "primetime", "friday", "saturday"])
    by = {s.id: s for s in sl}
    assert by["friday"].teams == {"CHI", "GB", "DEN", "BUF", "SEA", "LAR"}
    assert by["saturday"].teams == {"IND", "CIN", "MIN", "WAS"}
    assert w == []
    # a normal week: no Friday/Saturday games, no slate and no warning
    normal = [g for g in games() if datetime.fromtimestamp(g["kickoff_ts"], slate.ET).weekday() not in (4, 5)]
    sl, w = slate.build_slates(normal, ["main", "friday", "saturday"])
    assert [s.id for s in sl] == ["main"] and w == []


def test_runs_before_each_slate_lock(tmp_path):
    lock = int(datetime(2026, 12, 25, 18, 0, tzinfo=timezone.utc).timestamp())       # Fri 13:00 ET
    (tmp_path / "index.json").write_text(json.dumps({"slates": [
        {"dir": "f", "lock_ts": lock}, {"dir": "p", "lock_ts": lock + 30 * 86400, "kind": "playoffs"}]}))
    runs = schedule.lock_runs(tmp_path)
    assert [r.strftime("%a %H:%M") for r in runs] == ["Fri 11:00"]
    at = datetime(2026, 12, 25, 16, 10, tzinfo=timezone.utc)                           # Fri 11:10 ET
    assert schedule.due_run(at, tmp_path) is not None and schedule.due_run(at) is None


def test_short_slate_rooms():
    c = load_contest("dk_battle_royale")
    pos = ["QB"] * 5 + ["TE"] * 5 + ["RB"] * 12 + ["WR"] * 14
    c2, note = sized_for_slate(c, "saturday", pd.DataFrame({"position": pos}))
    assert c2.pod_size == 4 and note
    big = pd.DataFrame({"position": ["QB"] * 6 + ["TE"] * 10 + ["RB"] * 19 + ["WR"] * 24})
    assert sized_for_slate(c, "friday", big)[0].pod_size == c.pod_size
    c.raw["slate_overrides"] = {"saturday": {"pod_size": 5}}
    assert sized_for_slate(c, "saturday", pd.DataFrame({"position": pos}))[0].pod_size == 5
