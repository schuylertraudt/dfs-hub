import json
from datetime import datetime, timezone

import pytest

from ranker import build, schedule
from ranker.export import prune, update_index
from ranker.fp_client import FPError


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


@pytest.mark.parametrize("now, expect_et", [
    (utc(2026, 12, 9, 23, 10), (2, 18)),    # Wed 18:10 EST
    (utc(2026, 12, 9, 22, 10), None),       # Wed 17:10 EST: not yet
    (utc(2026, 10, 14, 22, 5), (2, 18)),    # Wed 18:05 EDT
    (utc(2026, 10, 14, 23, 5), None),       # Wed 19:05 EDT: window passed
    (utc(2026, 12, 10, 21, 0), (3, 16)),    # Thu 16:00 EST exactly
    (utc(2026, 12, 12, 1, 59), (4, 20)),    # Fri 20:59 EST (Sat UTC)
    (utc(2026, 12, 13, 14, 0), (6, 9)),     # Sun 09:00 EST
    (utc(2026, 12, 13, 16, 30), (6, 11)),   # Sun 11:30 EST
    (utc(2026, 12, 13, 17, 1), None),       # Sun 12:01 EST
    (utc(2026, 11, 1, 16, 15), (6, 11)),    # Sun Nov 1 2026, DST ended that morning: 11:15 EST
])
def test_due_run(now, expect_et):
    r = schedule.due_run(now)
    if expect_et is None:
        assert r is None
    else:
        assert (r.weekday(), r.hour) == expect_et and r.tzinfo == schedule.ET


def test_next_runs_order():
    runs = schedule.next_runs(utc(2026, 12, 8, 12, 0))
    assert [(r.weekday(), r.hour) for r in runs] == [(2, 18), (3, 16), (4, 20), (6, 9), (6, 11)]


def _published(out, name="2026-w14-x-main", lock_ts=2_000_000_000):
    d = out / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"stale": False}))
    update_index(out, {"dir": name, "season": 2026, "week": 14, "lock_ts": lock_ts, "stale": False})
    return d


def test_api_failure_keeps_build_and_marks_stale(tmp_path, monkeypatch):
    d = _published(tmp_path)
    monkeypatch.setattr(build, "run", lambda *a, **k: (_ for _ in ()).throw(FPError("HTTP 503")))
    rc = schedule.build_once(tmp_path, utc(2026, 12, 9, 23, 0))
    assert rc == 2
    m = json.loads((d / "meta.json").read_text())
    assert m["stale"] and "HTTP 503" in m["freshness_warnings"][-1]["message"]
    assert json.loads((tmp_path / "index.json").read_text())["slates"][0]["stale"] is True


def test_unexpected_error_marks_stale(tmp_path, monkeypatch):
    d = _published(tmp_path)
    monkeypatch.setattr(build, "run", lambda *a, **k: 1 / 0)
    assert schedule.build_once(tmp_path, utc(2026, 12, 9, 23, 0)) == 1
    m = json.loads((d / "meta.json").read_text())
    assert m["stale"] and m["freshness_warnings"][-1]["message"].startswith("build error: ZeroDivisionError")


def test_retry_until_success_then_stop(tmp_path, monkeypatch):
    now = utc(2026, 12, 9, 23, 0)
    monkeypatch.setattr(schedule, "datetime", type("D", (datetime,), {"now": staticmethod(lambda tz=None: now)}))
    rcs = iter([2, 0])
    calls = []
    monkeypatch.setattr(schedule, "build_once", lambda out, n: calls.append(n) or next(rcs))
    argv = ["--out", str(tmp_path / "out"), "--state", str(tmp_path / "state.json")]
    assert schedule.main(argv) == 2
    assert schedule.main(argv) == 0
    assert schedule.main(argv) == 0          # already succeeded: no third build
    assert len(calls) == 2


def test_max_attempts(tmp_path, monkeypatch):
    now = utc(2026, 12, 13, 16, 0)
    monkeypatch.setattr(schedule, "datetime", type("D", (datetime,), {"now": staticmethod(lambda tz=None: now)}))
    calls = []
    monkeypatch.setattr(schedule, "build_once", lambda out, n: calls.append(n) or 2)
    argv = ["--out", str(tmp_path / "out"), "--state", str(tmp_path / "state.json")]
    for _ in range(schedule.MAX_ATTEMPTS + 2):
        schedule.main(argv)
    assert len(calls) == schedule.MAX_ATTEMPTS


def test_not_due_does_nothing(tmp_path, monkeypatch):
    now = utc(2026, 12, 8, 12, 0)   # Tuesday
    monkeypatch.setattr(schedule, "datetime", type("D", (datetime,), {"now": staticmethod(lambda tz=None: now)}))
    monkeypatch.setattr(schedule, "build_once", lambda out, n: pytest.fail("should not build"))
    assert schedule.main(["--out", str(tmp_path), "--state", str(tmp_path / "s.json")]) == 0


def test_prune(tmp_path):
    now = 2_000_000_000
    old = _published(tmp_path, "2026-w12-x-main", lock_ts=now - 11 * 86400)
    new = _published(tmp_path, "2026-w14-x-main", lock_ts=now - 2 * 86400)
    assert prune(tmp_path, now, keep_days=10) == ["2026-w12-x-main"]
    assert not old.exists() and new.exists()
    assert [s["dir"] for s in json.loads((tmp_path / "index.json").read_text())["slates"]] == ["2026-w14-x-main"]


def test_variants_process_control(tmp_path):
    import subprocess
    import sys
    pid = tmp_path / "v.pid"
    assert schedule.stop_variants(pid) is False                     # nothing running
    assert schedule.start_variants(tmp_path, pid, tmp_path / "v.log") is None   # no build published
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    pid.write_text(str(p.pid))
    assert schedule.stop_variants(pid) is True and p.wait(5) != 0 and not pid.exists()
