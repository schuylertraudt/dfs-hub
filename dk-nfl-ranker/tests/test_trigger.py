import fcntl
import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from ranker.trigger import Trigger, serve


@pytest.fixture
def svc(tmp_path):
    trig = Trigger(cmd=[sys.executable, "-c", "import time; time.sleep(0.6)"], cwd=tmp_path,
                   data_dir=tmp_path, log_path=tmp_path / "logs" / "build.log", cooldown_s=1.5)
    srv = serve("127.0.0.1", 0, trig)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", trig, tmp_path
    srv.shutdown()


def call(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers=headers or {}, data=b"" if method == "POST" else None)
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


H = {"X-DKR": "rebuild"}


def test_rebuild_lifecycle(svc):
    base, trig, _ = svc
    assert call(base + "/api/status")[1]["running"] is False
    assert call(base + "/api/rebuild", "POST")[0] == 403                    # header required
    assert call(base + "/api/rebuild", "POST", {**H, "Origin": "https://evil.example"})[0] == 403
    code, _ = call(base + "/api/rebuild", "POST", {**H, "Origin": base})
    assert code == 202
    assert call(base + "/api/status")[1]["running"] is True
    assert call(base + "/api/rebuild", "POST", H)[0] == 409                 # single flight
    time.sleep(0.9)
    st = call(base + "/api/status")[1]
    assert st["running"] is False and st["cooldown_s"] >= 0
    code, body = call(base + "/api/rebuild", "POST", H)
    assert code == 429 and body["cooldown_s"] >= 1                          # cooldown
    time.sleep(1.2)
    assert call(base + "/api/rebuild", "POST", H)[0] == 202


def test_cron_build_blocks_button(svc):
    base, trig, tmp = svc
    with open(tmp / "schedule_state.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert call(base + "/api/status")[1]["running"] is True
        assert call(base + "/api/rebuild", "POST", H)[0] == 409
    assert call(base + "/api/status")[1]["running"] is False


def test_status_reports_last_manual_result(svc):
    base, _, tmp = svc
    (tmp / "schedule_state.json").write_text(json.dumps({"manual": {"attempts": 3, "ok": False, "last_rc": 2,
                                                                    "last_utc": "2026-12-08T20:00:00+00:00"}}))
    last = call(base + "/api/status")[1]["last"]
    assert last == {"rc": 2, "ok": False, "started_utc": "2026-12-08T20:00:00+00:00"}


def test_unknown_paths(svc):
    base, _, _ = svc
    assert call(base + "/api/other")[0] == 404
    assert call(base + "/api/status", "POST", H)[0] == 404


def test_cooldown_survives_restart(svc):
    base, trig, tmp = svc
    assert call(base + "/api/rebuild", "POST", H)[0] == 202
    t2 = Trigger(cmd=trig.cmd, cwd=tmp, data_dir=tmp, log_path=trig.log_path, cooldown_s=1.5)
    time.sleep(0.8)
    assert t2.start()[0] == 429


def test_adp_upload(svc):
    from pathlib import Path
    url, trig, tmp = svc
    text = (Path(__file__).parent / "fixtures" / "dk_predraft_main.csv").read_bytes()

    def post(path, body, hdr):
        req = urllib.request.Request(url + path, method="POST", headers=hdr, data=body)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert post("/api/adp?slate=main", text, {})[0] == 403                 # needs the header
    assert post("/api/adp?slate=main", text, {"X-DKR": "rebuild"})[0] == 403
    code, body = post("/api/adp?slate=main", b"not,a,dk,file\n", {"X-DKR": "adp"})
    assert code == 400 and "DraftKings" in body["error"]
    assert post("/api/adp?slate=../etc", text, {"X-DKR": "adp"})[0] == 400
    code, body = post("/api/adp?slate=main", text, {"X-DKR": "adp"})
    assert code == 200 and body["with_adp"] == 96
    assert (tmp / "adp" / "main.csv").read_bytes() == text
    assert not trig.running()                                            # upload does not start a build



def test_variants_endpoint(tmp_path):
    import time
    out = tmp_path / "out"
    trig = Trigger(cmd=[sys.executable, "-c", "pass"], cwd=tmp_path, data_dir=tmp_path,
                   log_path=tmp_path / "logs" / "build.log", out_root=out)
    srv = serve("127.0.0.1", 0, trig)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert call(url + "/api/variants", "POST")[0] == 403                       # needs X-DKR: variants
        assert call(url + "/api/variants", "POST", {"X-DKR": "rebuild"})[0] == 403
        code, body = call(url + "/api/variants", "POST", {"X-DKR": "variants"})
        assert code == 409 and "no build" in body["error"]
        out.mkdir()
        (out / "index.json").write_text(json.dumps({"slates": []}))
        code, body = call(url + "/api/variants", "POST", {"X-DKR": "variants"})
        assert code == 202 and (tmp_path / "variants.pid").exists()
        deadline = time.time() + 20
        while call(url + "/api/status")[1]["variants_running"] and time.time() < deadline:
            time.sleep(0.2)
        assert call(url + "/api/status")[1]["variants_running"] is False
        assert "variants: 0 jobs" in (tmp_path / "logs" / "variants.log").read_text()
    finally:
        srv.shutdown()
