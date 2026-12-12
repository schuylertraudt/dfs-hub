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


def test_settings_endpoint(svc):
    url, trig, tmp = svc
    code, body = call(url + "/api/settings")
    assert code == 200 and body["settings"]["ceiling"] == "top1" and "top5" in body["schema"]["ceiling"]["options"]

    def post(body, hdr):
        req = urllib.request.Request(url + "/api/settings", method="POST", headers=hdr, data=body)
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    good = json.dumps({"ceiling": "top5", "volatility": "full"}).encode()
    assert post(good, {})[0] == 403
    assert post(good, {"X-DKR": "adp"})[0] == 403
    assert post(good, {"X-DKR": "settings", "Origin": "http://evil.example"})[0] == 403
    assert post(b"{nope", {"X-DKR": "settings"})[0] == 400
    assert post(json.dumps({"ceiling": "top3"}).encode(), {"X-DKR": "settings"})[0] == 400
    code, body = post(good, {"X-DKR": "settings"})
    assert code == 200 and body["settings"]["ceiling"] == "top5" and body["settings"]["stacking"] == "off"
    assert json.loads((tmp / "settings.json").read_text())["volatility"] == "full"
    assert call(url + "/api/settings")[1]["settings"]["ceiling"] == "top5"
    assert not trig.running()
