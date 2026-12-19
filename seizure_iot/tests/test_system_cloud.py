import os

os.environ["SA_CLOUD_AUTOSTART"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from seizure_iot.system import messages as m  # noqa: E402
from seizure_iot.system.cloud import create_app  # noqa: E402

GW = {"X-Token": "gateway-secret"}
DR = {"X-Token": "doctor-secret"}


def client(tmp_path, **kw):
    app = create_app(tmp_path / "c.db", **kw)
    app.state.store.x("INSERT INTO caregivers VALUES (?,?,?)", ("anne-p1", "p1", "anne"))
    return TestClient(app), app


def test_ingest_incident_updates_and_roles(tmp_path):
    c, _ = client(tmp_path)
    inc = m.Incident("p1", n_alarms=1, t_dev_start=100)
    assert c.post("/ingest", json={"kind": "incident", "body": inc.to_json()}, headers=GW).status_code == 200
    inc.n_alarms, inc.state, inc.ts = 3, "acked", inc.ts + 5
    c.post("/ingest", json={"kind": "incident", "body": inc.to_json()}, headers=GW)
    old = m.Incident("p1", id=inc.id, n_alarms=1, ts=inc.ts - 100)              # late duplicate: ignored
    c.post("/ingest", json={"kind": "incident", "body": old.to_json()}, headers=GW)
    rows = c.get("/patients/p1/incidents", headers=DR).json()
    assert len(rows) == 1 and rows[0]["n_alarms"] == 3 and rows[0]["state"] == "acked"
    assert c.get("/patients/p1/incidents", headers={"X-Token": "anne-p1"}).status_code == 200
    assert c.get("/patients/p2/incidents", headers={"X-Token": "anne-p1"}).status_code == 403   # other patient
    assert c.get("/patients", headers={"X-Token": "anne-p1"}).status_code == 403                # doctor only
    assert c.get("/patients", headers={"X-Token": "nope"}).status_code == 401
    assert c.post("/ingest", json={"kind": "incident", "body": inc.to_json()},
                  headers={"X-Token": "anne-p1"}).status_code == 403


def test_feedback_summary_and_hook(tmp_path):
    called = []
    c, app = client(tmp_path, on_feedback=lambda store, pid: called.append(pid))
    fb = m.Feedback("p1", incident_id="x", label="false")
    s = m.Summary("p1", t_start=0, t_end=3600, thresholds=[0.5], edges=[[10.0]], threshold=0.5)
    for kind, msg in (("feedback", fb), ("summary", s), ("feedback", fb)):        # duplicate feedback: one row
        assert c.post("/ingest", json={"kind": kind, "body": msg.to_json()}, headers=GW).status_code == 200
    assert called == ["p1", "p1", "p1"]
    assert len(c.get("/patients/p1/feedback", headers=DR).json()) == 1
    assert len(app.state.store.q("SELECT * FROM summaries")) == 1
    assert c.post("/ingest", json={"kind": "alarm", "body": m.Alarm("p1").to_json()}, headers=GW).status_code == 400


def test_config_versions(tmp_path):
    c, _ = client(tmp_path)
    assert c.get("/patients/p1/config", headers=GW).json()["version"] == 0
    assert c.put("/patients/p1/config", json={"threshold": 0.6}, headers=DR).json()["version"] == 1
    assert c.put("/patients/p1/config", json={"threshold": 0.4}, headers=DR).json()["version"] == 2
    assert c.get("/patients/p1/config", headers={"X-Token": "anne-p1"}).json()["threshold"] == 0.4
    assert c.put("/patients/p1/config", json={"threshold": 0.1},
                 headers={"X-Token": "anne-p1"}).status_code == 403                     # caregiver cannot set


def test_patients_lists_config_only(tmp_path):
    c, _ = client(tmp_path)
    c.put("/patients/p9/config", json={"threshold": 0.5}, headers=DR)
    c.post("/ingest", json={"kind": "incident", "body": m.Incident("p1").to_json()}, headers=GW)
    rows = {r["pid"]: r for r in c.get("/patients", headers=DR).json()}
    assert set(rows) == {"p1", "p9"}
    assert rows["p9"]["incidents"] == 0 and rows["p9"]["seizure_incidents"] == 0 and rows["p9"]["last"] is None
    assert rows["p1"]["incidents"] == 1


def test_put_config_lock_option(tmp_path):
    c, _ = client(tmp_path)
    assert c.put("/patients/p1/config", json={"threshold": 0.6, "lock": True}, headers=DR).json() == \
        {"version": 1, "locked": True}
    assert c.put("/patients/p1/config", json={"threshold": 0.5}, headers=DR).json() == {"version": 2, "locked": True}
    assert c.put("/patients/p1/config", json={"threshold": 0.4, "lock": False}, headers=DR).json() == \
        {"version": 3, "locked": False}
    assert c.put("/patients/p1/config", json={"threshold": 0.3}, headers=DR).json() == {"version": 4, "locked": False}
    hist = c.get("/patients/p1/thresholds", headers=DR).json()
    assert [h["reason"] for h in hist] == ["doctor", "lock", "doctor", "doctor", "unlock", "doctor"]


def _feed(c):
    s = m.Summary("p1", t_start=0, t_end=3 * 3600, thresholds=[0.3, 0.5, 0.7],
                  edges=[[100 + i * 300 for i in range(30)], [100 + i * 300 for i in range(12)],
                         [100 + i * 300 for i in range(3)]], threshold=0.5)
    c.post("/ingest", json={"kind": "summary", "body": s.to_json()}, headers=GW)


def test_doctor_lock(tmp_path):
    from seizure_iot.system.cloud import personalize
    c, app = client(tmp_path, on_feedback=personalize)
    cg = {"X-Token": "anne-p1"}
    c.put("/patients/p1/config", json={"threshold": 0.9}, headers=DR)
    assert c.post("/patients/p1/lock", json={"reason": "calibrated"}, headers=DR).json() == {"locked": True}
    _feed(c)
    fb = m.Feedback("p1", incident_id="x", label="false")
    c.post("/ingest", json={"kind": "feedback", "body": fb.to_json()}, headers=GW)
    cfg = c.get("/patients/p1/config", headers=GW).json()
    assert cfg["threshold"] == 0.9 and cfg["version"] == 1 and cfg["locked"] is True
    assert len(c.get("/patients/p1/feedback", headers=DR).json()) == 1
    assert len(app.state.store.q("SELECT * FROM summaries")) == 1
    c.post("/ingest", json={"kind": "incident", "body": m.Incident("p1").to_json()}, headers=GW)
    assert c.get("/patients", headers=DR).json()[0]["locked"] is True
    r = c.put("/patients/p1/config", json={"threshold": 0.7}, headers=DR).json()
    assert r == {"version": 2, "locked": True}
    assert c.get("/patients/p1/config", headers=GW).json()["threshold"] == 0.7
    assert c.post("/patients/p1/unlock", headers=DR).json() == {"locked": False}
    _feed(c)
    cfg = c.get("/patients/p1/config", headers=GW).json()
    assert cfg["locked"] is False and cfg["threshold"] == 0.5 and cfg["version"] == 3
    hist = c.get("/patients/p1/thresholds", headers=DR).json()
    assert [h["reason"] for h in hist] == ["doctor", "calibrated", "doctor", "unlock", "feedback"]
    for method, path, kw in (("post", "/patients/p1/lock", {}), ("post", "/patients/p1/unlock", {}),
                             ("put", "/patients/p1/config", {"json": {"threshold": 0.1}}),
                             ("get", "/patients/p1/thresholds", {})):
        assert getattr(c, method)(path, headers=cg, **kw).status_code == 403


def test_cors_and_reopen_db(tmp_path):
    c, _ = client(tmp_path)
    r = c.options("/patients", headers={"Origin": "http://localhost:8081", "Access-Control-Request-Method": "GET",
                                        "Access-Control-Request-Headers": "x-token"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:8081"
    create_app(tmp_path / "c.db")


def test_web_mount_and_spa_fallback(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<html>app</html>")
    c, _ = client(tmp_path, web_dir=web)
    assert "app" in c.get("/").text
    assert "app" in c.get("/doctor/demo").text
    assert c.get("/missing.js").status_code == 404
    assert c.get("/patients").status_code == 422                               # API still protected
    assert c.get("/patients/p1/nothing").status_code == 404
    assert c.get("/patients/p1/nothing").headers["content-type"].startswith("application/json")
    assert c.get("/patients", headers=DR).status_code == 200
