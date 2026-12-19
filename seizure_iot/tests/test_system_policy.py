import os
import socket
import threading
import time

os.environ["SA_CLOUD_AUTOSTART"] = "0"

import pytest  # noqa: E402

from seizure_iot.system import messages as m  # noqa: E402
from seizure_iot.system.cloud import Store, create_app, personalize  # noqa: E402
from seizure_iot.system.cloud_policy import choose_threshold, update_patient  # noqa: E402
from seizure_iot.system.gateway import http_cloud  # noqa: E402

TH = [0.3, 0.5, 0.7]


def summ(edges, hours=3.0):
    return dict(t_start=0.0, t_end=3600 * hours, thresholds=TH, edges=edges)


def spread(n, t0=100, step=300):
    return [t0 + i * step for i in range(n)]


def test_needs_history():
    assert choose_threshold([], [])[0] is None
    assert choose_threshold([summ([[], [], []], hours=1)], [])[0] is None


def test_lowest_threshold_meeting_fa_target():
    s = summ([spread(30), spread(12), spread(3)])          # 10, 4, 1 false alarms per hour
    assert choose_threshold([s], [])[0] == 0.5


def test_never_above_threshold_that_caught_all_seizures():
    sz = [(9000, 9100)]
    s = summ([spread(30) + [9050], spread(12) + [9050], spread(3)])
    assert choose_threshold([s], sz)[0] == 0.5            # 0.5 still catches it
    s = summ([spread(30) + [9050], spread(12), spread(3)])
    assert choose_threshold([s], sz)[0] == 0.3            # only 0.3 caught it -> safety first


def test_update_patient_from_store(tmp_path):
    st = Store(tmp_path / "c.db")
    inc = m.Incident("p1", t_dev_start=9040, t_dev_last=9060)
    st.ingest("incident", inc.to_json())
    st.ingest("feedback", m.Feedback("p1", incident_id=inc.id, label="true").to_json())
    s = m.Summary("p1", t_start=0, t_end=3 * 3600, thresholds=TH,
                  edges=[spread(30) + [9050], spread(12) + [9050], spread(3)], threshold=0.5)
    st.ingest("summary", s.to_json())
    t, v, det = update_patient(st, "p1")
    assert (t, v) == (0.5, 1) and det["n_seizures"] == 1
    assert update_patient(st, "p1")[1] is None            # unchanged -> no new version


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def live_cloud(tmp_path):
    import uvicorn
    port = _free_port()
    app = create_app(tmp_path / "c.db", on_feedback=personalize)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(50):
        if srv.started:
            break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}", app
    srv.should_exit = True
    th.join(5)


def test_http_cloud_send_and_config(live_cloud):
    url, app = live_cloud
    send, get_config = http_cloud(url, "gateway-secret")
    s = m.Summary("p9", t_start=0, t_end=3 * 3600, thresholds=TH, edges=[spread(30), spread(12), spread(3)])
    assert send("summary", s.to_json())                   # triggers personalization in the cloud
    assert get_config("p9")["threshold"] == 0.5 and get_config("p9")["version"] == 1
    assert send("alarm", m.Alarm("p9").to_json())         # 400: malformed for cloud -> dropped, not retried
    bad_send, bad_get = http_cloud(url, "wrong")
    assert bad_send("summary", s.to_json()) is False      # 401: kept in outbox (config error must not lose data)
    down_send, down_get = http_cloud("http://127.0.0.1:1", "gateway-secret", timeout=0.5)
    assert down_send("summary", s.to_json()) is False and down_get("p9") is None   # cloud down -> keep in outbox


def test_seizure_after_last_summary_is_ignored():
    s = summ([spread(30), spread(12), spread(3)])                 # covers 0..3 h
    assert choose_threshold([s], [(20000, 20100)])[0] == 0.5     # seizure at 5.5 h: not judged yet (was 0.3 -> 0.1 bug)
