"""Gateway (phone layer) tests. Timers run at SPEED x: merge 120 s -> 2 s, escalate 60 s -> 1 s,
heartbeat 15 s -> 0.25 s (floored to 1 s wall)."""
import socket
import threading
import time

import paho.mqtt.client as mqtt
import pytest

from seizure_iot.system import messages as m
from seizure_iot.system.gateway import CLOSE_AFTER_S, DEVICE_LOST_ESCALATE_S, MERGE_S, Gateway, Outbox

SPEED = 60.0


def _broker_up():
    try:
        socket.create_connection(("localhost", 1883), 1).close()
        return True
    except OSError:
        return False


needs_broker = pytest.mark.skipif(not _broker_up(), reason="MQTT broker not running")


def test_outbox_order_retry_and_persistence(tmp_path):
    ob = Outbox(tmp_path / "o.db")
    for i in range(3):
        ob.put("incident", f"m{i}")
    fails = {"n": 2}
    got = []

    def send(kind, body):
        if fails["n"]:
            fails["n"] -= 1
            return False
        got.append(body)
        return True

    assert ob.flush(send) == 0 and ob.flush(send) == 0      # cloud down twice
    ob.close()
    ob = Outbox(tmp_path / "o.db")                            # phone restarted: queue survives
    assert len(ob) == 3
    assert ob.flush(send) == 3 and got == ["m0", "m1", "m2"] and len(ob) == 0
    ob.close()


class Bus:
    def __init__(self, pid):
        self.pid, self.incidents, self.ready = pid, [], threading.Event()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.c.on_connect = lambda c, *a: (c.subscribe(m.topic(pid, "incident"), qos=1), self.ready.set())
        self.c.on_message = lambda c, u, msg: self.incidents.append(m.decode(msg.topic, msg.payload))
        self.c.connect("localhost", 1883)
        self.c.loop_start()
        self.ready.wait(5)

    def send(self, msg):
        self.c.publish(msg.topic, msg.to_json(), qos=msg.QOS, retain=msg.RETAIN).wait_for_publish(2)

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


@pytest.fixture
def gw(tmp_path):
    pid = f"g{time.time_ns() % 10**9}"
    sent = []
    g = Gateway(pid, tmp_path / "ob.db", cloud_send=lambda k, b: sent.append((k, b)) or True, speed=SPEED)
    g.start()
    bus = Bus(pid)
    time.sleep(0.3)
    yield g, bus, sent
    bus.close()
    g.stop()


@needs_broker
def test_merge_alarms_into_incidents(gw):
    g, bus, _ = gw
    bus.send(m.Alarm(g.pid))
    time.sleep(0.4)
    bus.send(m.Alarm(g.pid))
    time.sleep(0.4)
    first = bus.incidents[-1]
    bus.send(m.Ack(g.pid, incident_id=first.id, by="anne"))
    time.sleep(2.5)                                           # > merge window (2 s)
    bus.send(m.Alarm(g.pid))
    time.sleep(0.4)
    seizure = [x for x in bus.incidents if x.type == "seizure"]
    assert first.n_alarms == 2
    assert len({x.id for x in seizure}) == 2
    assert any(x.state == "acked" and x.id == first.id for x in seizure)


@needs_broker
def test_escalation_until_ack(gw):
    g, bus, _ = gw
    bus.send(m.Alarm(g.pid))
    time.sleep(2.4)                                           # escalate at 1 s and 2 s
    levels = [x.level for x in bus.incidents if x.state == "escalated"]
    bus.send(m.Ack(g.pid, incident_id=bus.incidents[-1].id))
    time.sleep(0.4)
    assert levels == [1, 2]
    assert bus.incidents[-1].state == "acked"


@needs_broker
def test_device_lost_by_heartbeat_timeout_and_last_will(gw):
    g, bus, _ = gw
    bus.send(m.Heartbeat(g.pid))
    time.sleep(1.4)                                           # > 1 s (min wall timeout) without heartbeat
    bus.send(m.Heartbeat(g.pid))
    time.sleep(0.2)
    bus.send(m.Conn(g.pid, state="offline"))                 # what the broker sends as Last Will
    time.sleep(0.3)
    types = [(x.type, x.state) for x in bus.incidents]
    assert types == [("device_lost", "open"), ("device_lost", "closed"), ("device_back", "closed"),
                     ("device_lost", "open")]
    bus.send(m.Conn(g.pid, state="online"))
    bus.c.publish(m.topic(g.pid, "conn"), b"", qos=1, retain=True)


@needs_broker
def test_incidents_and_feedback_reach_cloud(gw):
    g, bus, sent = gw
    bus.send(m.Alarm(g.pid))
    bus.send(m.Feedback(g.pid, label="false"))
    time.sleep(0.8)
    kinds = [k for k, _ in sent]
    assert "incident" in kinds and "feedback" in kinds


@needs_broker
def test_new_incident_closes_previous(gw):
    g, bus, _ = gw
    bus.send(m.Alarm(g.pid))
    time.sleep(2.5)                                               # > merge window
    bus.send(m.Alarm(g.pid))
    time.sleep(0.4)
    first = bus.incidents[0].id
    assert any(x.id == first and x.state == "closed" for x in bus.incidents)


def _published(g):
    rows = g.outbox.db.execute("SELECT body FROM outbox WHERE kind = 'incident' ORDER BY id").fetchall()
    return [m.Incident.from_json(r[0]) for r in rows]


def test_incident_restored_after_restart_and_closed(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._on_alarm(m.Alarm("p1"))
    g._on_ack(m.Ack("p1", incident_id=g.incident.id))
    before = g.incident
    g.outbox.close()
    g2 = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    assert g2.incident.id == before.id and g2.incident.state == "acked"
    assert g2.incident.alarm_ids == before.alarm_ids
    g2._tick()
    assert g2.incident.state == "acked"
    time.sleep(g2.wall(CLOSE_AFTER_S) + 0.1)
    g2._tick()
    last = _published(g2)[-1]
    assert last.id == before.id and last.state == "closed"
    g2.outbox.close()
    g3 = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    assert g3.incident is None
    g3.outbox.close()


def test_new_incident_replaces_stored_one(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._on_alarm(m.Alarm("p1"))
    time.sleep(g.wall(MERGE_S) + 0.1)
    g._on_alarm(m.Alarm("p1"))
    cur = g.incident.id
    g.outbox.close()
    g2 = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    assert g2.incident.id == cur
    g2.outbox.close()


def _states(g, type_):
    return [(x.state, x.level) for x in _published(g) if x.type == type_]


def test_device_lost_escalates_when_not_acked(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._lost("last_will")
    g._tick()
    assert _states(g, "device_lost") == [("open", 0)]
    time.sleep(g.wall(DEVICE_LOST_ESCALATE_S) + 0.1)
    g._tick()
    g._tick()
    assert _states(g, "device_lost") == [("open", 0), ("escalated", 1)]
    g.outbox.close()


def test_device_lost_ack_stops_escalation(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._lost("last_will")
    g._on_ack(m.Ack("p1", incident_id=g.lost_inc.id))
    time.sleep(g.wall(DEVICE_LOST_ESCALATE_S) + 0.1)
    g._tick()
    assert _states(g, "device_lost") == [("open", 0), ("acked", 0)]
    g.outbox.close()


def test_device_back_closes_device_lost_incident(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._lost("last_will")
    lost_id = g.lost_inc.id
    g._on_ack(m.Ack("p1", incident_id=lost_id))
    g._alive()
    pub = _published(g)
    assert [(x.type, x.state) for x in pub] == [
        ("device_lost", "open"), ("device_lost", "acked"), ("device_lost", "closed"), ("device_back", "closed")]
    assert pub[2].id == lost_id and g.lost_inc is None and not g.device_lost
    g.outbox.close()
    g2 = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    assert g2.lost_inc is None and not g2.device_lost
    g2.outbox.close()


def test_device_lost_incident_restored_after_restart(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._lost("heartbeat_timeout")
    lost_id = g.lost_inc.id
    g.outbox.close()
    g2 = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    assert g2.lost_inc.id == lost_id and g2.device_lost
    time.sleep(g2.wall(DEVICE_LOST_ESCALATE_S) + 0.1)
    g2._tick()
    assert g2.lost_inc.state == "escalated" and g2.lost_inc.level == 1
    g2.outbox.close()


def test_device_lost_does_not_touch_seizure_incident(tmp_path):
    g = Gateway("p1", tmp_path / "ob.db", speed=600.0)
    g._on_alarm(m.Alarm("p1"))
    seizure = g.incident
    g._lost("last_will")
    g._on_ack(m.Ack("p1", incident_id=g.lost_inc.id))
    assert g.incident is seizure and seizure.state == "open"
    g._alive()
    assert g.incident is seizure and seizure.state == "open"
    g._on_ack(m.Ack("p1", incident_id=seizure.id))
    assert seizure.state == "acked"
    g.outbox.close()


@needs_broker
@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_watchdog_restarts_dead_network_thread(gw, monkeypatch):
    import seizure_iot.system.gateway as gwmod
    monkeypatch.setattr(gwmod, "RESTART_BACKOFF_S", 0.5)
    g, bus, _ = gw
    old = g.c
    t = old._thread
    real = old._sockpairR

    class Broken:
        fileno = real.fileno
        close = real.close

        def recv(self, n):
            raise ConnectionResetError(104, "Connection reset by peer")

    old._sockpairR = Broken()
    old._sockpairW.send(b"x")
    t.join(3)
    assert not t.is_alive()
    deadline = time.time() + 6
    while time.time() < deadline and not (g.c is not old and g.c._thread.is_alive() and g.connected.is_set()):
        time.sleep(0.1)
    assert g.c is not old and g.c._thread.is_alive()
    time.sleep(0.3)
    bus.send(m.Alarm(g.pid))
    time.sleep(0.6)
    assert any(x.type == "seizure" for x in bus.incidents)


@needs_broker
def test_alarm_published_while_disconnected_is_delivered_once(gw):
    g, bus, _ = gw
    g.c.disconnect()
    deadline = time.time() + 3
    while g.c.is_connected() and time.time() < deadline:
        time.sleep(0.05)
    assert not g.c.is_connected()
    alarm = m.Alarm(g.pid)
    bus.send(alarm)
    g.c.reconnect()
    deadline = time.time() + 6
    while time.time() < deadline and not any(x.type == "seizure" for x in bus.incidents):
        time.sleep(0.1)
    assert any(x.type == "seizure" for x in bus.incidents)
    g._on_message(None, None, type("M", (), {"topic": alarm.topic, "payload": alarm.to_json().encode()})())
    time.sleep(0.5)
    seizure = [x for x in bus.incidents if x.type == "seizure"]
    assert len({x.id for x in seizure}) == 1
    assert seizure[-1].n_alarms == 1
