"""Integration tests against the local Mosquitto broker (skipped if it is not running)."""
import socket
import threading
import time

import paho.mqtt.client as mqtt
import pytest

from seizure_iot import config
from seizure_iot.system import messages as m
from seizure_iot.system.patch_node import PatchNode, synthetic_source


def _broker_up(host="localhost", port=1883):
    try:
        socket.create_connection((host, port), 1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.skipif(not _broker_up(), reason="MQTT broker not running"),
              pytest.mark.skipif(not (config.ARTIFACTS / "patch_final.joblib").exists(), reason="model missing")]


class Listener:
    def __init__(self, pid):
        self.msgs, self.ready = [], threading.Event()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self.c.on_connect = lambda c, *a: (c.subscribe(f"patient/{pid}/#", qos=1), self.ready.set())
        self.c.on_message = lambda c, u, msg: self.msgs.append(m.decode(msg.topic, msg.payload))
        self.c.connect("localhost", 1883)
        self.c.loop_start()
        self.ready.wait(5)
        time.sleep(0.3)

    def kinds(self):
        return [x.KIND for x in self.msgs]

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


def _clear_retained(pid):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.connect("localhost", 1883)
    c.loop_start()
    for k in ("conn", "config"):
        c.publish(m.topic(pid, k), b"", qos=1, retain=True).wait_for_publish(2)
    c.loop_stop()
    c.disconnect()


def test_patch_node_publishes_alarm_heartbeat_conn():
    pid = f"t{int(time.time())}"
    lis = Listener(pid)
    node = PatchNode(pid, 256, speed=0, threshold=0.0, warmup_s=0)
    node.start()
    ev = node.run(synthetic_source(30))
    node.stop()
    time.sleep(0.5)
    kinds = lis.kinds()
    lis.close()
    _clear_retained(pid)
    assert kinds.count("alarm") == 1                      # threshold 0 -> rule fires once, stays active
    assert kinds.count("heartbeat") >= 5
    assert "conn" in kinds
    assert [e for e in ev if e["kind"] == "alarm"][0]["delivered"]
    assert not [e for e in ev if e["kind"] == "local_alarm"]


def test_patch_node_applies_config_and_retained_on_reconnect():
    pid = f"t{int(time.time())}c"
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.connect("localhost", 1883)
    c.loop_start()
    cfg = m.Config(pid, threshold=0.77, version=2, reason="test")
    c.publish(cfg.topic, cfg.to_json(), qos=1, retain=True).wait_for_publish(2)
    node = PatchNode(pid, 256, speed=0)
    node.start()
    time.sleep(1.0)
    assert node.engine.threshold == pytest.approx(0.77)   # retained config arrives on connect
    old = m.Config(pid, threshold=0.1, version=1)
    c.publish(old.topic, old.to_json(), qos=1).wait_for_publish(2)
    time.sleep(0.5)
    assert node.engine.threshold == pytest.approx(0.77)   # older version ignored
    node.stop()
    c.loop_stop()
    c.disconnect()
    _clear_retained(pid)


def test_patch_node_local_alarm_without_broker():
    node = PatchNode("offline", 256, port=1, speed=0, threshold=0.0, warmup_s=0)
    node.start(timeout=1.0)
    ev = node.run(synthetic_source(20))
    node.stop(clean=False)
    assert [e for e in ev if e["kind"] == "local_alarm"]


def test_patch_node_warmup_suppresses_alarms():
    node = PatchNode("warm", 256, port=1, speed=0, threshold=0.0, warmup_s=60)
    node.start(timeout=0.5)
    ev = node.run(synthetic_source(50))
    node.stop(clean=False)
    assert not [e for e in ev if e["kind"] in ("alarm", "local_alarm")]


def test_summary_shadow_edges_equal_real_alarms():
    pid = f"s{time.time_ns() % 10**9}"
    got, ready = [], threading.Event()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_connect = lambda cl, *a: (cl.subscribe(m.topic(pid, "summary"), qos=1), ready.set())
    c.on_message = lambda cl, u, msg: got.append(m.decode(msg.topic, msg.payload))
    c.connect("localhost", 1883)
    c.loop_start()
    ready.wait(5)
    node = PatchNode(pid, 256, speed=0, threshold=0.3, warmup_s=0)
    node.start()
    ev = node.run(synthetic_source(120, amp=300.0))
    node.stop()
    time.sleep(0.5)
    c.loop_stop()
    c.disconnect()
    _clear_retained(pid)
    assert len(got) == 1
    s = got[0]
    i = s.thresholds.index(0.3)
    alarms = [round(e["t_dev"], 1) for e in ev if e["kind"] == "alarm"]
    assert alarms and s.edges[i] == alarms
    assert s.t_end - s.t_start == pytest.approx(116)     # first decision at 4 s (first full window) -> 120 s


def test_warmup_is_unpaced_and_heartbeats_are_sparse():
    def run(speed):
        node = PatchNode("warm2", 256, port=1, speed=speed, threshold=0.0, warmup_s=60)
        sent = []
        node._publish = sent.append
        t0 = time.monotonic()
        ev = node.run(synthetic_source(66))
        return ev, sent, time.monotonic() - t0

    ev_fast, _, _ = run(0)
    ev, sent, dt = run(10)
    assert dt < 4.0                                       # paced warm-up alone would take 6 s
    assert len([x for x in sent if x.KIND == "heartbeat" and x.t_dev <= 60]) <= 4
    assert [(e["t_dev"], e["prob"]) for e in ev if e["kind"] == "alarm"] == \
           [(e["t_dev"], e["prob"]) for e in ev_fast if e["kind"] == "alarm"]
