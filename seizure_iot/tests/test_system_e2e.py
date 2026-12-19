"""End to end: patch node -> broker -> gateway -> caregiver sees incident, acks it; gateway queues it for the cloud."""
import socket
import threading
import time

import paho.mqtt.client as mqtt
import pytest

from seizure_iot import config
from seizure_iot.system import messages as m
from seizure_iot.system.gateway import Gateway
from seizure_iot.system.patch_node import PatchNode, synthetic_source


def _broker_up():
    try:
        socket.create_connection(("localhost", 1883), 1).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.skipif(not _broker_up(), reason="MQTT broker not running"),
              pytest.mark.skipif(not (config.ARTIFACTS / "patch_final.joblib").exists(), reason="model missing")]


def test_alarm_reaches_caregiver_and_cloud_queue(tmp_path):
    pid = f"e{time.time_ns() % 10**9}"
    seen, ready = [], threading.Event()
    care = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    care.on_connect = lambda c, *a: (c.subscribe(m.topic(pid, "incident"), qos=1), ready.set())

    def on_msg(c, u, msg):
        x = m.decode(msg.topic, msg.payload)
        seen.append(x)
        if x.type == "seizure" and x.state == "open":
            c.publish(m.topic(pid, "ack"), m.Ack(pid, incident_id=x.id, by="test").to_json(), qos=1)

    care.on_message = on_msg
    care.connect("localhost", 1883)
    care.loop_start()
    ready.wait(5)
    cloud = []
    gw = Gateway(pid, tmp_path / "ob.db", cloud_send=lambda k, b: cloud.append(k) or True, speed=60)
    gw.start()
    node = PatchNode(pid, 256, speed=60, threshold=0.0, warmup_s=0)
    node.start()
    node.run(synthetic_source(20))
    time.sleep(0.5)
    node.stop()
    time.sleep(0.5)
    gw.stop()
    care.publish(m.topic(pid, "conn"), b"", qos=1, retain=True).wait_for_publish(2)
    care.loop_stop()
    states = [(x.type, x.state) for x in seen]
    assert ("seizure", "open") in states and ("seizure", "acked") in states
    assert ("device_lost", "open") in states                  # patch switched off at the end
    assert cloud.count("incident") >= 3
