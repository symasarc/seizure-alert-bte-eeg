"""Broker authentication + ACL. Mosquitto grants every SUBACK and filters at delivery, so checks use delivery:
a privileged client publishes and the restricted one must receive nothing (and the reverse for publish rights).
Starts a temporary Mosquitto on a free port with the generated ACL;
skipped when Mosquitto is not installed."""
import socket
import subprocess
import time

import paho.mqtt.client as mqtt
import pytest

from seizure_iot.system import messages as m
from seizure_iot.system import mqtt_auth

MOSQUITTO = mqtt_auth.find_mosquitto()
MOSQUITTO_PASSWD = mqtt_auth.find_mosquitto("mosquitto_passwd")
pytestmark = pytest.mark.skipif(not (MOSQUITTO and MOSQUITTO_PASSWD), reason="Mosquitto not installed")

USERS = {"patch-pa": ("pw-pa", []), "patch-pb": ("pw-pb", []), "gateway": ("pw-gw", []),
         "caregiver-ca": ("pw-ca", ["pa"]), "admin": ("pw-ad", [])}


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def port(tmp_path_factory):
    d = tmp_path_factory.mktemp("broker")
    for i, (name, (pw, _)) in enumerate(USERS.items()):
        subprocess.run([MOSQUITTO_PASSWD, "-b"] + (["-c"] if i == 0 else []) + [str(d / "passwd"), name, pw],
                       check=True, capture_output=True)
    (d / "acl").write_text(mqtt_auth.acl_text(USERS), encoding="utf-8")
    port = _free_port()
    conf = d / "mosquitto.conf"
    conf.write_text(f"allow_anonymous false\npassword_file {(d / 'passwd').as_posix()}\n"
                    f"acl_file {(d / 'acl').as_posix()}\nlistener {port} 127.0.0.1\n")
    proc = subprocess.Popen([MOSQUITTO, "-c", str(conf)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    else:
        proc.kill()
        pytest.skip("temporary Mosquitto did not start")
    yield port
    proc.terminate()
    proc.wait(5)


def _client(port, name=None):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    if name:
        c.username_pw_set(name, USERS[name][0])
    result = {}
    c.on_connect = lambda c, u, f, rc, p=None: result.setdefault("rc", rc)
    c.connect("127.0.0.1", port)
    c.loop_start()
    for _ in range(50):
        if "rc" in result:
            break
        time.sleep(0.1)
    c.connack = result.get("rc")
    return c


def _stop(*cs):
    for c in cs:
        c.loop_stop()
        c.disconnect()


def _receives(listener, topic, publisher):
    """True if a message published by publisher on topic reaches listener (wait is short, denials are silent)."""
    got = []
    listener.on_message = lambda c, u, msg: got.append(msg.topic)
    listener.subscribe(topic, qos=1)
    time.sleep(0.3)
    publisher.publish(topic, b"x", qos=1)
    time.sleep(0.5)
    return topic in got


def test_anonymous_refused(port):
    c = _client(port)
    try:
        assert c.connack.is_failure
    finally:
        _stop(c)


def test_wrong_password_refused(port):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.username_pw_set("gateway", "wrong")
    seen = {}
    c.on_connect = lambda c, u, f, rc, p=None: seen.setdefault("rc", rc)
    c.connect("127.0.0.1", port)
    c.loop_start()
    time.sleep(1)
    _stop(c)
    assert seen["rc"].is_failure


def test_patch_isolated_to_own_patient(port):
    pa, pb, gw, ad = (_client(port, n) for n in ("patch-pa", "patch-pb", "gateway", "admin"))
    try:
        assert _receives(gw, m.topic("pa", "alarm"), pa)
        assert _receives(gw, m.topic("pb", "alarm"), pb)
        assert not _receives(gw, m.topic("pb", "alarm"), pa)
        assert not _receives(ad, m.topic("pa", "incident"), pa)
        assert _receives(pa, m.topic("pa", "config"), ad)
        assert not _receives(pa, m.topic("pb", "config"), ad)
        assert not _receives(pa, m.topic("pa", "incident"), ad)
    finally:
        _stop(pa, pb, gw, ad)


def test_gateway_reads_all_patients_and_writes_incident_config(port):
    gw, pa, pb, ca = (_client(port, n) for n in ("gateway", "patch-pa", "patch-pb", "caregiver-ca"))
    try:
        got = []
        gw.on_message = lambda c, u, msg: got.append(msg.topic)
        gw.subscribe("patient/+/alarm", qos=1)
        time.sleep(0.3)
        pa.publish(m.topic("pa", "alarm"), b"x", qos=1)
        pb.publish(m.topic("pb", "alarm"), b"x", qos=1)
        time.sleep(0.5)
        assert sorted(got) == [m.topic("pa", "alarm"), m.topic("pb", "alarm")]
        assert _receives(ca, m.topic("pa", "incident"), gw)
        assert _receives(pb, m.topic("pb", "config"), gw)
    finally:
        _stop(gw, pa, pb, ca)


def test_caregiver_scope(port):
    ca, gw, ad = (_client(port, n) for n in ("caregiver-ca", "gateway", "admin"))
    try:
        assert _receives(ca, m.topic("pa", "incident"), ad)
        assert not _receives(ca, m.topic("pb", "incident"), ad)
        assert not _receives(ad, m.topic("pa", "alarm"), ca)
        assert not _receives(ad, m.topic("pa", "incident"), ca)
        assert _receives(gw, m.topic("pa", "ack"), ca)
        assert _receives(gw, m.topic("pa", "feedback"), ca)
        assert not _receives(gw, m.topic("pb", "ack"), ca)
    finally:
        _stop(ca, gw, ad)
