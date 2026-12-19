"""One command demo: patch (replays a real seizure) + phone gateway + a console 'caregiver' that prints incidents.
Example: python scripts/run_demo.py --subject sub-122 --run 30 --speed 60 --auto-ack 20
Broker: --host/--port or env MQTT_HOST/MQTT_PORT (default localhost:1883). --cloud also starts the cloud API."""
import argparse
import socket
import tempfile
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

from seizure_iot import seizeit2
from seizure_iot.system import messages as m, mqtt_auth
from seizure_iot.system.gateway import Gateway, http_cloud
from seizure_iot.system.patch_node import PatchNode, recording_source

LABELS = {"seizure": "SEIZURE", "device_lost": "DEVICE LOST", "device_back": "DEVICE BACK"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default="demo")
    ap.add_argument("--subject", default="sub-122")
    ap.add_argument("--run", default="30")
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--before", type=float, default=600, help="seconds before the first seizure to start")
    ap.add_argument("--after", type=float, default=600, help="seconds after the first seizure onset to stop")
    ap.add_argument("--auto-ack", type=float, default=None, help="caregiver acks after N device seconds")
    ap.add_argument("--cloud", action="store_true", help="start the cloud API in-process and forward to it")
    mqtt_auth.add_broker_args(ap)
    ap.add_argument("--verbose", action="store_true", help="print gateway log (latency etc.)")
    a = ap.parse_args()

    rec = next(r for r in seizeit2.list_recordings([a.subject]) if r.run == a.run)
    onsets = [e.onset for e in rec.events if e.kind == "seizure"]
    on = onsets[0] if onsets else rec.duration_s / 2
    start = max(0.0, on - a.before)
    warm = min(300.0, start)
    dev = lambda: start + (time.time() - node.pace_t0) * a.speed if node.pace_t0 else start - warm   # approx. recording time

    care = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"caregiver-{a.pid}")

    def on_msg(c, u, msg):
        if not msg.payload:
            return
        x = m.decode(msg.topic, msg.payload)
        print(f"[caregiver] rec ~{dev():6.0f} s | {LABELS.get(x.type, x.type):16s} state={x.state:9s} "
              f"alarm={x.n_alarms} level={x.level}", flush=True)
        if a.auto_ack is not None and x.type == "seizure" and x.state == "open" and x.n_alarms == 1:
            threading.Timer(a.auto_ack / a.speed, lambda: care.publish(
                m.topic(a.pid, "ack"), m.Ack(a.pid, incident_id=x.id, by="demo").to_json(), qos=1)).start()

    care.on_message = on_msg
    mqtt_auth.apply(care, f"caregiver-{a.pid}")
    care.connect(a.host, a.port)
    care.subscribe(m.topic(a.pid, "incident"), qos=1)
    care.loop_start()

    tmp = Path(tempfile.mkdtemp())
    kw = {}
    if a.cloud:
        import uvicorn
        from seizure_iot.system.cloud import create_app, personalize
        sk = socket.socket()
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
        sk.close()
        srv = uvicorn.Server(uvicorn.Config(create_app(tmp / "cloud.db", on_feedback=personalize),
                                            host="127.0.0.1", port=port, log_level="error"))
        threading.Thread(target=srv.run, daemon=True).start()
        while not srv.started:
            time.sleep(0.1)
        kw["cloud_send"], kw["cloud_config"] = http_cloud(f"http://127.0.0.1:{port}", "gateway-secret")
    gw = Gateway(a.pid, tmp / "outbox.db", host=a.host, port=a.port, speed=a.speed, log=((lambda k, **v: print("[gw]", k, v, flush=True)) if a.verbose else None), **kw,
                 **mqtt_auth.credentials("gateway"))
    gw.start()
    node = PatchNode(a.pid, rec.fs, a.host, a.port, speed=a.speed, warmup_s=warm,
                     **mqtt_auth.credentials(f"patch-{a.pid}"))
    node.start()
    print(f"{rec.subject} run {rec.run}: seizure(s) {[round(o) for o in onsets]} s | replay {start:.0f}-"
          f"{on + a.after:.0f} s (+{warm:.0f} s warm-up) | {a.speed:.0f}x", flush=True)
    try:
        ev = node.run(recording_source(rec, start - warm, on + a.after))
    except KeyboardInterrupt:
        ev = node.events
    time.sleep(1.0)
    node.stop()
    time.sleep(0.5)
    gw.stop()
    adm = mqtt_auth.credentials("admin")
    if adm or not mqtt_auth.credentials(f"caregiver-{a.pid}"):
        c2 = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        mqtt_auth.apply(c2, "admin")
        c2.connect(a.host, a.port)
        c2.loop_start()
        c2.publish(m.topic(a.pid, "conn"), b"", qos=1, retain=True).wait_for_publish(2)
        c2.loop_stop()
        c2.disconnect()
    care.loop_stop()
    if a.cloud:
        srv.should_exit = True
    print(f"patch alarms (recording second): {[round(e['t_dev']) for e in ev if e['kind'] == 'alarm']}")


if __name__ == "__main__":
    main()
