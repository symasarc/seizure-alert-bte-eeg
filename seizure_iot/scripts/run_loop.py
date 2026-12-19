"""Closed loop on a real recording: cloud (HTTP) + phone gateway + patch + simulated caregiver.
The caregiver acks every incident, labels it true/false from the ground-truth annotation when it closes,
and reports seizures that got no alarm ('missed'). The cloud re-picks the threshold; the patch receives it.
Example: python scripts/run_loop.py --subject sub-106 --run 01 --speed 80
--speed 0 replays as fast as possible (phone-layer timers then assume a nominal 80x).
--json writes the result of the run; many patients: scripts/measure_loop.py.
Uses the train-only model by default (val patients are unseen)."""
import argparse
import json
import socket
import tempfile
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt
import uvicorn

from seizure_iot import config, seizeit2
from seizure_iot.system import messages as m, mqtt_auth
from seizure_iot.system.cloud import create_app, personalize
from seizure_iot.system.gateway import Gateway, http_cloud
from seizure_iot.system.patch_node import PatchNode, recording_source

TOL_S = 60.0          # alarm within [onset - TOL, offset + TOL] counts as true (caregiver saw a seizure)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Caregiver:
    """Ground-truth driven caregiver: ack after ack_s device seconds, label on close, report missed seizures."""

    def __init__(self, pid, seizures, speed, host, port, ack_s=20.0):
        self.pid, self.sz, self.speed, self.ack_s = pid, seizures, speed, ack_s
        self.t_dev, self.labels, self.missed_sent = 0.0, {}, set()
        self.inc = {}
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"caregiver-{pid}")
        self.c.on_message = self._on
        mqtt_auth.apply(self.c, f"caregiver-{pid}")
        self.c.connect(host, port)
        for k in ("incident", "heartbeat"):
            self.c.subscribe(m.topic(pid, k), qos=1)
        self.c.loop_start()

    def send(self, msg):
        self.c.publish(msg.topic, msg.to_json(), qos=msg.QOS)

    def _true(self, a, b):
        return any(a <= off + TOL_S and b >= on - TOL_S for on, off in self.sz)

    def _on(self, c, u, msg):
        if not msg.payload:
            return
        x = m.decode(msg.topic, msg.payload)
        if isinstance(x, m.Heartbeat):
            self.t_dev = x.t_dev
            for on, off in self.sz:                       # 5 min after a seizure without any true incident -> missed
                if self.t_dev > off + 300 and on not in self.missed_sent and \
                        not any(self._true(i.t_dev_start, i.t_dev_last) for i in self.inc.values()):
                    self.missed_sent.add(on)
                    self.send(m.Feedback(self.pid, label="missed", event_t_dev=on, by="sim"))
            return
        if x.type != "seizure":
            return
        self.inc[x.id] = x
        if x.state == "open" and x.n_alarms == 1:
            threading.Timer(self.ack_s / self.speed, self.send,
                            (m.Ack(self.pid, incident_id=x.id, by="sim"),)).start()
        if x.state == "closed" and x.id not in self.labels:
            lab = "true" if self._true(x.t_dev_start, x.t_dev_last) else "false"
            self.labels[x.id] = lab
            self.send(m.Feedback(self.pid, incident_id=x.id, label=lab, by="sim"))

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default="loop")
    ap.add_argument("--json", default=None, help="write the result of this run to a JSON file")
    ap.add_argument("--subject", default="sub-106")
    ap.add_argument("--run", default="01")
    ap.add_argument("--speed", type=float, default=80.0)
    mqtt_auth.add_broker_args(ap)
    ap.add_argument("--model", default=str(config.ARTIFACTS / "patch_trainonly.joblib"))
    a = ap.parse_args()
    rec = next(r for r in seizeit2.list_recordings([a.subject]) if r.run == a.run)
    sz = [(e.onset, e.offset) for e in rec.events if e.kind == "seizure"]
    tmp = Path(tempfile.mkdtemp())
    nominal = a.speed or 80.0
    port = free_port()
    app = create_app(tmp / "cloud.db", on_feedback=personalize)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.1)
    send, get_cfg = http_cloud(f"http://127.0.0.1:{port}", "gateway-secret")
    for k in ("conn", "config"):                            # clean retained state of this pid
        mqtt_c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        mqtt_auth.apply(mqtt_c, "admin")
        mqtt_c.connect(a.host, a.port)
        mqtt_c.publish(m.topic(a.pid, k), b"", qos=1, retain=True)
        mqtt_c.disconnect()
    gw = Gateway(a.pid, tmp / "outbox.db", cloud_send=send, cloud_config=get_cfg, speed=nominal,
                 host=a.host, port=a.port, **mqtt_auth.credentials("gateway"))
    gw.start()
    care = Caregiver(a.pid, sz, nominal, a.host, a.port)
    node = PatchNode(a.pid, rec.fs, a.host, a.port, speed=a.speed, warmup_s=300, model_path=a.model,
                     log_path=tmp / "patch.jsonl",
                     **mqtt_auth.credentials(f"patch-{a.pid}"))
    node.start()
    print(f"{rec.subject} run {rec.run}: {rec.duration_s / 3600:.1f} h, seizures {[round(o) for o, _ in sz]} s, "
          f"{a.speed:.0f}x, model {Path(a.model).name}", flush=True)
    t0 = time.time()
    ev = node.run(recording_source(rec))
    time.sleep(3)
    node.stop()
    time.sleep(1)
    gw.stop()
    care.close()
    srv.should_exit = True

    al = [e for e in ev if e["kind"] == "alarm"]
    cfg = [e for e in ev if e["kind"] == "config"]
    print(f"replay took {time.time() - t0:.0f} s")
    print("threshold changes (device time -> threshold):",
          [(round(next((x['t_dev'] for x in al if x['wall'] >= e['wall']), rec.duration_s)), e["threshold"]) for e in cfg])
    first = cfg[0]["wall"] if cfg else float("inf")
    pre = [x for x in al if x["wall"] < first]
    post = [x for x in al if x["wall"] >= first]
    t_switch = post[0]["t_dev"] if post else rec.duration_s
    h_pre, h_post = max(t_switch - 300, 1) / 3600, max(rec.duration_s - t_switch, 1) / 3600
    det = lambda xs: sum(any(on - TOL_S <= x["t_dev"] <= off + TOL_S for x in xs) for on, off in sz)
    print(f"before personalization: {len(pre)} alarms in {h_pre:.1f} h ({len(pre) / h_pre:.1f}/h)")
    print(f"after  personalization: {len(post)} alarms in {h_post:.1f} h ({len(post) / h_post:.1f}/h)")
    print(f"seizures with an alarm: {det(al)}/{len(sz)}")
    st = app.state.store
    print("cloud: incidents", st.q("SELECT COUNT(*) n FROM incidents")[0]["n"], "| feedback",
          st.q("SELECT label, COUNT(*) n FROM feedback GROUP BY label"), "| summaries",
          st.q("SELECT COUNT(*) n FROM summaries")[0]["n"], "| config", st.config(a.pid))
    json.dump(dict(alarms=al, configs=cfg, seizures=sz), open(tmp / "result.json", "w"))
    if a.json:
        fb = {r["label"]: r["n"] for r in st.q("SELECT label, COUNT(*) n FROM feedback GROUP BY label")}
        json.dump(dict(subject=rec.subject, run=rec.run, model=Path(a.model).name, hours=rec.duration_s / 3600,
                       n_seizures=len(sz), alarms_pre=len(pre), hours_pre=h_pre, alarms_post=len(post),
                       hours_post=h_post, rate_pre=len(pre) / h_pre, rate_post=len(post) / h_post,
                       personalized=bool(cfg), thresholds=[e["threshold"] for e in cfg],
                       detected=det(al), detected_post=det(post), feedback=fb,
                       replay_s=time.time() - t0), open(a.json, "w"))
    print("details:", tmp)


if __name__ == "__main__":
    main()
