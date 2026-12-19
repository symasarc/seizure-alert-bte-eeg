"""Patch process for the measurements (separate process so patch compute does not share a GIL with the phone layer).
Replay mode: runs segments from a JSON file and appends one JSON line per segment to --out, with perf_counter
timestamps of every alarm publish and PUBACK (perf_counter is system-wide on one Windows machine).
Idle mode (--idle): sends heartbeats from a synthetic source until it is killed."""
import argparse
import json
import time

from seizure_iot import seizeit2
from seizure_iot.system import mqtt_auth
from seizure_iot.system.patch_node import PatchNode, recording_source, synthetic_source


def instrument(node):
    pub_t, ack_t, mids = {}, {}, {}
    real = node.c.publish

    def publish(topic, payload=None, qos=0, retain=False, **kw):
        t = time.perf_counter()
        info = real(topic, payload, qos, retain, **kw)
        if topic.endswith("/alarm"):
            aid = json.loads(payload)["id"]
            pub_t[aid], mids[info.mid] = t, aid
        return info

    def on_publish(c, u, mid, rc, props=None):
        if mid in mids:
            ack_t[mids[mid]] = time.perf_counter()

    node.c.publish, node.c.on_publish = publish, on_publish
    return pub_t, ack_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", required=True)
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--segments")
    ap.add_argument("--out")
    ap.add_argument("--until-alarms", type=int, default=10**9)
    ap.add_argument("--model")
    ap.add_argument("--idle", action="store_true")
    mqtt_auth.add_broker_args(ap)
    a = ap.parse_args()
    kw = {"model_path": a.model} if a.model else {}
    if a.idle:
        node = PatchNode(a.pid, 256, a.host, a.port, speed=1.0, warmup_s=0)
        node.start()
        node.run(synthetic_source(3600))
        return
    segs = json.load(open(a.segments))
    total = 0
    for s in segs:
        rec = next(r for r in seizeit2.list_recordings([s["subject"]]) if r.run == s["run"])
        node = PatchNode(a.pid, rec.fs, a.host, a.port, speed=a.speed, warmup_s=s["warm"], **kw)
        pub_t, ack_t = instrument(node)
        node.start()
        t_start = time.time()
        ev = node.run(recording_source(rec, s["start"] - s["warm"], s["stop"]))
        t_end = time.time()
        time.sleep(0.5)
        node.stop()
        alarms = [e for e in ev if e["kind"] == "alarm"]
        line = dict(subject=s["subject"], run=s["run"], start=s["start"], stop=s["stop"], warm=s["warm"],
                    seizures=s["seizures"], fs=rec.fs, t_start=t_start, pace_t0=node.pace_t0, t_end=t_end,
                    alarms=[dict(id=e["id"], t_dev=e["t_dev"], prob=e["prob"], delivered=e["delivered"],
                                 pub=pub_t.get(e["id"]), ack=ack_t.get(e["id"])) for e in alarms],
                    n_local=sum(e["kind"] == "local_alarm" for e in ev))
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        total += len(alarms)
        print(f"{s['subject']} run {s['run']}: {len(alarms)} alarms (total {total})", flush=True)
        if total >= a.until_alarms:
            break


if __name__ == "__main__":
    main()
