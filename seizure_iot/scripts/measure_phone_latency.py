"""Latency over the real phone setup. Subscribes as admin to the phone broker; for each alarm:
 a) patch publish (alarm.ts, PC clock) -> alarm seen at PC subscriber (via phone broker): PC->phone->PC
 b) patch publish -> incident carrying that alarm seen at PC subscriber: patch -> broker -> gateway -> broker -> PC
The caregiver app on the phone receives the incident one local hop earlier than the PC subscriber."""
import json, sys, time
import paho.mqtt.client as mqtt
from seizure_iot.system import mqtt_auth

host, secs, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
alarm_ts, alarm_seen, inc_seen = {}, {}, {}
c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="lat-admin")
mqtt_auth.apply(c, "admin")


def on_msg(cl, u, m):
    t = time.time()
    if not m.payload:
        return
    kind = m.topic.split("/")[-1]
    x = json.loads(m.payload)
    if kind == "alarm":
        alarm_ts[x["id"]], alarm_seen[x["id"]] = x["ts"], t
    elif kind == "incident" and x.get("type") == "seizure":
        for aid in x.get("alarm_ids", []):
            inc_seen.setdefault(aid, t)


c.on_message = on_msg
c.connect(host, 1883)
c.subscribe("patient/+/alarm", qos=1)
c.subscribe("patient/+/incident", qos=1)
c.loop_start()
time.sleep(secs)
c.loop_stop()
rows = [(a, (alarm_seen[a] - alarm_ts[a]) * 1000, (inc_seen[a] - alarm_ts[a]) * 1000 if a in inc_seen else None)
        for a in alarm_ts]
json.dump(rows, open(out, "w"))


def st(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return "n=0"
    return f"n={len(v)} p50={v[len(v)//2]:.1f} p99={v[min(len(v)-1, int(len(v)*0.99))]:.1f} max={v[-1]:.1f} ms"


print("alarm PC->phone->PC :", st([r[1] for r in rows]))
print("alarm -> incident    :", st([r[2] for r in rows]))
print("alarms without incident:", sum(r[2] is None for r in rows))
