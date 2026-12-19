"""Step 11c: outages.
 (i)   cloud down: incidents / feedback queue in the gateway outbox and are flushed when the cloud returns (no loss);
       variant with a gateway restart during the outage (outbox is persistent)
 (iii) internet down while the LAN is up: alarms during the cloud outage still reach the caregiver (same runs)
 (ii)  broker / link down: the patch raises its local alarm (LOCAL_FALLBACK_S = 2 s without PUBACK, immediately
       when it knows it is disconnected); alarms are queued on the patch and delivered when the broker returns
Example: python scripts/measure_outage.py --incidents 12 --trials 10"""
import argparse
import json
import random
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import paho.mqtt.client as mqtt

from measure_common import (Broker, Cloud, Proxy, Tap, TOKEN, conn_client, save, stats, table)
from seizure_iot.system import messages as m
from seizure_iot.system.gateway import Gateway, http_cloud
from seizure_iot.system.patch_node import LOCAL_FALLBACK_S, PatchNode, synthetic_source

SPEED = 60.0


def cloud_outage(n_inc, spacing, restart_gateway, down_after_s=1.0):
    pid = f"o{time.time_ns() % 10**8}"
    tmp = Path(tempfile.mkdtemp(prefix="meas_outage_"))
    put, ingest, sent, cg = {}, {}, {}, {}
    with Broker() as br:
        host, port = "127.0.0.1", br.port
        cloud = Cloud(tmp / "cloud.db", on_ingest=lambda k, b, t: ingest.setdefault(f"{k}|{b}", t)).start()
        _, get_cfg = http_cloud(cloud.url, TOKEN)
        attempts = {}

        def real_send(kind, body):
            key = f"{kind}|{body}"
            req = urllib.request.Request(cloud.url.rstrip("/") + "/ingest", method="POST",
                                         data=json.dumps({"kind": kind, "body": body}).encode(),
                                         headers={"X-Token": TOKEN, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    code, ok = r.status, r.status == 200
            except urllib.error.HTTPError as e:
                code, ok = e.code, e.code in (400, 422)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                code, ok = type(e).__name__, False
            attempts.setdefault(key, []).append(dict(outcome=code, row_deleted=ok))
            return ok
        published = {"inc": {}, "fb": set()}

        def make_gw():
            gw = Gateway(pid, tmp / "outbox.db", cloud_send=real_send, cloud_config=get_cfg, host=host, port=port,
                         speed=SPEED)
            real_put = gw.outbox.put

            def p(kind, body):
                put.setdefault(f"{kind}|{body}", time.perf_counter())
                d = json.loads(body)
                if kind == "incident":
                    published["inc"][d["id"]] = d["state"]
                elif kind == "feedback":
                    published["fb"].add(d["id"])
                return real_put(kind, body)

            gw.outbox.put = p
            return gw.start() or gw

        gw = make_gw()
        care_ref = {}

        def on_inc(c, u, msg):
            t = time.perf_counter()
            if not msg.payload:
                return
            x = m.decode(msg.topic, msg.payload)
            if x.type != "seizure":
                return
            if x.alarm_ids:
                cg.setdefault(x.alarm_ids[-1], t)
            if x.state == "open" and x.n_alarms == 1:
                c.publish(m.topic(pid, "ack"), m.Ack(pid, incident_id=x.id, by="sim").to_json(), qos=1)
            if x.state == "closed":
                c.publish(m.topic(pid, "feedback"), m.Feedback(pid, incident_id=x.id, label="true", by="sim").to_json(), qos=1)

        care = conn_client(host, port, f"caregiver-{pid}", [m.topic(pid, "incident")], on_inc)
        pat = conn_client(host, port, f"patch-{pid}")
        stop_hb = threading.Event()

        def hb():
            while not stop_hb.wait(0.4):
                pat.publish(m.topic(pid, "heartbeat"), m.Heartbeat(pid, t_dev=time.time()).to_json(), qos=0)

        pat.publish(m.topic(pid, "conn"), m.Conn(pid, state="online").to_json(), qos=1, retain=True)
        threading.Thread(target=hb, daemon=True).start()
        time.sleep(1.0)

        def alarm(i, phase):
            a = m.Alarm(pid, t_dev=float(i), prob=0.9, threshold=0.62)
            sent[a.id] = (time.perf_counter(), phase)
            pat.publish(a.topic, a.to_json(), qos=1)

        for i in range(3):
            alarm(i, "cloud_up")
            time.sleep(spacing)
        t_down = time.perf_counter()
        cloud.stop()
        time.sleep(down_after_s)
        for i in range(n_inc):
            alarm(100 + i, "cloud_down")
            time.sleep(spacing)
            if restart_gateway and i == n_inc // 2:
                gw.stop()
                gw = make_gw()
        time.sleep(8.0)                                    # last incident closes (300 s / SPEED) and feedback queued
        queued = len(gw.outbox)
        t_up = time.perf_counter()
        cloud.start()
        while len(gw.outbox) and time.perf_counter() - t_up < 60:
            time.sleep(0.05)
        t_empty = time.perf_counter()
        time.sleep(0.5)
        stop_hb.set()
        db_inc = {r["id"]: r["state"] for r in cloud.store.q("SELECT id, state FROM incidents")}
        db_fb = {r["id"] for r in cloud.store.q("SELECT id FROM feedback")}
        pat.loop_stop()
        care.loop_stop()
        gw.stop()
        cloud.stop()
    put = {k: t for k, t in put.items() if t <= t_empty}          # ignore messages created after the flush check
    lost = [k for k in put if k not in ingest]
    lost_detail = []
    for k in lost:
        kind, body = k.split("|", 1)
        d = json.loads(body)
        att = attempts.get(k, [])
        lost_detail.append(dict(kind=kind, id=d.get("id"), type=d.get("type"), state=d.get("state"),
                                never_sent=not att, attempts=len(att), last_outcome=att[-1] if att else None,
                                non_network_outcomes=[a for a in att if isinstance(a["outcome"], int)]))
    never_sent = [k.split("|", 1)[0] + ":" + str(json.loads(k.split("|", 1)[1]).get("id")) for k in put if k not in attempts]
    for k in list(published["inc"]):
        if not any(k in x for x in put):
            del published["inc"][k]
    published["fb"] = {i for i in published["fb"] if any(i in x for x in put)}
    outage_keys = [k for k, t in put.items() if t >= t_down]
    delays = [1000 * (ingest[k] - put[k]) for k in outage_keys if k in ingest]
    lat = {ph: [1000 * (cg[i] - t) for i, (t, p) in sent.items() if p == ph and i in cg] for ph in ("cloud_up", "cloud_down")}
    return dict(
        restart_gateway=restart_gateway, alarms_sent_during_outage=n_inc,
        alarms_delivered_to_caregiver_during_outage=sum(1 for i, (t, p) in sent.items() if p == "cloud_down" and i in cg),
        caregiver_latency_ms_cloud_up=stats(lat["cloud_up"]), caregiver_latency_ms_cloud_down=stats(lat["cloud_down"]),
        outbox_rows_queued_at_cloud_return=queued, messages_generated=len(put), messages_lost=len(lost),
        outage_s=round(t_up - t_down, 1), time_to_empty_outbox_s=round(t_empty - t_up, 2),
        queued_message_delay_s=stats([d / 1000 for d in delays]),
        incidents_published=len(published["inc"]), incidents_in_cloud=len(db_inc),
        incident_final_state_match=sum(db_inc.get(i) == s for i, s in published["inc"].items()),
        feedback_published=len(published["fb"]), feedback_in_cloud=len(db_fb & published["fb"]),
        lost_detail=lost_detail, put_never_sent=never_sent)


def local_alarm_trial(mode, restart_check):
    pid = f"l{time.time_ns() % 10**8}"
    with Broker() as br:
        proxy = Proxy(br.port) if mode == "link_blackhole" else None
        port = proxy.port if proxy else br.port
        node = PatchNode(pid, 256, "127.0.0.1", port, speed=0, threshold=0.0, warmup_s=0)
        node.start()
        if mode == "broker_down":
            br.stop()
            t = time.time()
            while node.connected.is_set() and time.time() - t < 10:
                time.sleep(0.01)
        elif mode == "link_blackhole":
            proxy.drop = True
        ev = node.run(synthetic_source(30))
        al = [e for e in ev if e["kind"] == "alarm"]
        loc = [e for e in ev if e["kind"] == "local_alarm"]
        r = dict(mode=mode, alarms=len(al), delivered=bool(al and al[0]["delivered"]), local=len(loc),
                 local_delay_ms=1000 * (loc[0]["wall"] - al[0]["ts"]) if loc and al else None,
                 ack_delay_ms=1000 * (al[0]["wall"] - al[0]["ts"]) if al and al[0]["delivered"] else None)
        if restart_check and mode == "broker_down":
            t0 = time.time()
            br2 = Broker(br.port).start()
            tap = Tap("127.0.0.1", br.port, f"patient/{pid}/alarm")
            for _ in range(600):
                if tap.msgs:
                    break
                time.sleep(0.05)
            r["queued_alarm_delivered_after_broker_return_s"] = round(tap.msgs[0][0] - t0, 2) if tap.msgs else None
            tap.close()
            node.stop(clean=False)
            br2.stop()
        else:
            node.stop(clean=False)
        if proxy:
            proxy.close()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incidents", type=int, default=12)
    ap.add_argument("--spacing", type=float, default=3.0, help="wall s between alarms (> merge window 2 s)")
    ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args()
    out = dict(cloud_outage=[cloud_outage(a.incidents, a.spacing, rs) for rs in (False, True)])
    for r in out["cloud_outage"]:
        print(f"\n== cloud outage (gateway restart: {r['restart_gateway']})")
        for k, v in r.items():
            print(f"  {k}: {v}")
    trials = []
    for mode in ("normal", "broker_down", "link_blackhole"):
        for i in range(a.trials):
            trials.append(local_alarm_trial(mode, restart_check=(mode == "broker_down" and i < 3)))
    out["local_alarm"] = trials
    summ = []
    for mode in ("normal", "broker_down", "link_blackhole"):
        t = [x for x in trials if x["mode"] == mode]
        summ.append(dict(mode=mode, trials=len(t), delivered=sum(x["delivered"] for x in t),
                         local_alarms=sum(x["local"] > 0 for x in t),
                         local_delay_ms=stats([x["local_delay_ms"] for x in t if x["local_delay_ms"] is not None]),
                         ack_delay_ms=stats([x["ack_delay_ms"] for x in t if x["ack_delay_ms"] is not None]),
                         queued_delivery_s=[x.get("queued_alarm_delivered_after_broker_return_s") for x in t if "queued_alarm_delivered_after_broker_return_s" in x]))
    out["local_alarm_summary"] = summ
    out["local_fallback_s"] = LOCAL_FALLBACK_S
    print("\n== local alarm (patch), limit", LOCAL_FALLBACK_S, "s")
    for s in summ:
        print(s)
    save("outage", out)


if __name__ == "__main__":
    main()
