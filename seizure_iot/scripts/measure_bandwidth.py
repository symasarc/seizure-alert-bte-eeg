"""Step 11b: bytes per hour per topic / direction, extrapolated per hour of device time, versus raw EEG streaming.
Uses the replay recorded by measure_latency.py (results/measure/replay_raw.json); runs a short replay if missing.
Payload bytes are exact; "wire" adds MQTT headers + PUBACK (HTTP: request/response header estimate, no TCP/TLS).
Heartbeat, alarm and incident sizes come from the replay; summary and feedback use the message formats.
Example: python scripts/measure_bandwidth.py"""
import argparse
import json
from collections import Counter, defaultdict

from measure_common import OUT, mqtt_wire, run_replay, save, table
from seizure_iot.system import messages as m
from seizure_iot.system.patch import SHADOW_THRESHOLDS

HTTP_REQ_HDR = 250       # POST /ingest + Host, User-Agent, X-Token, Content-Type/Length, Connection (estimate)
HTTP_RESP = 150          # status line + headers + {"ok":true}
EDGE_BYTES = 8           # one shadow edge, e.g. "12345.6,"
RAW_BYTES_H = lambda fs: 2 * fs * 2 * 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-alarms", type=int, default=20)
    a = ap.parse_args()
    f = OUT / "replay_raw.json"
    raw = json.loads(f.read_text()) if f.exists() else None
    if raw is None or len(raw["tap"][0]) < 5:
        r = run_replay(a.min_alarms)
        raw = dict(worker=r["worker"], tap=r["tap"], http=r["rec"]["http"])
    segs = raw["worker"]
    fs = segs[0]["fs"]
    dev_h = sum(s["stop"] - s["start"] for s in segs) / 3600
    n_alarm = sum(len(s["alarms"]) for s in segs)
    rate = n_alarm / dev_h

    win = [(s["pace_t0"], s["t_end"]) for s in segs]
    inw = lambda t: any(a0 <= t <= a1 for a0, a1 in win)
    cnt, size, wire = Counter(), defaultdict(int), defaultdict(int)
    for t, topic, n, q, kind in raw["tap"]:
        k = topic.split("/")[-1]
        if k in ("alarm", "heartbeat") and not inw(t) or k == "conn":
            continue
        if k == "incident":
            k = f"incident:{kind}"
        cnt[k] += 1
        size[k] += n
        wire[k] += mqtt_wire(topic, n, q)
    avg = lambda d, k: d[k] / cnt[k] if cnt[k] else 0

    hb_h = cnt["heartbeat"] / dev_h
    alarm_b, alarm_w = avg(size, "alarm"), avg(wire, "alarm")
    n_inc = sum(v for k, v in cnt.items() if k.startswith("incident:seizure"))
    inc_b = sum(v for k, v in size.items() if k.startswith("incident:seizure"))
    inc_w = sum(v for k, v in wire.items() if k.startswith("incident:seizure"))
    inc_per_alarm = n_inc / max(n_alarm, 1)

    summ_fixed = len(m.Summary("x", t_start=0.0, t_end=3600.0, thresholds=[float(x) for x in SHADOW_THRESHOLDS],
                                edges=[[] for _ in SHADOW_THRESHOLDS], threshold=0.62).to_json())
    summ_edges_h = max(0.0, (avg(size, "summary") - summ_fixed) / EDGE_BYTES) * len(segs) / dev_h
    summ_hour = round(summ_fixed + summ_edges_h * EDGE_BYTES)
    fb = len(m.Feedback("x", incident_id="0" * 12, label="true", by="caregiver").to_json())

    cloud = defaultdict(list)
    for key, (t0, t1, n) in raw["http"].items():
        kind, body = key.split("|", 1)
        cloud[kind].append(len(json.dumps({"kind": kind, "body": body})))
    http_per = lambda payload: payload + HTTP_REQ_HDR + HTTP_RESP
    cloud_inc = sum(cloud["incident"]) / max(len(cloud["incident"]), 1)
    cloud_inc_per_alarm = len(cloud["incident"]) / max(n_alarm, 1)

    def hour(alarms_h):
        inc_n = alarms_h * inc_per_alarm
        rows = [
            ("patch -> broker", "heartbeat", hb_h * avg(size, "heartbeat"), hb_h * avg(wire, "heartbeat")),
            ("patch -> broker", "summary (1/h)", summ_hour, mqtt_wire("patient/xxxxxx/summary", summ_hour, 1)),
            ("patch -> broker", "alarm", alarms_h * alarm_b, alarms_h * alarm_w),
            ("gateway -> broker", "incident", inc_n * inc_b / max(n_inc, 1), inc_n * inc_w / max(n_inc, 1)),
            ("gateway -> cloud", "summary (1/h)", summ_hour + 40, http_per(summ_hour + 40)),
            ("gateway -> cloud", "incident", alarms_h * cloud_inc_per_alarm * cloud_inc,
             alarms_h * cloud_inc_per_alarm * http_per(cloud_inc)),
            ("gateway -> cloud", "feedback (1 per incident)", inc_n * fb * 1.1, inc_n * http_per(fb * 1.1)),
        ]
        return [dict(link=l, message=k, payload_B_h=round(p), wire_B_h=round(w)) for l, k, p, w in rows]

    scen = {"idle (0 alarms/h)": hour(0.0), f"replay rate ({rate:.1f} alarms/h)": hour(rate), "1 alarm/h": hour(1.0)}
    raw_h = RAW_BYTES_H(fs)
    out = dict(device_hours=round(dev_h, 2), alarms=n_alarm, alarms_per_h=round(rate, 2), counts=dict(cnt),
               mean_payload_B={k: round(avg(size, k), 1) for k in cnt}, incident_publishes_per_alarm=round(inc_per_alarm, 2),
               raw_eeg_B_per_h=raw_h, scenarios={}, assumptions=dict(
                   http_headers_B=[HTTP_REQ_HDR, HTTP_RESP], edge_B=EDGE_BYTES,
                   note="replay segments are seizure-adjacent, so the alarm rate is higher than in daily life; "
                        "use the idle and per-alarm numbers to extrapolate; summary size depends on alarm rate; "
                        "TCP/IP framing and TLS not included"))
    for name, rows in scen.items():
        tot_p, tot_w = sum(r["payload_B_h"] for r in rows), sum(r["wire_B_h"] for r in rows)
        out["scenarios"][name] = dict(rows=rows, total_payload_B_h=tot_p, total_wire_B_h=tot_w,
                                      vs_raw_eeg_percent=round(100 * tot_w / raw_h, 3))
        print(f"\n== {name}")
        table(rows, ["link", "message", "payload_B_h", "wire_B_h"])
        print(f"total payload {tot_p} B/h, wire {tot_w} B/h = {tot_w / 1024:.1f} KB/h "
              f"({100 * tot_w / raw_h:.2f} % of raw EEG {raw_h / 1e6:.2f} MB/h; {raw_h / max(tot_w, 1):.0f}x smaller)")
    print(f"\nreplay: {dev_h:.1f} device h, {n_alarm} alarms ({rate:.1f}/h), {n_inc} seizure incident messages "
          f"({inc_per_alarm:.2f} per alarm), mean sizes {out['mean_payload_B']}")
    save("bandwidth", out, [dict(scenario=n, **r) for n, v in out["scenarios"].items() for r in v["rows"]])


if __name__ == "__main__":
    main()
