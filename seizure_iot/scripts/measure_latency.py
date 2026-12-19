"""Step 11a: per-hop alarm latency (p50 / p99) on validation recordings with seizures.
Path: patch alarm publish -> broker -> gateway receive -> incident publish -> broker -> caregiver receive,
and gateway outbox -> cloud ingest. All timestamps are perf_counter on one PC (no Wi-Fi hop, no clock skew).
Also reports the detection delay in device time (alarm time - seizure onset).
Example: python scripts/measure_latency.py --min-alarms 60 --speed 60"""
import argparse

from measure_common import TOL_S, run_replay, save, stats, table


def analyse(raw):
    rec = raw["rec"]
    hops = {k: [] for k in ("patch_to_gateway", "gateway_processing", "gateway_to_caregiver", "end_to_end",
                            "patch_puback_rtt", "gateway_to_cloud_ingest", "cloud_http_rtt")}
    rows, delays = [], []
    for seg in raw["worker"]:
        for al in seg["alarms"]:
            i = al["id"]
            if not (al["pub"] and i in rec["gw_rx"] and i in rec["inc_pub"] and i in rec["cg_rx"]):
                continue
            ms = lambda a, b: 1000 * (b - a)
            r = dict(subject=seg["subject"], run=seg["run"], t_dev=round(al["t_dev"], 1), id=i,
                     patch_to_gateway=ms(al["pub"], rec["gw_rx"][i]),
                     gateway_processing=ms(rec["gw_rx"][i], rec["inc_pub"][i]),
                     gateway_to_caregiver=ms(rec["inc_pub"][i], rec["cg_rx"][i]),
                     end_to_end=ms(al["pub"], rec["cg_rx"][i]),
                     patch_puback_rtt=ms(al["pub"], al["ack"]) if al["ack"] else None)
            rows.append(r)
            for k in ("patch_to_gateway", "gateway_processing", "gateway_to_caregiver", "end_to_end",
                      "patch_puback_rtt"):
                if r[k] is not None:
                    hops[k].append(r[k])
        for on, off in seg["seizures"]:
            first = [al["t_dev"] for al in seg["alarms"] if on - TOL_S <= al["t_dev"] <= off + TOL_S]
            if first:
                delays.append(min(first) - on)
    for key, t_put in rec["put"].items():
        if key.startswith("incident|") and key in rec["ingest"]:
            hops["gateway_to_cloud_ingest"].append(1000 * (rec["ingest"][key] - t_put))
            if key in rec["http"]:
                hops["cloud_http_rtt"].append(1000 * (rec["http"][key][1] - rec["http"][key][0]))
    return hops, rows, delays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-alarms", type=int, default=60)
    ap.add_argument("--speed", type=float, default=60.0, help="replay speed of the patch (x real time)")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    raw = run_replay(a.min_alarms, a.speed, a.model)
    hops, rows, delays = analyse(raw)
    n_alarm = sum(len(s["alarms"]) for s in raw["worker"])
    n_loc = sum(s["n_local"] for s in raw["worker"])
    dev_h = sum(s["stop"] - s["start"] for s in raw["worker"]) / 3600
    summ = {k: stats(v) for k, v in hops.items()}
    summ["detection_delay_device_s"] = stats(delays)
    meta = dict(segments=len(raw["worker"]), alarms=n_alarm, alarms_complete=len(rows), local_fallbacks=n_loc,
                device_hours=round(dev_h, 2), speed=a.speed, replay_wall_s=round(raw["wall_s"]),
                note="same-PC perf_counter clocks; no Wi-Fi / phone hop")
    save("replay_raw", dict(meta=meta, worker=raw["worker"], tap=raw["tap"], http={k: v for k, v in raw["rec"]["http"].items()}))
    save("latency", dict(meta=meta, summary=summ), rows)
    print(f"\n{meta['segments']} segments, {n_alarm} alarms ({len(rows)} complete), {dev_h:.1f} device hours, "
          f"{n_loc} local fallbacks, replay {raw['wall_s']:.0f} s")
    table([dict(hop=k, **v) for k, v in summ.items()], ["hop", "n", "mean", "p50", "p99", "max"])
    print("units: ms (detection_delay_device_s: device seconds after seizure onset)")


if __name__ == "__main__":
    main()
