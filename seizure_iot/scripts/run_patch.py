"""Run one simulated patch: replay a SeizeIT2 recording to the MQTT broker.
Example: python scripts/run_patch.py --pid p1 --subject sub-097 --run 01 --speed 60 --around-seizure"""
import argparse
import time

from seizure_iot import config, seizeit2
from seizure_iot.system import mqtt_auth
from seizure_iot.system.patch_node import PatchNode, recording_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--speed", type=float, default=60.0, help="x real time; 0 = as fast as possible")
    ap.add_argument("--start", type=float, default=0.0, help="start offset in recording (s)")
    ap.add_argument("--duration", type=float, default=None, help="seconds to replay")
    ap.add_argument("--around-seizure", action="store_true", help="start 10 min before the first seizure")
    ap.add_argument("--warmup", type=float, default=300.0, help="extra seconds replayed before --start, no alarms")
    mqtt_auth.add_broker_args(ap)
    a = ap.parse_args()
    rec = next(r for r in seizeit2.list_recordings([a.subject]) if r.run == a.run)
    start = a.start
    if a.around_seizure and rec.n_seizures:
        start = max(0.0, min(e.onset for e in rec.events if e.kind == "seizure") - 600)
    stop = None if a.duration is None else start + a.duration
    warm = min(a.warmup, start)
    log = config.RESULTS / f"patch_{a.pid}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    node = PatchNode(a.pid, rec.fs, a.host, a.port, speed=a.speed, log_path=log, warmup_s=warm,
                     **mqtt_auth.credentials(f"patch-{a.pid}"))
    node.start()
    print(f"patch {a.pid}: {rec.subject} run {rec.run}, {start:.0f}-{stop or rec.duration_s:.0f} s at {a.speed}x "
          f"(warm-up {warm:.0f} s), log {log}")
    try:
        ev = node.run(recording_source(rec, start - warm, stop))
    except KeyboardInterrupt:
        ev = node.events
    node.stop()
    n_al = sum(e["kind"] == "alarm" for e in ev)
    n_loc = sum(e["kind"] == "local_alarm" for e in ev)
    print(f"done: {n_al} alarms ({n_loc} local fallback)")


if __name__ == "__main__":
    main()
