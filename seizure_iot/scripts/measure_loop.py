"""Step 11e: closed loop on the validation patients, 6-feature vs 39-feature model.
One recording per patient (default: most seizures among recordings of 2.5-8 h, so the cloud has >= 2 h of history),
each replayed with scripts/run_loop.py (cloud + gateway + patch + ground-truth caregiver) at maximum speed,
once per model. Output: results/measure/loop.json / loop.csv with alarms/h before and after personalization.
Example: python scripts/measure_loop.py --subjects sub-106 sub-110 --jobs 2
         python scripts/measure_loop.py --jobs 3                    (all 29 validation patients)
         python scripts/measure_loop.py --estimate                  (runtime estimate only)"""
import argparse
import json
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from measure_common import PY, SCRIPTS, Broker, OUT, save, table
from seizure_iot import config, seizeit2

MODELS = {"6f": "patch_trainonly.joblib", "39f": "patch_trainonly_39f.joblib"}
SPEED_EST = 60.0        # device seconds per wall second of one run (measured on the validation runs, see report)


def pick(subjects, min_h, max_h):
    out = {}
    for sub in subjects:
        recs = [r for r in seizeit2.list_recordings([sub]) if r.n_seizures]
        good = [r for r in recs if min_h <= r.hours <= max_h] or recs
        if good:
            out[sub] = max(good, key=lambda r: (r.n_seizures, -r.hours))
    return out


def run_one(rec, tag, model, host, port, speed, tmp):
    pid = f"L{rec.subject[4:]}{tag}"
    js = tmp / f"{pid}.json"
    t = time.time()
    p = subprocess.run([PY, str(SCRIPTS / "run_loop.py"), "--pid", pid, "--subject", rec.subject, "--run", rec.run,
                        "--speed", str(speed), "--host", host, "--port", str(port),
                        "--model", str(config.ARTIFACTS / model), "--json", str(js)],
                       capture_output=True, text=True)
    if not js.exists():
        return dict(subject=rec.subject, run=rec.run, model=tag, error=p.stderr[-400:])
    r = json.loads(js.read_text())
    r.update(tag=tag, wall_s=time.time() - t)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None, help="default: all validation subjects")
    ap.add_argument("--speed", type=float, default=0.0, help="0 = as fast as possible")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--min-hours", type=float, default=2.5)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--estimate", action="store_true")
    a = ap.parse_args()
    subs = a.subjects or [s for s in seizeit2.list_subjects() if seizeit2.split_of(s) == "val"]
    recs = pick(subs, a.min_hours, a.max_hours)
    hours = sum(r.hours for r in recs.values())
    runs = len(recs) * len(MODELS)
    est = hours * len(MODELS) * 3600 / SPEED_EST / a.jobs / 3600
    print(f"{len(recs)} patients, {hours:.1f} h of EEG per model, {runs} runs; estimate {est:.1f} h wall "
          f"({a.jobs} parallel jobs, {SPEED_EST:.0f} device s per wall s per run)")
    if a.estimate:
        table([dict(subject=s, run=r.run, hours=round(r.hours, 1), seizures=r.n_seizures) for s, r in recs.items()],
              ["subject", "run", "hours", "seizures"])
        return
    tmp = Path(tempfile.mkdtemp(prefix="meas_loop_"))
    t0 = time.time()
    with Broker() as br:
        jobs = [(r, tag, f) for r in recs.values() for tag, f in MODELS.items()]
        with ThreadPoolExecutor(a.jobs) as ex:
            res = list(ex.map(lambda j: run_one(j[0], j[1], j[2], "127.0.0.1", br.port, a.speed, tmp), jobs))
    ok = [r for r in res if "error" not in r]
    for r in res:
        if "error" in r:
            print("FAILED", r)
    rows = [dict(subject=r["subject"], run=r["run"], model=r["tag"], hours=round(r["hours"], 2),
                 seizures=r["n_seizures"], detected=r["detected"], personalized=r["personalized"],
                 rate_pre=round(r["rate_pre"], 1), rate_post=round(r["rate_post"], 1) if r["personalized"] else "",
                 final_threshold=r["thresholds"][-1] if r["thresholds"] else "", detected_post=r["detected_post"],
                 wall_s=round(r["wall_s"])) for r in ok]
    table(rows, list(rows[0])) if rows else None
    agg = {}
    for tag in MODELS:
        x = [r for r in ok if r["tag"] == tag]
        pers = [r for r in x if r["personalized"]]
        agg[tag] = dict(
            patients=len(x), personalized=len(pers), seizures=sum(r["n_seizures"] for r in x),
            detected=sum(r["detected"] for r in x),
            rate_pre_median=float(np.median([r["rate_pre"] for r in x])) if x else None,
            rate_pre_hour_weighted=sum(r["alarms_pre"] for r in x) / max(sum(r["hours_pre"] for r in x), 1e-9),
            rate_post_median=float(np.median([r["rate_post"] for r in pers])) if pers else None,
            rate_post_hour_weighted=sum(r["alarms_post"] for r in pers) / max(sum(r["hours_post"] for r in pers), 1e-9)
            if pers else None,
            rate_pre_same_patients=sum(r["alarms_pre"] for r in pers) / max(sum(r["hours_pre"] for r in pers), 1e-9)
            if pers else None,
            seizures_detected_after=sum(r["detected_post"] for r in pers))
    print()
    table([dict(model=k, **v) for k, v in agg.items()], ["model", "patients", "personalized", "seizures", "detected",
                                                         "rate_pre_median", "rate_post_median", "rate_pre_hour_weighted",
                                                         "rate_post_hour_weighted"])
    print(f"total wall {time.time() - t0:.0f} s for {sum(r['hours'] for r in ok):.1f} h of EEG")
    save("loop", dict(aggregate=agg, runs=res, wall_s=time.time() - t0, speed=a.speed, jobs=a.jobs), rows)


if __name__ == "__main__":
    main()
