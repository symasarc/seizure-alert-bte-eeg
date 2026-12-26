"""E11 (part 2): scores the saved cross-validation predictions of e11_cv.py on the 29 official validation patients only.
Same rules as e11_cv.py: 6-of-10 alarm rule, threshold of the fold, then the online caregiver-feedback threshold.
Needs results/e11_cv_<date>/ and results/e11_cv_6f_<date>/ with their test_preds_fold*.joblib files (written by e11_cv.py).
Output: results/e11_val29/summary.json
Usage: python experiments/e11_val29.py"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from e1_patch import sz_of
from e3_personal import run_key
from seizure_iot import config
from seizure_iot import feature_cache as cache
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n

TG = np.round(np.arange(0.1, 0.96, 0.02), 2)
FB_FA, MIN_H, KN = 5, 2, (6, 10)


def load_index():
    idx = {}
    for p in sorted((config.FEATURES / "seizeit2").glob("*/*.npz")):
        m = cache.read_meta(p)
        if m["split"] == "val":
            r = (m["subject"], m["run"])
            idx[r] = dict(dur=m["duration_s"],
                          ref=np.array([[s.onset, s.offset] for s in sz_of(r)], float).reshape(-1, 2))
    return idx


def score(run, idx):
    fold_thr = json.load(open(run / "summary.json"))["thresholds"]
    pred, generic = {}, {}
    for k, t in enumerate(fold_thr):
        for r, v in joblib.load(run / f"test_preds_fold{k}.joblib").items():
            if r in idx:
                pred[r], generic[r] = v, t
    assert set(pred) == set(idx), "missing recordings"

    def result(r, th):
        p, t = pred[r]
        ev = events_from_decisions(k_of_n(p >= th, *KN), t) if len(p) else np.zeros((0, 2))
        return any_overlap(idx[r]["ref"], ev, idx[r]["dur"])

    grid = {(r, t): result(r, t) for r in idx for t in TG}
    patients, feedback = {}, dict(generic)
    for r in idx:
        patients.setdefault(r[0], []).append(r)
    for runs in patients.values():
        runs.sort(key=lambda r: run_key(r[1]))
        hours = 0.0
        for i, r in enumerate(runs):
            if hours >= MIN_H and i:
                past = runs[:i]
                ok = [t for t in TG if sum(grid[q, t]["fp"] for q in past) / hours <= FB_FA]
                th = ok[0] if ok else TG[-1]
                n = sum(len(idx[q]["ref"]) for q in past)
                if n:
                    caught = [t for t in TG if sum(int(grid[q, t]["detected"].sum()) for q in past) >= n]
                    th = min(th, caught[-1] if caught else TG[0])
                feedback[r] = th
            hours += idx[r]["dur"] / 3600
    out = {}
    for name, thr in (("generic", generic), ("feedback", feedback)):
        a = aggregate([result(r, thr[r]) for r in idx])
        out[name] = dict(sens=round(float(a["sens"]), 4), fa_per_h=round(float(a["fa_per_h"]), 3),
                         detected=int(a["tp"]), n_seizures=int(a["tp"] + a["fn"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=config.RESULTS, help="folder with the e11_cv runs")
    ap.add_argument("--out", type=Path, default=config.RESULTS / "e11_val29")
    args = ap.parse_args()
    idx = load_index()
    res = dict(patients=len({r[0] for r in idx}), recordings=len(idx),
               hours=round(sum(v["dur"] for v in idx.values()) / 3600, 1))
    for name, pattern in (("39_features", "e11_cv_2*"), ("6_features", "e11_cv_6f_2*")):
        run = sorted(args.results.glob(pattern))[-1]
        res[name] = dict(source=run.name, **score(run, idx))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
