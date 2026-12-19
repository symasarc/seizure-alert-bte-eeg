"""E13 (part 1): feature tables for alternative pre-processing, to compare with ours (0.5-40 Hz band-pass, 1 s hop).
Variants (all: causal Butterworth order 4, 50 Hz notch, 4 s windows, same 39 features and labels):
  b1_25  band 1-25 Hz   (SeizeIT2 paper, Bhagubai 2025)
  b1_20  band 1-20 Hz   (e-Glass, Zanetti 2025)
  b05_60 band 0.5-60 Hz (ChronoNet, Bhagubai 2025)
  h05    band 0.5-40 Hz, hop 0.5 s
Each EDF is read once and all variants are computed in the same pass.
Output: project/data/features_e13/<variant>/seizeit2/<subject>/<run>.npz (same format as the main cache).
Usage: python experiments/e13_build.py [--jobs 6]"""
import argparse
import time

import numpy as np
from joblib import Parallel, delayed

from seizure_iot import config, seizeit2
from seizure_iot import feature_cache as cache
from seizure_iot.config import load_config
from seizure_iot.signal_processing import StreamingFilter, StreamingWindower, design_sos, features

VARIANTS = {"b1_25": ([1, 25], 1.0), "b1_20": ([1, 20], 1.0), "b05_60": ([0.5, 60], 1.0), "h05": ([0.5, 40], 0.5)}
ROOT = config.DATA / "features_e13"
BLOCK_S = 1800


def out_path(variant, rec):
    return ROOT / variant / "seizeit2" / rec.subject / f"{rec.run}.npz"


def build(rec):
    t = time.time()
    todo = {v: p for v, p in VARIANTS.items() if not out_path(v, rec).exists()}
    if not todo:
        return rec, 0.0, "cached"
    cfg = load_config()
    fs, C, L = rec.fs, len(rec.channels), cfg.window.length_s
    state = {v: dict(filt=StreamingFilter(design_sos(fs, band, cfg.signal.filter_order, cfg.signal.notch_seizeit2), C),
                     win=StreamingWindower(fs, L, hop, C), t0=[], F=[]) for v, (band, hop) in todo.items()}
    for start in np.arange(0, rec.duration_s, BLOCK_S):
        x, _ = seizeit2.load_eeg(rec, start, start + BLOCK_S)
        if x.shape[1] == 0:
            break
        x = np.nan_to_num(x)
        for s in state.values():
            t0, w = s["win"].push(s["filt"].process(x))
            if len(t0):
                s["t0"].append(t0)
                s["F"].append(features(w, fs, cfg.features.bands, cfg.features.sef))
    for v, s in state.items():
        t0 = np.concatenate(s["t0"]) if s["t0"] else np.zeros(0)
        out = dict(t0=t0.astype(np.float32),
                   features=np.concatenate(s["F"]) if s["F"] else np.zeros((0, 39), np.float32),
                   **cache.window_labels(t0, L, rec.events))
        out["meta"] = dict(dataset="seizeit2", subject=rec.subject, run=rec.run, split=rec.split, montage=rec.montage,
                           channels=list(rec.channels), fs=float(fs), duration_s=float(rec.duration_s),
                           n_windows=len(t0), n_seizures=rec.n_seizures, fingerprint=f"e13-{v}",
                           band=VARIANTS[v][0], hop_s=VARIANTS[v][1])
        cache.save(out_path(v, rec), out)
    return rec, time.time() - t, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    recs = seizeit2.list_recordings()
    print(f"{len(recs)} recordings, variants {list(VARIANTS)}", flush=True)
    t_all = time.time()
    res = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(build)(r) for r in recs)
    for i, (rec, sec, st) in enumerate(res, 1):
        if i % 50 == 0 or i == len(recs):
            print(f"[{i}/{len(recs)}] {time.time() - t_all:6.0f}s  last {rec.subject}/{rec.run} {st} {sec:.0f}s", flush=True)
    print("done", round(time.time() - t_all), "s")


if __name__ == "__main__":
    main()
