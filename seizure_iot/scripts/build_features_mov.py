"""Movement (accelerometer/gyroscope, 25 Hz) features at the same window times as the EEG v1 cache (SeizeIT2).
Two modules: EEG Sensor Dot (prefix eeg_, same device as the EEG) and chest Sensor Dot (prefix chest_).
Per window end T (4 s window ending at t0+4, causal filters only, data up to T):
acc_lstd (log std |a|), acc_ldyn (log RMS of |a| high-passed >0.5 Hz), acc_lp18 (log power 1-8 Hz), acc_r18 (power 1-8 Hz / 0.5-12 Hz),
acc_fdom (dominant frequency 0.5-12 Hz), gyr_lrms (log RMS of norm of high-passed gyro), jerk (log mean |d|a|/dt|),
tilt (angle of <0.3 Hz gravity vs the first axis, deg), tilt_d30 (angle between gravity now and 30 s earlier, deg),
act30 (log RMS of dynamic acc over 30 s). Missing channels / missing / corrupt mov file -> NaN (LightGBM handles it).
Output: data/features_mov/seizeit2/<subject>/<run>.npz (t0, X, names, status)."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyedflib
from scipy import signal

from seizure_iot import config
from seizure_iot import feature_cache as cache

OUT = config.DATA / "features_mov" / "seizeit2"
BASE = ["acc_lstd", "acc_ldyn", "acc_lp18", "acc_r18", "acc_fdom", "gyr_lrms", "jerk", "tilt", "tilt_d30", "act30"]
MODULES = {"eeg": "EEG SD", "chest": "ECGEMG SD"}
NAMES = [f"{m}_{b}" for m in MODULES for b in BASE]
FS = 25.0
WIN, LONG = int(4 * FS), int(30 * FS)
EPS = 1e-6


def sos_run(sos, x, axis=-1):
    """Causal sosfilt, state initialised at the first sample (no start-up transient)."""
    zi = signal.sosfilt_zi(sos)
    if x.ndim == 1:
        return signal.sosfilt(sos, x, zi=zi * x[0])[0]
    return signal.sosfilt(sos, x, axis=1, zi=zi[:, None, :] * x[None, :, 0, None])[0]


def win_sum(x, idx, w):
    c = np.concatenate([[0], np.cumsum(x, dtype=np.float64)])
    a, b = np.clip(idx - w, 0, len(x)), np.clip(idx, 0, len(x))
    return c[b] - c[a], np.maximum(b - a, 1)


def angle(u, v):
    c = (u * v).sum(0) / np.maximum(np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0), 1e-12)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def module_feats(acc, gyr, idx):
    """acc: (3, N), gyr: (3, N) or None; idx: window end sample indices. Returns (len(idx), len(BASE))."""
    n = acc.shape[1]
    a = np.linalg.norm(acc, axis=0)
    hp = signal.butter(2, 0.5, btype="highpass", fs=FS, output="sos")
    lp = signal.butter(2, 0.3, btype="lowpass", fs=FS, output="sos")
    b18 = signal.butter(2, [1, 8], btype="bandpass", fs=FS, output="sos")
    b012 = signal.butter(2, [0.5, 12], btype="bandpass", fs=FS, output="sos")
    dyn = sos_run(hp, a)
    s, k = win_sum(a, idx, WIN)
    s2, _ = win_sum(a * a, idx, WIN)
    std = np.sqrt(np.maximum(s2 / k - (s / k) ** 2, 0))
    d, k = win_sum(dyn * dyn, idx, WIN)
    d30, k30 = win_sum(dyn * dyn, idx, LONG)
    p18, _ = win_sum(sos_run(b18, a) ** 2, idx, WIN)
    p012, _ = win_sum(sos_run(b012, a) ** 2, idx, WIN)
    if gyr is not None:
        g = sos_run(hp, gyr, axis=1)
        gs, _ = win_sum((g * g).sum(0), idx, WIN)
    jk, _ = win_sum(np.abs(np.diff(a, prepend=a[0])) * FS, idx, WIN)
    grav = sos_run(lp, acc, axis=1)
    out = np.empty((len(idx), len(BASE)), np.float32)
    out[:, 0] = np.log(std + EPS)
    out[:, 1] = np.log(np.sqrt(d / k) + EPS)
    out[:, 2] = np.log(p18 / k + EPS ** 2)
    out[:, 3] = p18 / np.maximum(p012, EPS ** 2)
    out[:, 5] = np.log(np.sqrt(gs / k) + EPS) if gyr is not None else np.nan
    out[:, 6] = np.log(jk / k + EPS)
    i1 = np.clip(idx - 1, 0, n - 1)
    i0 = np.clip(idx - 1 - LONG, 0, n - 1)
    out[:, 7] = angle(grav[:, i1], np.array([[1.0], [0], [0]]))
    out[:, 8] = angle(grav[:, i1], grav[:, i0])
    out[:, 9] = np.log(np.sqrt(d30 / k30) + EPS)
    nf = 256
    fr = np.fft.rfftfreq(nf, 1 / FS)
    band = (fr >= 0.5) & (fr <= 12)
    ok = (idx >= WIN) & (idx <= n)
    out[:, 4] = np.nan
    if ok.any():
        seg = np.lib.stride_tricks.sliding_window_view(dyn, WIN)[idx[ok] - WIN] * np.hanning(WIN)
        P = np.abs(np.fft.rfft(seg, nf, axis=1)) ** 2
        out[ok, 4] = fr[band][np.argmax(P[:, band], axis=1)]
    out[idx > n] = np.nan
    return out


def window_feats(sig, labels, ends):
    idx = np.round(ends * FS).astype(np.int64)
    blocks, bad = [], 0
    for pref in MODULES.values():
        try:
            acc = np.stack([sig[labels.index(f"{pref} ACC {c}")] for c in "XYZ"])
        except ValueError:
            blocks.append(np.full((len(idx), len(BASE)), np.nan, np.float32))
            bad += 1
            continue
        try:
            gyr = np.nan_to_num(np.stack([sig[labels.index(f"{pref} GYR {c}")] for c in "ABC"]))
        except ValueError:
            gyr = None
            bad += 0.5
        blocks.append(module_feats(np.nan_to_num(acc), gyr, idx))
    return np.hstack(blocks), bad


def job(args):
    sub, run, v1_path, redo = args
    out = OUT / sub / f"{run}.npz"
    if out.exists():
        if not redo or str(np.load(out)["status"]) == "ok":
            return sub, run, "skip"
    t0 = cache.load(v1_path, ["t0"])["t0"]
    ends = t0.astype(np.float64) + 4.0
    f = next((config.SEIZEIT2 / sub / "ses-01" / "mov").glob(f"*_run-{run}_mov.edf"), None)
    X = np.full((len(t0), len(NAMES)), np.nan, np.float32)
    status = "missing"
    if f is not None and f.stat().st_size > 0 and len(t0):
        try:
            with pyedflib.EdfReader(str(f)) as r:
                labels = [s.strip() for s in r.getSignalLabels()]
                assert all(abs(r.getSampleFrequency(i) - FS) < 1e-6 for i in range(len(labels))), "fs"
                sig = [r.readSignal(i).astype(np.float64) for i in range(len(labels))]
            n = min(len(s) for s in sig)
            X, bad = window_feats([s[:n] for s in sig], labels, ends)
            status = "ok" if not bad else f"partial missing_{bad}"
        except Exception as e:
            status = f"error {type(e).__name__}"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, t0=t0, X=X, names=np.array(NAMES), status=status)
    return sub, run, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--subjects", default="", help="comma-separated subjects (default: all)")
    ap.add_argument("--redo-missing", action="store_true", help="recompute existing outputs whose status is not ok")
    a = ap.parse_args()
    only = {s for s in a.subjects.split(",") if s}
    items = []
    for p in sorted((config.FEATURES / "seizeit2").glob("*/*.npz")):
        m = cache.read_meta(p)
        if not only or m["subject"] in only:
            items.append((m["subject"], m["run"], p, a.redo_missing))
    t = time.time()
    stats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, items, chunksize=4)):
            stats[r[2].split()[0]] = stats.get(r[2].split()[0], 0) + 1
            if i % 200 == 0:
                print(f"[{time.time() - t:6.0f}s] {i}/{len(items)} {r} {stats}", flush=True)
    print("done", time.time() - t, stats, flush=True)


if __name__ == "__main__":
    main()
