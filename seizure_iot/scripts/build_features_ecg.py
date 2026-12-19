"""ECG (chest Sensor Dot) heart-rate features at the same window times as the EEG v1 cache (SeizeIT2).
R peaks: causal 5-20 Hz band-pass, squared derivative, 150 ms integration, peaks with 0.3 s refractory and adaptive height.
Per window end T: hr10, hr30, log rmssd30, rr_cv30, valid beat fraction 30 s, n beats 10 s, log ECG rms (4 s).
Missing ECG -> NaN (LightGBM handles it). Output: data/features_ecg/seizeit2/<subject>/<run>.npz (t0, X)."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyedflib
from scipy import signal

from seizure_iot import config
from seizure_iot import feature_cache as cache

OUT = config.DATA / "features_ecg" / "seizeit2"
NAMES = ["hr10", "hr30", "log_rmssd30", "rr_cv30", "valid_frac30", "n_beats10", "ecg_log_rms"]
EPS = 1e-9


def r_peaks(x, fs):
    sos = signal.butter(3, [5, 20], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, x)
    e = np.convolve(np.diff(y, prepend=y[0]) ** 2, np.ones(int(0.15 * fs)) / int(0.15 * fs), mode="same")
    win = int(10 * fs)
    n = len(e) // win * win
    ref = np.percentile(e[:n].reshape(-1, win), 98, axis=1) if n else np.array([e.max()])
    thr = np.repeat(ref, win)
    thr = np.concatenate([thr, np.full(len(e) - len(thr), ref[-1])]) * 0.3
    pk, _ = signal.find_peaks(e, distance=int(0.3 * fs))
    return pk[e[pk] > thr[pk]] / fs


def window_feats(beats, ends, x, fs):
    n = len(ends)
    out = np.full((n, len(NAMES)), np.nan, np.float32)
    if len(beats) < 3:
        return out
    rr = np.diff(beats)
    tb = beats[1:]
    ok = (rr > 0.3) & (rr < 2.0)
    c_ok = np.concatenate([[0], np.cumsum(ok)])
    c_rr = np.concatenate([[0], np.cumsum(np.where(ok, rr, 0))])
    c_rr2 = np.concatenate([[0], np.cumsum(np.where(ok, rr * rr, 0))])
    d = np.diff(rr)
    dok = ok[1:] & ok[:-1]
    c_d2 = np.concatenate([[0], np.cumsum(np.where(dok, d * d, 0))])
    c_dn = np.concatenate([[0], np.cumsum(dok)])

    def rng(W):
        i0 = np.searchsorted(tb, ends - W)
        i1 = np.searchsorted(tb, ends, side="right")
        return i0, i1

    i0, i1 = rng(10)
    k10 = c_ok[i1] - c_ok[i0]
    out[:, 0] = np.where(k10 >= 3, 60 * k10 / np.maximum(c_rr[i1] - c_rr[i0], EPS), np.nan)
    out[:, 5] = i1 - i0
    i0, i1 = rng(30)
    k = c_ok[i1] - c_ok[i0]
    s = c_rr[i1] - c_rr[i0]
    m = s / np.maximum(k, 1)
    var = (c_rr2[i1] - c_rr2[i0]) / np.maximum(k, 1) - m * m
    out[:, 1] = np.where(k >= 5, 60 / np.maximum(m, EPS), np.nan)
    j0, j1 = np.maximum(i0 - 1, 0), np.maximum(i1 - 1, 0)
    dn = c_dn[j1] - c_dn[j0]
    out[:, 2] = np.where(dn >= 4, np.log(np.sqrt((c_d2[j1] - c_d2[j0]) / np.maximum(dn, 1)) + 1e-4), np.nan)
    out[:, 3] = np.where(k >= 5, np.sqrt(np.maximum(var, 0)) / np.maximum(m, EPS), np.nan)
    out[:, 4] = np.where(i1 - i0 > 0, k / np.maximum(i1 - i0, 1), 0)
    w = int(4 * fs)
    idx = (ends * fs).astype(np.int64)
    cs = np.concatenate([[0], np.cumsum((x - x.mean()) ** 2)])
    a, b = np.clip(idx - w, 0, len(x)), np.clip(idx, 0, len(x))
    out[:, 6] = np.log(np.sqrt((cs[b] - cs[a]) / np.maximum(b - a, 1)) + 1e-3)
    return out


def job(args):
    sub, run, v1_path = args
    out = OUT / sub / f"{run}.npz"
    if out.exists():
        return sub, run, "skip"
    t0 = cache.load(v1_path, ["t0"])["t0"]
    ends = t0.astype(np.float64) + 4.0
    f = next((config.SEIZEIT2 / sub / "ses-01" / "ecg").glob(f"*_run-{run}_ecg.edf"), None)
    X = np.full((len(t0), len(NAMES)), np.nan, np.float32)
    status = "missing"
    if f is not None and f.stat().st_size > 0 and len(t0):
        try:
            with pyedflib.EdfReader(str(f)) as r:
                fs = r.getSampleFrequency(0)
                x = r.readSignal(0).astype(np.float64)
            x = np.nan_to_num(x)
            X = window_feats(r_peaks(x, fs), ends, x, fs)
            status = "ok"
        except Exception as e:
            status = f"error {type(e).__name__}"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, t0=t0, X=X)
    return sub, run, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    items = []
    for p in sorted((config.FEATURES / "seizeit2").glob("*/*.npz")):
        m = cache.read_meta(p)
        items.append((m["subject"], m["run"], p))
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
