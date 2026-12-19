"""Extra patch features at the same window times as the v1 cache (SeizeIT2):
- the 39 v1 features on the last 2 s of each 4 s window (2 s window, same hop)
- per channel on 4 s: 9 fine-band log powers, spectral entropy, peak freq, SEF50,
  permutation entropy (order 3, delay 1 and 4), log Teager-Kaiser energy, log peak-to-peak, local-maxima rate
Output: data/features_v2/seizeit2/<subject>/<run>.npz with t0 (must equal v1) and X."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot import seizeit2
from seizure_iot.signal_processing import design_sos, features, StreamingFilter, StreamingWindower

OUT = config.DATA / "features_v2" / "seizeit2"
FINE = [(0.5, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 20), (20, 30), (30, 40)]
EPS = 1e-12
PER = [f"fine_{lo}_{hi}" for lo, hi in FINE] + ["spec_ent", "peak_f", "sef50", "pe_d1", "pe_d4", "log_tkeo",
                                                 "log_ptp", "lmax_rate"]


def names(base_names):
    return [f"w2_{n}" for n in base_names] + [f"ch{c}_{n}" for c in range(2) for n in PER]


def perm_entropy(x, d):
    a, b, c = x[..., :-2 * d], x[..., d:-d], x[..., 2 * d:]
    code = (a < b).astype(np.int8) + 2 * (b < c) + 4 * (a < c)
    p = np.stack([(code == k).mean(-1) for k in range(8)], -1)
    return -(p * np.log(p + EPS)).sum(-1) / np.log(6)


def extra(w, fs):
    x = w.astype(np.float64)
    x = x - x.mean(-1, keepdims=True)
    W = x.shape[-1]
    freqs = np.fft.rfftfreq(W, 1 / fs)
    P = np.abs(np.fft.rfft(x * np.hanning(W), axis=-1)) ** 2
    fine = np.stack([np.log(P[..., (freqs >= lo) & (freqs < hi)].sum(-1) + EPS) for lo, hi in FINE], -1)
    m = (freqs >= 0.5) & (freqs < 40)
    Pm, fm = P[..., m], freqs[m]
    pn = Pm / (Pm.sum(-1, keepdims=True) + EPS)
    sent = -(pn * np.log(pn + EPS)).sum(-1) / np.log(pn.shape[-1])
    peak = fm[np.argmax(Pm, -1)]
    sef50 = fm[np.argmax(np.cumsum(pn, -1) >= 0.5, -1)]
    tk = np.log(np.abs((x[..., 1:-1] ** 2 - x[..., :-2] * x[..., 2:]).mean(-1)) + EPS)
    ptp = np.log(x.max(-1) - x.min(-1) + EPS)
    d = np.diff(x, axis=-1)
    lmax = ((d[..., :-1] > 0) & (d[..., 1:] <= 0)).mean(-1)
    cols = [fine, sent[..., None], peak[..., None], sef50[..., None], perm_entropy(x, 1)[..., None],
            perm_entropy(x, 4)[..., None], tk[..., None], ptp[..., None], lmax[..., None]]
    return np.concatenate(cols, -1).reshape(len(x), -1)


def job(args):
    rec, cfg_overrides = args
    cfg = load_config()
    out = OUT / rec.subject / f"{rec.run}.npz"
    if out.exists():
        return rec.subject, rec.run, "skip"
    fs, C = rec.fs, len(rec.channels)
    L, H = cfg.window.length_s, cfg.window.hop_s
    filt = StreamingFilter(design_sos(fs, cfg.signal.band, cfg.signal.filter_order, cfg.signal.notch_seizeit2), C)
    wf = StreamingWindower(fs, L, H, C)
    half = int(round(2 * fs))
    t0s, xs = [], []
    start, block = 0.0, 1800
    while start < rec.duration_s:
        x, _ = seizeit2.load_eeg(rec, start, start + block)
        if x.shape[1] == 0:
            break
        t, w = wf.push(filt.process(np.nan_to_num(x)))
        if len(t):
            t0s.append(t)
            for s in range(0, len(w), 2048):
                ws = w[s:s + 2048]
                with np.errstate(all="ignore"):
                    f2 = features(ws[..., -half:], fs, cfg.features.bands, cfg.features.sef)
                    ex = extra(ws, fs)
                xs.append(np.nan_to_num(np.hstack([f2, ex]), nan=0, posinf=0, neginf=0).astype(np.float32))
        start += block
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = np.concatenate(t0s).astype(np.float32) if t0s else np.zeros(0, np.float32)
    X = np.vstack(xs) if xs else np.zeros((0, 39 + 2 * len(PER)), np.float32)
    np.savez(out, t0=t0, X=X)
    return rec.subject, rec.run, len(t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    recs = seizeit2.list_recordings()
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(job, [(r, None) for r in recs], chunksize=4)):
            if i % 100 == 0:
                print(f"[{time.time() - t:6.0f}s] {i}/{len(recs)} {r}", flush=True)
    print("done", time.time() - t, flush=True)


if __name__ == "__main__":
    main()
