# Feature cache: turns each recording into a table (one row per 1 s window: 39 features + labels) and stores it
# as project/data/features/seizeit2/<subject>/<run>.npz 
# Built once by scripts/build_features.py
# 1) Labels per window
# 2) extract_recording (read -> filter -> windows -> features -> labels)
# 3) save / load
# 4) sample_training_set (all seizure windows + a random sample of normal ones)
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import config, seizeit2
from .seizeit2 import Recording, seizure_group
from .signal_processing import StreamingFilter, StreamingWindower, design_sos, feature_names, features


# 1) Labels per window

VIGILANCE = {"awake": 0, "asleep": 1, "un": 2}
SZ_GROUP = {"FIA": 0, "FA": 1, "FBTC": 2, "OTHER": 3}
_EPS = 1e-9


def _merge_intervals(events):
    # Sorted, non-overlapping (onset, offset) intervals
    merged = []
    for on, off in sorted((e.onset, e.offset) for e in events):
        if merged and on <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], off)
        else:
            merged.append([on, off])
    return np.array(merged, float).reshape(-1, 2)


def window_labels(starts_s, length_s, events):
    # Labels for windows [t0, t0 + length_s):
    # y          1 if >= half the window is inside a seizure (or a seizure shorter than half a window lies fully inside)
    # sz_overlap fraction of the window covered by the most-overlapping seizure
    # sz_id      which seizure (-1 = none); vigilance / sz_group of that seizure (-1 = none)
    # artifact   True if the window touches an 'impd' (bad electrode contact) interval
    t0 = np.asarray(starts_s, np.float64)
    t1 = t0 + length_s
    n = len(t0)
    out = dict(y=np.zeros(n, np.int8), sz_overlap=np.zeros(n, np.float32), sz_id=np.full(n, -1, np.int16),
               artifact=np.zeros(n, bool), vigilance=np.full(n, -1, np.int8), sz_group=np.full(n, -1, np.int8))
    if not n:
        return out

    seizures = [e for e in events if e.kind == "seizure"]
    if seizures:
        on = np.array([e.onset for e in seizures])
        off = np.array([e.offset for e in seizures])
        overlap = np.clip(np.minimum(t1[:, None], off) - np.maximum(t0[:, None], on), 0, None)   # (windows, seizures) s
        half = 0.5 * length_s
        short = (off - on) < half
        positive = (overlap >= half - _EPS) | (short & (overlap >= off - on - _EPS))
        best = overlap.max(1)
        touched = best > _EPS
        which = np.where(positive, overlap + 1e6, overlap).argmax(1)   # prefer a seizure that makes it positive
        vig = np.array([VIGILANCE.get(e.vigilance, 2) for e in seizures], np.int8)
        grp = np.array([SZ_GROUP[seizure_group(e.label)] for e in seizures], np.int8)
        out.update(y=positive.any(1).astype(np.int8),
                   sz_overlap=np.minimum(best / length_s, 1).astype(np.float32),
                   sz_id=np.where(touched, which, -1).astype(np.int16),
                   vigilance=np.where(touched, vig[which], -1).astype(np.int8),
                   sz_group=np.where(touched, grp[which], -1).astype(np.int8))

    art = _merge_intervals([e for e in events if e.kind == "artifact"])
    if len(art):
        last = np.searchsorted(art[:, 0], t1, side="left") - 1          # last artifact starting before window end
        out["artifact"] = (last >= 0) & (art[np.maximum(last, 0), 1] > t0 + _EPS)
    return out


# 2) Extract one recording

FEATURE_VERSION = 1


def fingerprint_config(cfg, dataset, fs):
    # Settings that change the features; stored in each file.
    s, w, f = cfg.signal, cfg.window, cfg.features
    return dict(version=FEATURE_VERSION, fs=float(fs), band=list(s.band), order=s.filter_order,
                notch=s[f"notch_{dataset}"], length_s=w.length_s, hop_s=w.hop_s,
                bands={k: list(v) for k, v in f.bands.items()}, sef=f.sef)


def fingerprint(cfg, dataset, fs):
    # Short hash of the settings: if it changes, the cached table is outdated.
    return hashlib.sha1(json.dumps(fingerprint_config(cfg, dataset, fs), sort_keys=True).encode()).hexdigest()[:16]


def extract_recording(rec, cfg, block_s=1800):
    # One recording -> dict of arrays (one row per window) + meta. Reads the EDF in blocks of block_s seconds.
    fs, C = rec.fs, len(rec.channels)
    L, H = cfg.window.length_s, cfg.window.hop_s
    filt = StreamingFilter(design_sos(fs, cfg.signal.band, cfg.signal.filter_order, cfg.signal[f"notch_{rec.dataset}"]), C)
    win_filtered = StreamingWindower(fs, L, H, C)
    win_raw = StreamingWindower(fs, L, H, C)                 # unfiltered copy, only for raw_rms
    t0s, feats, rms = [], [], []
    for start in np.arange(0, rec.duration_s, block_s):
        x, _ = seizeit2.load_eeg(rec, start, start + block_s)
        if x.shape[1] == 0:
            break
        x = np.nan_to_num(x)
        t, w = win_filtered.push(filt.process(x))
        _, raw = win_raw.push(x)
        if len(t):
            t0s.append(t)
            feats.append(features(w, fs, cfg.features.bands, cfg.features.sef))
            r = raw.astype(np.float64)
            rms.append(np.sqrt(((r - r.mean(-1, keepdims=True)) ** 2).mean(-1)).astype(np.float32))

    names = feature_names(C, cfg.features.bands)
    t0 = np.concatenate(t0s) if t0s else np.zeros(0)
    out = dict(t0=t0.astype(np.float32),
               features=np.concatenate(feats) if feats else np.zeros((0, len(names)), np.float32),
               raw_rms=np.concatenate(rms) if rms else np.zeros((0, C), np.float32),
               **window_labels(t0, L, rec.events))
    out["meta"] = dict(dataset=rec.dataset, subject=rec.subject, run=rec.run, split=rec.split, montage=rec.montage,
                       channels=list(rec.channels), fs=float(fs), duration_s=float(rec.duration_s),
                       n_windows=len(t0), n_seizures=rec.n_seizures, feature_names=names,
                       fingerprint=fingerprint(cfg, rec.dataset, fs), config=fingerprint_config(cfg, rec.dataset, fs))
    return out


# 3) Save / load

def cache_path(rec):
    return config.FEATURES / rec.dataset / rec.subject / f"{rec.run}.npz"


def _path(rec_or_path):
    return Path(rec_or_path) if isinstance(rec_or_path, (str, os.PathLike)) else cache_path(rec_or_path)


def save(rec_or_path, out):
    """Write via a temp file, so an interrupted run never leaves a broken table."""
    p = _path(rec_or_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **{k: v for k, v in out.items() if k != "meta"}, meta=np.array(json.dumps(out["meta"])))
    os.replace(tmp, p)
    return p


def load(rec_or_path, columns=None):
    """Read a table; columns=None -> every array except meta."""
    with np.load(_path(rec_or_path)) as z:
        keys = columns or [k for k in z.files if k != "meta"]
        return {k: (json.loads(str(z[k])) if k == "meta" else z[k]) for k in keys}


def read_meta(path):
    return load(path, ["meta"])["meta"]


def is_valid(path, fingerprint):
    try:
        return read_meta(path)["fingerprint"] == fingerprint
    except Exception:
        return False


def iter_recordings(dataset, subjects=None, split=None, columns=None):
    """Yield (Recording, table) for every cached recording, optionally filtered by subject / split."""
    for p in sorted((config.FEATURES / dataset).glob("*/*.npz")):
        if subjects and p.parent.name not in subjects:
            continue
        m = read_meta(p)
        if split and m["split"] != split:
            continue
        rec = Recording(dataset, m["subject"], m["run"], p, m["fs"], m["duration_s"],
                        m["channels"], m["montage"], [], m["split"])
        yield rec, load(p, columns)


# ----- 4) Training sample -------------------------------------------------------------------------

def sample_training_set(dataset, subjects, neg_ratio, seed, drop_artifact=True, drop_ambiguous=True):
    # All seizure windows + round(neg_ratio * n_seizure_windows) normal windows, drawn uniformly from all eligible
    # normal windows of the selected recordings. Ambiguous = normal window that touches a seizure.
    # 1) which windows are usable positives / negatives in each recording
    recs, pos_masks, neg_masks = [], [], []
    for rec, a in iter_recordings(dataset, subjects, columns=["y", "artifact", "sz_overlap"]):
        ok = ~a["artifact"] if drop_artifact else np.ones(len(a["y"]), bool)
        neg = ok & (a["y"] == 0)
        if drop_ambiguous:
            neg &= a["sz_overlap"] == 0
        recs.append(rec)
        pos_masks.append(ok & (a["y"] == 1))
        neg_masks.append(neg)
    if not recs:
        return {}

    # 2) one uniform draw over all negatives of all recordings (numbered 0 .. total-1, recording after recording)
    n_neg = np.array([int(m.sum()) for m in neg_masks])
    first = np.concatenate([[0], np.cumsum(n_neg)])          # first global number of each recording
    n_pos = sum(int(m.sum()) for m in pos_masks)
    k = min(int(round(neg_ratio * n_pos)), int(first[-1]))
    picked = np.sort(np.random.default_rng(seed).choice(int(first[-1]), k, replace=False))

    # 3) load the chosen windows
    parts = []
    for j, rec in enumerate(recs):
        sel = pos_masks[j].copy()
        mine = picked[(picked >= first[j]) & (picked < first[j + 1])] - first[j]
        sel[np.flatnonzero(neg_masks[j])[mine]] = True
        a = load(rec.path, ["features", "y", "t0", "sz_group", "vigilance"])
        m = int(sel.sum())
        parts.append(dict(X=a["features"][sel], y=a["y"][sel], t0=a["t0"][sel], sz_group=a["sz_group"][sel],
                          vigilance=a["vigilance"][sel], subject=np.full(m, rec.subject), run=np.full(m, rec.run)))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
