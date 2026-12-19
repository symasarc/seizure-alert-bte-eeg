"""E4: EEG + ECG (heart rate) and where to fuse them.
eeg       : EEG module alone (39 + context)              -> current patch
ecg       : ECG module alone (7 HR features + context)
early     : one model on EEG + ECG features (fusion on a device: modules share features)
late_mean : separate EEG and ECG models, scores averaged (fusion on the phone: each module sends a score)
late_geo  : same, geometric mean
Val curves (all val recordings; ECG missing -> NaN) with chance sensitivity."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import sz_of
from e1c_context import context
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
ECG = config.DATA / "features_ecg" / "seizeit2"
N_SHIFT, MAX_MEAN_EVENT_S, NEG_SCALE = 3, 120, 0.5
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def ffill(X):
    X = X.copy()
    for j in range(X.shape[1]):
        c = X[:, j]
        ok = ~np.isnan(c)
        if not ok.any():
            continue
        idx = np.where(ok, np.arange(len(c)), 0)
        np.maximum.accumulate(idx, out=idx)
        c = c[idx]
        c[:np.argmax(ok)] = c[np.argmax(ok)]
        X[:, j] = c
    return X


def load(path, rid):
    z = cache.load(path, ["features", "t0"])
    E = np.load(ECG / rid[0] / f"{rid[1]}.npz")["X"]
    F = z["features"]
    if not len(F):
        return np.zeros((0, 195), np.float32), np.zeros((0, 35), np.float32), z["t0"]
    Ef = ffill(E)
    ectx = context(np.nan_to_num(Ef)) if not np.isnan(Ef).all() else np.full((len(E), 28), np.nan)
    ectx[np.isnan(Ef).any(1)] = np.nan
    return np.hstack([F, context(F)]).astype(np.float32), np.hstack([E, ectx]).astype(np.float32), z["t0"]


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e4_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)
    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"],
                        ref=np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2))
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]
    for rid in va:
        v = idx[rid]
        v["shifts"] = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                q = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                q[:, 1] = np.maximum(q[:, 1], q[:, 0])
                v["shifts"].append(q)
            else:
                v["shifts"].append(v["ref"])

    lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = NEG_SCALE * cfg.e1.neg_ratio * n_pos / n_neg

    def sample(args):
        r, a, seed = args
        XE, XC, _ = load(idx[r]["path"], r)
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        return XE[sel], XC[sel], a["y"][sel].astype(np.int8)

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))], 6)
    XE = np.vstack([p[0] for p in parts])
    XC = np.vstack([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    del parts, lab
    log("sample", XE.shape, XC.shape, "ecg missing frac", float(np.isnan(XC[:, 0]).mean()))
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, n_jobs=12, scale_pos_weight=float((y == 0).sum() / y.sum()))
    m_eeg = LGBMClassifier(**lg).fit(XE, y)
    m_ecg = LGBMClassifier(**lg).fit(XC, y)
    m_early = LGBMClassifier(**lg).fit(np.hstack([XE, XC]), y)
    names = [f"ecg_{n}" for n in ("hr10", "hr30", "log_rmssd30", "rr_cv30", "valid_frac30", "n_beats10", "log_rms")]
    imp = m_early.booster_.feature_importance("gain")
    log("early: ECG gain share", float(imp[195:].sum() / imp.sum()))
    del XE, XC
    for m in (m_eeg, m_ecg, m_early):
        m.set_params(n_jobs=2)

    def vpred(r):
        XE, XC, t0 = load(idx[r]["path"], r)
        if not len(t0):
            return r, None
        pe, pc = m_eeg.predict_proba(XE)[:, 1], m_ecg.predict_proba(XC)[:, 1]
        return r, dict(t=t0 + L, eeg=pe, ecg=pc, early=m_early.predict_proba(np.hstack([XE, XC]))[:, 1],
                       late_mean=(pe + pc) / 2, late_geo=np.sqrt(pe * pc), has_ecg=bool(~np.isnan(XC[:, 0]).all()))

    VP = dict(pmap(vpred, va, 6))
    log("val predicted; val recs with ECG", sum(1 for d in VP.values() if d and d["has_ecg"]), "/", len(va))
    grid = np.round(np.arange(0.1, 0.99, 0.02), 2)
    rows = []
    for name in ("eeg", "ecg", "early", "late_mean", "late_geo"):
        for thr in grid:
            real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
            for r in va:
                d = VP[r]
                ev = events_from_decisions(decide(d[name], thr, rule), d["t"]) if d else np.zeros((0, 2))
                lens.append(ev[:, 1] - ev[:, 0])
                real.append(any_overlap(idx[r]["ref"], ev, idx[r]["dur"]))
                for k in range(N_SHIFT):
                    ch[k].append(any_overlap(idx[r]["shifts"][k], ev, idx[r]["dur"]))
            a = aggregate(real)
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            ln = np.concatenate(lens)
            rows.append(dict(variant=name, thr=float(thr), sens=a["sens"], fa_per_h=a["fa_per_h"], chance_sens=cs,
                             excess_sens=a["sens"] - cs, mean_event_s=float(ln.mean()) if len(ln) else 0.0))
    d = pd.DataFrame(rows)
    d.to_csv(out / "curves.csv", index=False)
    d = d[d.mean_event_s <= MAX_MEAN_EVENT_S]
    summ = []
    for name, g in d.groupby("variant", sort=False):
        r = dict(variant=name)
        for fa in (3, 5, 10):
            ok = g[g.fa_per_h <= fa]
            b = ok.loc[ok.sens.idxmax()] if len(ok) else None
            r[f"sens@{fa}"] = None if b is None else round(float(b.sens), 3)
            r[f"excess@{fa}"] = None if b is None else round(float(b.excess_sens), 3)
        summ.append(r)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    log("summary\n" + pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
