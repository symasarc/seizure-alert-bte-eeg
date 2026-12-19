"""E1c: give the patch causal context. Per feature: short EMA (10 s), long EMA (5 min) mean/var,
delta = short - long and z = delta / std_long. MCU cost: 4 x 39 floats state, a few ops per window.
Compares base vs +context for LightGBM and ExtraTrees; val curves with chance sensitivity."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.signal import lfilter
from sklearn.ensemble import ExtraTreesClassifier

from e1_patch import sz_of
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
SHORT_S, LONG_S, N_SHIFT, MAX_MEAN_EVENT_S = 10, 300, 3, 120
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def ema(x, tau):
    a = 1.0 / tau
    zi = (1 - a) * x[:1]
    return lfilter([a], [1, -(1 - a)], x, axis=0, zi=zi[None, :] if zi.ndim == 1 else zi)[0]


def context(F):
    if not len(F):
        return np.zeros((0, F.shape[1] * 4), np.float32)
    F = F.astype(np.float64)
    s, m = ema(F, SHORT_S), ema(F, LONG_S)
    v = ema((F - m) ** 2, LONG_S)
    d = s - m
    return np.hstack([s, d, d / np.sqrt(v + 1e-9), np.sqrt(v)]).astype(np.float32)


def main():
    cfg = load_config()
    rule = rule_of("seizeit2", cfg)
    out = config.RESULTS / f"e1c_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)
    tr, val = [], []
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        (tr if m["split"] == "train" else val).append(dict(path=p, rid=(m["subject"], m["run"]), dur=m["duration_s"]))

    lab = list(ThreadPoolExecutor(8).map(lambda r: cache.load(r["path"], ["y", "artifact", "sz_overlap"]), tr))
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = cfg.e1.neg_ratio * n_pos / n_neg

    def sample(args):
        r, a, seed = args
        z = cache.load(r["path"], ["features"])
        F = z["features"]
        g = np.random.default_rng(seed)
        pos = (a["y"] == 1) & ~a["artifact"]
        neg = (a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg)
        sel = pos | neg
        return np.hstack([F, context(F)])[sel], a["y"][sel]

    parts = list(ThreadPoolExecutor(8).map(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))]))
    X = np.vstack([p[0] for p in parts]).astype(np.float32)
    y = np.concatenate([p[1] for p in parts])
    del parts, lab
    pos_w = float((y == 0).sum() / max(y.sum(), 1))
    nb = 39
    log("sample", X.shape, "pos", int(y.sum()))

    for v in val:
        v["ref"] = np.array([[s.onset, s.offset] for s in sz_of(v["rid"])], float).reshape(-1, 2)
        v["shifts"] = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                r = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                r[:, 1] = np.maximum(r[:, 1], r[:, 0])
                v["shifts"].append(r)
            else:
                v["shifts"].append(v["ref"])

    def vload(v):
        z = cache.load(v["path"], ["features", "t0"])
        return np.hstack([z["features"], context(z["features"])]).astype(np.float32), z["t0"]

    T0s = [cache.load(v["path"], ["t0"])["t0"] for v in val]
    lg = dict(cfg.patch.lgbm)
    lg.pop("pos_weight", None)
    lg.update(n_jobs=12, verbose=-1, random_state=cfg.seed)
    et = dict(n_estimators=100, max_depth=10, min_samples_leaf=50, class_weight="balanced_subsample",
              n_jobs=12, random_state=cfg.seed)
    variants = {
        "lgbm_base": (lambda: LGBMClassifier(**lg, scale_pos_weight=pos_w), slice(0, nb)),
        "lgbm_ctx": (lambda: LGBMClassifier(**lg, scale_pos_weight=pos_w), slice(None)),
        "et_base": (lambda: ExtraTreesClassifier(**et), slice(0, nb)),
        "et_ctx": (lambda: ExtraTreesClassifier(**et), slice(None)),
    }
    grid = np.round(np.arange(0.2, 0.99, 0.02), 2)
    rows, info = [], {}
    for name, (mk, cols) in variants.items():
        t = time.time()
        mdl = mk().fit(X[:, cols], y)
        def pred(v):
            fx, _ = vload(v)
            return mdl.predict_proba(fx[:, cols])[:, 1] if len(fx) else np.zeros(0)

        probs = list(ThreadPoolExecutor(4).map(pred, val))
        if hasattr(mdl, "booster_"):
            imp = mdl.booster_.feature_importance("gain")
        else:
            imp = mdl.feature_importances_
        imp = imp / imp.sum()
        info[name] = dict(time_s=round(time.time() - t, 1), ctx_gain_share=float(imp[nb:].sum()))
        log(name, info[name])
        for thr in grid:
            real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
            for v, t0, p in zip(val, T0s, probs):
                ev = events_from_decisions(decide(p, thr, rule), t0 + cfg.window.length_s) if len(p) else np.zeros((0, 2))
                lens.append(ev[:, 1] - ev[:, 0])
                real.append(any_overlap(v["ref"], ev, v["dur"]))
                for k in range(N_SHIFT):
                    ch[k].append(any_overlap(v["shifts"][k], ev, v["dur"]))
            a = aggregate(real)
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            ln = np.concatenate(lens)
            rows.append(dict(model=name, thr=float(thr), sens=a["sens"], fa_per_h=a["fa_per_h"], chance_sens=cs,
                             excess_sens=a["sens"] - cs, mean_event_s=float(ln.mean()) if len(ln) else 0.0))
        pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)

    d = pd.DataFrame(rows)
    d = d[d.mean_event_s <= MAX_MEAN_EVENT_S]
    summ = []
    for name, g in d.groupby("model"):
        r = dict(model=name, **info[name])
        for fa in (5, 10, 16, 23):
            ok = g[g.fa_per_h <= fa]
            b = ok.loc[ok.sens.idxmax()] if len(ok) else None
            r[f"sens@{fa}"] = None if b is None else round(float(b.sens), 3)
            r[f"excess@{fa}"] = None if b is None else round(float(b.excess_sens), 3)
        summ.append(r)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    json.dump(info, open(out / "info.json", "w"), indent=1)
    log("summary\n" + pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
