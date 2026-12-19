"""E1b: patch model alternatives (boosting vs bagging) on the same training sample.
Val curves report real any-overlap sensitivity and chance sensitivity (seizures shifted to random positions)."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from e1_patch import sz_of
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
N_SHIFT = 3
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def models(cfg, pos_w):
    lg = dict(cfg.patch.lgbm)
    lg.pop("pos_weight", None)
    lg.update(n_jobs=12, verbose=-1, random_state=cfg.seed)
    tree = dict(max_depth=10, min_samples_leaf=50, class_weight="balanced_subsample", n_jobs=12, random_state=cfg.seed)
    return {
        "lgbm_base": LGBMClassifier(**lg, scale_pos_weight=pos_w),
        "lgbm_big": LGBMClassifier(**{**lg, "n_estimators": 300, "num_leaves": 31}, scale_pos_weight=pos_w),
        "rf": RandomForestClassifier(n_estimators=100, **tree),
        "extratrees": ExtraTreesClassifier(n_estimators=100, **tree),
    }


def n_nodes(m):
    if hasattr(m, "booster_"):
        return len(m.booster_.trees_to_dataframe())
    return int(sum(e.tree_.node_count for e in m.estimators_))


def main():
    cfg = load_config()
    rule = rule_of("seizeit2", cfg)
    out = config.RESULTS / f"e1b_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)

    tr_subs, val = set(), []
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        if m["split"] == "train":
            tr_subs.add(m["subject"])
        else:
            rid = (m["subject"], m["run"])
            ref = np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2)
            dur = m["duration_s"]
            shifts = []
            for _ in range(N_SHIFT):
                if len(ref) and dur > 1200:
                    r = (ref + rng.uniform(600, dur - 600)) % dur
                    r[:, 1] = np.maximum(r[:, 1], r[:, 0])
                    shifts.append(r)
                else:
                    shifts.append(ref)
            val.append(dict(path=p, ref=ref, shifts=shifts, dur=dur))
    S = cache.sample_training_set(DS, sorted(tr_subs), cfg.e1.neg_ratio, cfg.seed)
    X, y = S["X"].astype(np.float32), S["y"]
    pos_w = float((y == 0).sum() / max(y.sum(), 1))
    del S
    log("sample", len(y))

    feats = list(ThreadPoolExecutor(8).map(lambda v: cache.load(v["path"], ["features", "t0"]), val))
    grid = np.round(np.arange(0.02, 0.99, 0.02), 2)
    rows, sizes = [], {}
    for name, mdl in models(cfg, pos_w).items():
        t = time.time()
        mdl.fit(X, y)
        tf = time.time() - t
        probs = [mdl.predict_proba(z["features"])[:, 1] if len(z["t0"]) else np.zeros(0) for z in feats]
        sizes[name] = dict(nodes=n_nodes(mdl), fit_s=round(tf, 1), predict_s=round(time.time() - t - tf, 1))
        log(name, sizes[name])
        for thr in grid:
            real, ch = [], [[] for _ in range(N_SHIFT)]
            for v, z, p in zip(val, feats, probs):
                ev = events_from_decisions(decide(p, thr, rule), z["t0"] + cfg.window.length_s) if len(p) \
                    else np.zeros((0, 2))
                real.append(any_overlap(v["ref"], ev, v["dur"]))
                for k in range(N_SHIFT):
                    ch[k].append(any_overlap(v["shifts"][k], ev, v["dur"]))
            a = aggregate(real)
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            rows.append(dict(model=name, thr=float(thr), sens=a["sens"], fa_per_h=a["fa_per_h"],
                             chance_sens=cs, excess_sens=a["sens"] - cs))
        pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)

    d = pd.DataFrame(rows)
    summ = []
    for name, g in d.groupby("model"):
        r = dict(model=name, **sizes[name])
        for fa in (5, 11, 23):
            ok = g[g.fa_per_h <= fa]
            b = ok.loc[ok.sens.idxmax()] if len(ok) else None
            r[f"sens@{fa}"] = None if b is None else round(float(b.sens), 3)
            r[f"excess@{fa}"] = None if b is None else round(float(b.excess_sens), 3)
        summ.append(r)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    json.dump(sizes, open(out / "sizes.json", "w"), indent=1)
    log("summary\n" + pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
