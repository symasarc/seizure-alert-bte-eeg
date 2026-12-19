"""E2 with context patch: patch = LightGBM on 39 features + causal context (E1c), OOF on train / final on val.
Candidates (8-of-10) -> phone LightGBM on segment features (+ context at alarm). Val curves with chance sensitivity."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from e1c_context import context
from e2_pilot import seg_features
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
PATCH_THRS, WAITS, N_SHIFT = [0.3, 0.4, 0.5], [0, 10], 3
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e2_ctx_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)

    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"],
                        ref=np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2))
    tr_subs = sorted({k[0] for k, v in idx.items() if v["split"] == "train"})
    nsz = {s: sum(len(v["ref"]) for k, v in idx.items() if k[0] == s) for s in tr_subs}
    fold_of = make_folds(tr_subs, nsz, cfg.e1.cv_folds)
    for rid, v in idx.items():
        v["shifts"] = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                r = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                r[:, 1] = np.maximum(r[:, 1], r[:, 0])
                v["shifts"].append(r)
            else:
                v["shifts"].append(v["ref"])

    tr = [r for r, v in idx.items() if v["split"] == "train"]
    lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = cfg.e1.neg_ratio * n_pos / n_neg

    def sample(args):
        rid, a, seed = args
        F = cache.load(idx[rid]["path"], ["features"])["features"]
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        return np.hstack([F, context(F)])[sel].astype(np.float32), a["y"][sel], np.full(int(sel.sum()), fold_of[rid[0]])

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))])
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    sf = np.concatenate([p[2] for p in parts])
    del parts, lab
    lg = dict(cfg.patch.lgbm)
    lg.pop("pos_weight", None)
    lg.update(n_jobs=4, verbose=-1, random_state=cfg.seed, scale_pos_weight=float((y == 0).sum() / y.sum()))
    folds = list(range(cfg.e1.cv_folds)) + [-1]
    models = dict(zip(folds, pmap(lambda f: LGBMClassifier(**lg).fit(X[sf != f] if f >= 0 else X,
                                                                      y[sf != f] if f >= 0 else y), folds, 3)))
    for m in models.values():
        m.set_params(n_jobs=2)
    del X
    log("patch models trained")

    def run(rid):
        info = idx[rid]
        z = cache.load(info["path"], ["features", "t0"])
        F = z["features"]
        if not len(F):
            return []
        FC = np.hstack([F, context(F)]).astype(np.float32)
        p = models[-1 if info["split"] == "val" else fold_of[rid[0]]].predict_proba(FC)[:, 1]
        times = z["t0"] + L
        rows = []
        for pt in PATCH_THRS:
            d = decide(p, pt, rule)
            ev = events_from_decisions(d, times)
            st = np.flatnonzero(np.diff(np.concatenate([[0], d.astype(np.int8)])) == 1)
            for (on, off), i in zip(ev, st):
                hit = bool(len(info["ref"]) and ((info["ref"][:, 0] <= off) & (info["ref"][:, 1] >= on)).any())
                for w in WAITS:
                    j = min(i + w, len(F) - 1)
                    rows.append(dict(rid=rid, split=info["split"], pthr=pt, wait=w, on=on, off=off, y=int(hit),
                                     x=np.concatenate([seg_features(F, p, i, w), FC[j, 39:]]).astype(np.float32)))
        return rows

    cands = [r for rs in pmap(run, list(idx)) for r in rs]
    log("candidates", len(cands))

    def score(split, keep):
        real, ch = [], [[] for _ in range(N_SHIFT)]
        for rid, info in idx.items():
            if info["split"] != split:
                continue
            ev = np.array([[c["on"], c["off"]] for c, k in keep.get(rid, []) if k], float).reshape(-1, 2)
            real.append(any_overlap(info["ref"], ev, info["dur"]))
            for k in range(N_SHIFT):
                ch[k].append(any_overlap(info["shifts"][k], ev, info["dur"]))
        a = aggregate(real)
        return a["sens"], a["fa_per_h"], float(np.mean([aggregate(c)["sens"] for c in ch]))

    def group(cs, sc, t):
        g = {}
        for c, s in zip(cs, sc):
            g.setdefault(c["rid"], []).append((c, s >= t))
        return g

    rows, summary = [], []
    grid = np.round(np.concatenate([[0], np.arange(0.02, 0.2, 0.02), np.arange(0.2, 1.0, 0.05)]), 3)
    for pt in PATCH_THRS:
        for w in WAITS:
            C = [c for c in cands if c["pthr"] == pt and c["wait"] == w]
            trc = [c for c in C if c["split"] == "train"]
            vac = [c for c in C if c["split"] == "val"]
            Xtr, ytr = np.stack([c["x"] for c in trc]), np.array([c["y"] for c in trc])
            cf = np.array([fold_of[c["rid"][0]] for c in trc])
            prm = dict(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, scale_pos_weight=float((ytr == 0).sum() / max(ytr.sum(), 1)),
                       random_state=cfg.seed, verbose=-1, n_jobs=12)
            oof = np.zeros(len(trc))
            for f in range(cfg.e1.cv_folds):
                oof[cf == f] = LGBMClassifier(**prm).fit(Xtr[cf != f], ytr[cf != f]).predict_proba(Xtr[cf == f])[:, 1]
            pva = LGBMClassifier(**prm).fit(Xtr, ytr).predict_proba(np.stack([c["x"] for c in vac]))[:, 1]
            for t in grid:
                s_tr, f_tr, _ = score("train", group(trc, oof, t))
                s_va, f_va, c_va = score("val", group(vac, pva, t))
                rows.append(dict(pthr=pt, wait=w, phone_thr=float(t), train_sens=s_tr, train_fa_h=f_tr,
                                 val_sens=s_va, val_fa_h=f_va, val_chance=c_va, val_excess=s_va - c_va))
            d = pd.DataFrame([r for r in rows if r["pthr"] == pt and r["wait"] == w])
            for tgt in (5, 3):
                ok = d[d.train_fa_h <= tgt]
                sel = ok.loc[ok.train_sens.idxmax()]
                summary.append(dict(pthr=pt, wait=w, train_fa_target=tgt, phone_thr=float(sel.phone_thr),
                                    train_sens=float(sel.train_sens), val_sens=float(sel.val_sens),
                                    val_fa_h=float(sel.val_fa_h), val_excess=float(sel.val_excess)))
            log("done", pt, w, summary[-2], summary[-1])
            pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    log("summary\n" + pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
