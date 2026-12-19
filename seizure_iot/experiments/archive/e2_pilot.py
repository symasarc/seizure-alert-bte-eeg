"""E2 pilot: can a phone-side confirmer reject patch false alarms?
Patch (OOF on train, final on val) -> 8-of-10 candidate events -> phone LightGBM on a 30 s segment ending
`wait` s after the alarm (phone waits for more EEG) + 5 min pre-alarm baseline."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache
from seizure_iot.models.patch import PatchModel

DS = "seizeit2"
PATCH_THRS = [0.4, 0.5]
WAITS = [0, 10, 20, 30]
SEG_W, BASE_W = 30, 300
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, workers):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def seg_features(F, p, i, wait):
    end = min(i + wait, len(F) - 1)
    s = F[max(end - SEG_W + 1, 0):end + 1]
    b = F[max(i - SEG_W + 1 - BASE_W, 0):max(i - SEG_W + 1, 0)]
    b = b if len(b) else s
    ps = p[max(end - SEG_W + 1, 0):end + 1]
    return np.concatenate([s.mean(0), s.std(0), s.max(0), s.min(0), s[-1] - s[0],
                           s.mean(0) - b.mean(0), (s.mean(0) - b.mean(0)) / (b.std(0) + 1e-6),
                           [ps.mean(), ps.max(), (ps >= 0.5).mean()]]).astype(np.float32)


def main():
    cfg = load_config()
    e = cfg.e1
    rule = rule_of("seizeit2", cfg)
    length_s = cfg.window.length_s
    out = config.RESULTS / f"e2_pilot_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)

    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        idx[(m["subject"], m["run"])] = dict(path=p, split=m["split"], dur=m["duration_s"])
    for k, v in idx.items():
        v["ref"] = np.array([[s.onset, s.offset] for s in sz_of(k)], float).reshape(-1, 2)
    tr_subs = sorted({k[0] for k, v in idx.items() if v["split"] == "train"})
    nsz = {s: sum(len(v["ref"]) for k, v in idx.items() if k[0] == s) for s in tr_subs}
    fold_of = make_folds(tr_subs, nsz, e.cv_folds)
    log("index", len(idx), "recordings")

    S = cache.sample_training_set(DS, tr_subs, e.neg_ratio, cfg.seed)
    sf = np.array([fold_of[s] for s in S["subject"]])
    folds = list(range(e.cv_folds)) + [-1]
    models = dict(zip(folds, pmap(lambda f: PatchModel(cfg).fit(S["X"][(sf != f) if f >= 0 else slice(None)],
                                                                 S["y"][(sf != f) if f >= 0 else slice(None)]), folds, 3)))
    for m in models.values():
        m.set_n_jobs(2)
    del S
    log("patch models trained")

    def run(rid):
        info = idx[rid]
        z = cache.load(info["path"], ["features", "t0"])
        F = z["features"]
        if not len(F):
            return []
        p = models[-1 if info["split"] == "val" else fold_of[rid[0]]].predict_proba(F)
        times = z["t0"] + length_s
        rows = []
        for pt in PATCH_THRS:
            d = decide(p, pt, rule)
            ev = events_from_decisions(d, times)
            starts = np.flatnonzero(np.diff(np.concatenate([[0], d.astype(np.int8)])) == 1)
            for (on, off), i in zip(ev, starts):
                hit = bool(len(info["ref"]) and ((info["ref"][:, 0] <= off) & (info["ref"][:, 1] >= on)).any())
                for w in WAITS:
                    rows.append(dict(rid=rid, split=info["split"], pthr=pt, wait=w, on=on, off=off, y=int(hit),
                                     x=seg_features(F, p, i, w)))
        return rows

    cands = [r for rs in pmap(run, list(idx), 8) for r in rs]
    log("candidates", len(cands))

    def score(split, pthr, keep):
        res = []
        for rid, info in idx.items():
            if info["split"] != split:
                continue
            ev = np.array([[c["on"], c["off"]] for c, k in keep.get(rid, []) if k], float).reshape(-1, 2)
            res.append(any_overlap(info["ref"], ev, info["dur"]))
        a = aggregate(res)
        return a["sens"], a["fa_per_h"]

    rows, summary = [], []
    grid = np.round(np.arange(0, 1.0001, 0.02), 2)
    for pt, w in [(pt, w) for pt in PATCH_THRS for w in WAITS]:
        C = [c for c in cands if c["pthr"] == pt and c["wait"] == w]
        tr = [c for c in C if c["split"] == "train"]
        va = [c for c in C if c["split"] == "val"]
        Xtr, ytr = np.stack([c["x"] for c in tr]), np.array([c["y"] for c in tr])
        cf = np.array([fold_of[c["rid"][0]] for c in tr])
        prm = dict(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.8, scale_pos_weight=float((ytr == 0).sum() / max(ytr.sum(), 1)),
                   random_state=cfg.seed, verbose=-1, n_jobs=8)
        oof = np.zeros(len(tr))
        for f in range(e.cv_folds):
            oof[cf == f] = LGBMClassifier(**prm).fit(Xtr[cf != f], ytr[cf != f]).predict_proba(Xtr[cf == f])[:, 1]
        ph = LGBMClassifier(**prm).fit(Xtr, ytr)
        pva = ph.predict_proba(np.stack([c["x"] for c in va]))[:, 1] if va else np.zeros(0)

        def group(cs, sc, t):
            g = {}
            for c, s in zip(cs, sc):
                g.setdefault(c["rid"], []).append((c, s >= t))
            return g

        for t in grid:
            s_tr, f_tr = score("train", pt, group(tr, oof, t))
            s_va, f_va = score("val", pt, group(va, pva, t))
            rows.append(dict(pthr=pt, wait=w, phone_thr=float(t), train_sens=s_tr, train_fa_h=f_tr, val_sens=s_va, val_fa_h=f_va))
        d = pd.DataFrame([r for r in rows if r["pthr"] == pt and r["wait"] == w])
        ok = d[d.train_sens >= 0.65]
        sel = ok.loc[ok.train_fa_h.idxmin()] if len(ok) else d.iloc[0]
        summary.append(dict(pthr=pt, wait=w, n_train_cand=len(tr), train_pos_frac=float(ytr.mean()), n_val_cand=len(va),
                            patch_only_val=score("val", pt, group(va, np.ones(len(va)), 0.5)),
                            selected_phone_thr=float(sel.phone_thr), val_sens=float(sel.val_sens),
                            val_fa_h=float(sel.val_fa_h)))
        log("summary", summary[-1])

    pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=float)
    log("out", out)


if __name__ == "__main__":
    main()
