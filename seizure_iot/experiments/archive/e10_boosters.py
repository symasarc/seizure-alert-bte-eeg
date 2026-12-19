"""E10: other boosting libraries for the patch and their ensemble (same 195 context features, same sample as E6).
Models: LightGBM (E6 setting), XGBoost (100 trees, depth 6), CatBoost (100 oblivious trees, depth 6), ExtraTrees (small).
Ensembles: mean of probabilities. Per model 5 subject folds (train OOF) + final; thresholds/k-of-n from train OOF,
val once; then E6 threshold feedback. Also model size (nodes)."""
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from e1c_context import context
from e3_personal import run_key
from e6_tune import CACHE, NEG_SCALE, build_index
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

N_SHIFT, MAX_MEAN_EVENT_S, FB_TARGET = 3, 120, 5
KN = [(6, 10), (8, 10)]
TG = np.round(np.arange(0.1, 0.96, 0.02), 2)
PRED = config.RESULTS / "e10_cache" / "preds.joblib"
ENSEMBLES = {"lgbm+xgb+cat": ["lgbm", "xgb", "cat"], "lgbm+cat": ["lgbm", "cat"], "all4": ["lgbm", "xgb", "cat", "et"]}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def make(kind, pw, seed, cfg):
    if kind == "lgbm":
        lg = dict(cfg.patch.lgbm)
        for k in ("pos_weight", "n_jobs"):
            lg.pop(k, None)
        return LGBMClassifier(**lg, verbose=-1, random_state=seed, n_jobs=12, scale_pos_weight=pw)
    if kind == "xgb":
        return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=pw, tree_method="hist", device="cuda", random_state=seed, n_jobs=12)
    if kind == "cat":
        return CatBoostClassifier(iterations=100, depth=6, learning_rate=0.15, scale_pos_weight=pw, random_seed=seed,
                                  task_type="GPU", verbose=0)
    return ExtraTreesClassifier(n_estimators=50, max_depth=8, min_samples_leaf=100, class_weight="balanced_subsample",
                                n_jobs=12, random_state=seed)


def n_nodes(kind, m):
    if kind == "lgbm":
        return len(m.booster_.trees_to_dataframe())
    if kind == "xgb":
        return len(m.get_booster().trees_to_dataframe())
    if kind == "cat":
        return int(m.tree_count_ * (6 + 2 ** 6))
    return int(sum(e.tree_.node_count for e in m.estimators_))


def main():
    cfg = load_config()
    out = config.RESULTS / f"e10_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    idx, fold_of = build_index(cfg)
    P = joblib.load(CACHE)
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]

    def fc(r):
        F = cache.load(idx[r]["path"], ["features"])["features"]
        return np.hstack([F, context(F)]).astype(np.float32) if len(F) else np.zeros((0, 195), np.float32)

    if PRED.exists():
        PR, sizes = joblib.load(PRED)
    else:
        lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
        n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
        n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
        p_neg = NEG_SCALE * cfg.e1.neg_ratio * n_pos / n_neg

        def sample(args):
            r, a, seed = args
            g = np.random.default_rng(seed)
            sel = ((a["y"] == 1) & ~a["artifact"]) | \
                  ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
            return fc(r)[sel], a["y"][sel].astype(np.int8), np.full(int(sel.sum()), fold_of[r[0]], np.int8)

        parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))], 6)
        X, y = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        sf = np.concatenate([p[2] for p in parts])
        del parts, lab
        pw = float((y == 0).sum() / y.sum())
        log("sample", X.shape)
        models, sizes = {}, {}
        for kind in ("lgbm", "xgb", "cat", "et"):
            for f in list(range(cfg.e1.cv_folds)) + [-1]:
                m = (sf != f) if f >= 0 else np.ones(len(y), bool)
                t = time.time()
                models[(kind, f)] = make(kind, pw, cfg.seed, cfg).fit(X[m], y[m])
                if f < 0:
                    sizes[kind] = dict(nodes=n_nodes(kind, models[(kind, f)]), fit_s=round(time.time() - t, 1))
            log(kind, "trained", sizes[kind])
        del X
        for (kind, f), m in models.items():
            if kind == "xgb":
                m.set_params(device="cpu", n_jobs=2)
            elif kind in ("lgbm", "et"):
                m.set_params(n_jobs=2)

        def pred(r):
            X1 = fc(r)
            f = -1 if idx[r]["split"] == "val" else fold_of[r[0]]
            if not len(X1):
                return r, {k: np.zeros(0, np.float32) for k in ("lgbm", "xgb", "cat", "et")}
            return r, {k: models[(k, f)].predict_proba(X1)[:, 1].astype(np.float32) for k in ("lgbm", "xgb", "cat", "et")}

        PR = dict(pmap(pred, list(idx), 6))
        PRED.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump((PR, sizes), PRED)
        joblib.dump({k: m for k, m in models.items() if k[1] == -1}, PRED.parent / "final_models.joblib")
    log("predictions ready", sizes)

    rng = np.random.default_rng(cfg.seed)
    shifts = {}
    for r in va:
        v, sh = idx[r], []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                q = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                q[:, 1] = np.maximum(q[:, 1], q[:, 0])
                sh.append(q)
            else:
                sh.append(v["ref"])
        shifts[r] = sh
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))

    def prob(var, r):
        if P[r] is None:
            return None, None
        ks = ENSEMBLES.get(var, [var])
        return np.mean([PR[r][k] for k in ks], 0), P[r]["t"]

    def ev(var, r, kn, th):
        p, t = prob(var, r)
        return np.zeros((0, 2)) if p is None else events_from_decisions(k_of_n(p >= th, *kn), t)

    def score(rids, var, kn, thr_of, chance=False):
        real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
        for r in rids:
            e = ev(var, r, kn, thr_of(r))
            lens.append(e[:, 1] - e[:, 0])
            real.append(any_overlap(idx[r]["ref"], e, idx[r]["dur"]))
            if chance:
                for j in range(N_SHIFT):
                    ch[j].append(any_overlap(shifts[r][j], e, idx[r]["dur"]))
        a = aggregate(real)
        ln = np.concatenate(lens)
        res = dict(sens=a["sens"], fa_per_h=a["fa_per_h"], mean_event_s=float(ln.mean()) if len(ln) else 0.0)
        if chance:
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            res.update(chance=cs, true_est=(a["sens"] - cs) / max(1 - cs, 1e-9))
        return res

    rows = []
    for var in ["lgbm", "xgb", "cat", "et"] + list(ENSEMBLES):
        grid = [(kn, th) for kn in KN for th in TG]
        res = pmap(lambda x: score(tr, var, x[0], lambda r, th=x[1]: th), grid, 8)
        O = pd.DataFrame([dict(k=kn[0], n=kn[1], t=th, **x) for (kn, th), x in zip(grid, res)])
        b = O[(O.fa_per_h <= 10) & (O.mean_event_s <= MAX_MEAN_EVENT_S)].sort_values("sens").iloc[-1]
        kn, t0 = (int(b.k), int(b.n)), float(b.t)
        rows.append(dict(model=var, mode="generic", kn=str(kn), t=t0, **score(va, var, kn, lambda r: t0, True)))
        stats = {}
        for r in va:
            for th in TG:
                a = any_overlap(idx[r]["ref"], ev(var, r, kn, th), idx[r]["dur"])
                stats[(r, th)] = (a["fp"], int(a["detected"].sum()), len(idx[r]["ref"]))
        per = {}
        for s, runs in pats.items():
            hist_h = 0.0
            for i, r in enumerate(runs):
                if hist_h >= 2 and i > 0:
                    past = runs[:i]
                    fa = {th: sum(stats[(q, th)][0] for q in past) / hist_h for th in TG}
                    nsz = sum(stats[(q, TG[0])][2] for q in past)
                    okf = [th for th in TG if fa[th] <= FB_TARGET]
                    t_fa = okf[0] if okf else TG[-1]
                    if nsz:
                        caught = [th for th in TG if sum(stats[(q, th)][1] for q in past) >= nsz]
                        per[r] = min(t_fa, caught[-1] if caught else TG[0])
                    else:
                        per[r] = t_fa
                hist_h += idx[r]["dur"] / 3600
        rows.append(dict(model=var, mode="feedback", kn=str(kn), t=t0,
                         **score(va, var, kn, lambda r: per.get(r, t0), True)))
        log(var, rows[-2]["sens"], rows[-2]["fa_per_h"], "| fb", rows[-1]["sens"], rows[-1]["fa_per_h"])
    R = pd.DataFrame(rows)
    R.to_csv(out / "final.csv", index=False)
    log("E10 (train-selected, val once)\n" + R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
