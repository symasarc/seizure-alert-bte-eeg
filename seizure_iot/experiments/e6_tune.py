"""E6: three cheap system-level improvements on top of E5 (rules: eeg, ecg_confirm).
A  alarm rule k-of-n re-tuned jointly with thresholds (train OOF selection, val once)
B  incident merging: alarms closer than G s are one incident (system refractory); FA reported both ways
C  online feedback personalization on val: after every run the cloud re-picks the patient's threshold from all
   past feedback (alarm true/false + missed seizures): lowest threshold with past FA/h <= target, but not above
   the highest threshold that still caught every past seizure. Generic threshold until 2 h of history.
Predictions (train OOF + val) are cached in results/e6_cache/preds.joblib."""
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from e3_personal import run_key
from e4_ecg import load
from e5_final import rolling_mean
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap, merge_events
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

DS = "seizeit2"
CACHE = config.RESULTS / "e6_cache" / "preds.joblib"
N_SHIFT, MAX_MEAN_EVENT_S, NEG_SCALE = 3, 120, 0.5
KN = [(4, 5), (6, 10), (8, 10), (10, 15), (12, 15), (15, 20)]
MERGE = [0, 60, 120, 300]
T1 = np.round(np.arange(0.2, 0.91, 0.02), 2)
T2 = np.round(np.arange(0.2, 0.81, 0.1), 2)
FB_TARGETS = [3, 5, 8]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def build_index(cfg):
    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"],
                        ref=np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2))
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    subs = sorted({r[0] for r in tr})
    fold_of = make_folds(subs, {s: sum(len(idx[r]["ref"]) for r in tr if r[0] == s) for s in subs}, cfg.e1.cv_folds)
    return idx, fold_of


def predictions(cfg, idx, fold_of):
    if CACHE.exists():
        return joblib.load(CACHE)
    tr = [r for r, v in idx.items() if v["split"] == "train"]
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
        return XE[sel], XC[sel], a["y"][sel].astype(np.int8), np.full(int(sel.sum()), fold_of[r[0]], np.int8)

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))], 6)
    XE, XC = np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])
    y, sf = np.concatenate([p[2] for p in parts]), np.concatenate([p[3] for p in parts])
    del parts, lab
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, scale_pos_weight=float((y == 0).sum() / y.sum()))
    folds = list(range(cfg.e1.cv_folds)) + [-1]

    def fit(args):
        f, kind = args
        m = (sf != f) if f >= 0 else np.ones(len(y), bool)
        X = XE if kind == "e" else XC
        return (f, kind), LGBMClassifier(**lg, n_jobs=4).fit(X[m], y[m]).set_params(n_jobs=2)

    models = dict(pmap(fit, [(f, k) for f in folds for k in "ec"], 3))
    del XE, XC
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({k: v for k, v in models.items() if k[0] == -1}, CACHE.parent / "final_models.joblib")

    def pred(r):
        XE, XC, t0 = load(idx[r]["path"], r)
        f = -1 if idx[r]["split"] == "val" else fold_of[r[0]]
        if not len(t0):
            return r, None
        pc = models[(f, "c")].predict_proba(XC)[:, 1].astype(np.float32)
        return r, dict(t=(t0 + 4).astype(np.float32), pe=models[(f, "e")].predict_proba(XE)[:, 1].astype(np.float32),
                       pc10=rolling_mean(pc).astype(np.float32))

    P = dict(pmap(pred, list(idx), 6))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(P, CACHE)
    return P


def decide(rule, d, p):
    q = k_of_n(d["pe"] >= p["t1"], p["k"], p["n"])
    if rule == "eeg":
        return q, None
    return q & (d["pc10"] >= p["t2"]), q


def rec_events(rule, d, p, G):
    if d is None:
        return np.zeros((0, 2)), 0, 0
    dec, q = decide(rule, d, p)
    ev = events_from_decisions(dec, d["t"])
    if G and len(ev):
        ev = merge_events(ev, G)
    return ev, (0 if q is None else int(q.sum())), len(d["t"])


def main():
    cfg = load_config()
    out = config.RESULTS / f"e6_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    idx, fold_of = build_index(cfg)
    P = predictions(cfg, idx, fold_of)
    log("predictions ready")
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]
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

    def evaluate(rids, rule, p, G=0, chance=False, per=None):
        real, ch, lens, use, n = [], [[] for _ in range(N_SHIFT)], [], 0, 0
        for r in rids:
            ev, u, k = rec_events(rule, P[r], per.get(r, p) if per else p, G)
            use, n = use + u, n + k
            lens.append(ev[:, 1] - ev[:, 0])
            real.append(any_overlap(idx[r]["ref"], ev, idx[r]["dur"]))
            if chance:
                for j in range(N_SHIFT):
                    ch[j].append(any_overlap(shifts[r][j], ev, idx[r]["dur"]))
        a = aggregate(real)
        ln = np.concatenate(lens)
        res = dict(sens=a["sens"], fa_per_h=a["fa_per_h"], ecg_use=use / max(n, 1),
                   mean_event_s=float(ln.mean()) if len(ln) else 0.0)
        if chance:
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            res.update(chance=cs, excess=a["sens"] - cs)
        return res

    # A + B: grid on train OOF for each merge setting
    grid = [("eeg", dict(k=k, n=n, t1=t)) for k, n in KN for t in T1] + \
           [("ecg_confirm", dict(k=k, n=n, t1=t, t2=u)) for k, n in KN for t in T1[T1 <= 0.7] for u in T2]
    rows, chosen = [], {}
    for G in MERGE:
        res = pmap(lambda x: evaluate(tr, x[0], x[1], G), grid, 8)
        O = pd.DataFrame([dict(rule=a, G=G, **p, **r) for (a, p), r in zip(grid, res)])
        O.to_csv(out / f"oof_grid_G{G}.csv", index=False)
        for tgt in (10, 5):
            for rule in ("eeg", "ecg_confirm"):
                for kn_mode in ("8of10", "tuned"):
                    g = O[(O.rule == rule) & (O.fa_per_h <= tgt) & (O.mean_event_s <= MAX_MEAN_EVENT_S)]
                    if kn_mode == "8of10":
                        g = g[(g.k == 8) & (g.n == 10)]
                    b = g.sort_values(["sens", "ecg_use"], ascending=[False, True]).iloc[0]
                    p = {k: b[k] for k in ("k", "n", "t1", "t2") if k in b and not pd.isna(b[k])}
                    p["k"], p["n"] = int(p["k"]), int(p["n"])
                    v = evaluate(va, rule, p, G, chance=True)
                    v0 = evaluate(va, rule, p, 0) if G else v
                    chosen[(G, tgt, rule, kn_mode)] = p
                    rows.append(dict(G=G, fa_target=tgt, rule=rule, kn=kn_mode, params=str(p), train_sens=b.sens,
                                     train_fa=b.fa_per_h, val_sens=v["sens"], val_fa=v["fa_per_h"],
                                     val_fa_unmerged=v0["fa_per_h"], val_excess=v["excess"], ecg_use=v["ecg_use"]))
        log("G", G, "done")
    R = pd.DataFrame(rows)
    R.to_csv(out / "ab_final.csv", index=False)
    log("A+B (train-selected, val once)\n" + R.drop(columns=["params"]).round(3).to_string(index=False))

    # C: online feedback personalization on val
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))
    tgrid = np.round(np.arange(0.2, 0.95, 0.02), 2)
    prow = []
    for G in (0, 120):
        for rule in ("eeg", "ecg_confirm"):
            base = chosen[(G, 10, rule, "tuned")]
            stats = {}
            for s, runs in pats.items():
                for r in runs:
                    for t in tgrid:
                        ev, _, _ = rec_events(rule, P[r], {**base, "t1": t}, G)
                        a = any_overlap(idx[r]["ref"], ev, idx[r]["dur"])
                        stats[(r, t)] = (a["fp"], int(a["detected"].sum()), len(idx[r]["ref"]))
            for tgt in FB_TARGETS:
                per = {}
                for s, runs in pats.items():
                    hist_h = 0.0
                    for i, r in enumerate(runs):
                        if hist_h >= 2 and i > 0:
                            past = runs[:i]
                            fa = {t: sum(stats[(q, t)][0] for q in past) / hist_h for t in tgrid}
                            nsz = sum(stats[(q, tgrid[0])][2] for q in past)
                            ok_fa = [t for t in tgrid if fa[t] <= tgt]
                            t_fa = ok_fa[0] if ok_fa else tgrid[-1]
                            if nsz:
                                caught = [t for t in tgrid if sum(stats[(q, t)][1] for q in past) >= nsz]
                                t_sz = caught[-1] if caught else tgrid[0]
                                t_sel = min(t_fa, t_sz)
                            else:
                                t_sel = t_fa
                            per[r] = {**base, "t1": float(t_sel)}
                        hist_h += idx[r]["dur"] / 3600
                v = evaluate(va, rule, base, G, chance=True, per=per)
                prow.append(dict(G=G, rule=rule, target=tgt, **v))
            g = evaluate(va, rule, base, G, chance=True)
            prow.append(dict(G=G, rule=rule, target="generic", **g))
            log("C", G, rule, "done")
    PR = pd.DataFrame(prow)
    PR.to_csv(out / "c_feedback.csv", index=False)
    log("C feedback personalization (val, online)\n" + PR.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
