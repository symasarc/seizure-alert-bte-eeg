"""E9: two refinements of the final design (patch = LightGBM + context, E6 cache).
S  learned alarm rule: a small 2nd-stage LightGBM reads the last 60 s of patch probabilities
   (means / maxima / fractions above 0.5 over 10-30-60 s, slope, run length) instead of the fixed 6-of-10 rule.
   Trained on train OOF probabilities (5 subject folds for its own OOF), thresholds from train, val once.
F  feedback fine-tuning (cloud): online over each val patient's runs. After every run the caregiver labels alarms
   (true/false) and reports missed seizures; the cloud adds DELTA trees to the generic patch model using the patient's
   false-alarm windows (negatives) and seizure windows (positives) mixed with generic data, then re-picks the
   patient's threshold on the history (as E6). Compared with E6 threshold-only feedback."""
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1c_context import context
from e3_personal import run_key
from e6_tune import CACHE, NEG_SCALE, build_index
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

N_SHIFT, MAX_MEAN_EVENT_S = 3, 120
BASE = dict(k=6, n=10, t=0.5)
TG = np.round(np.arange(0.1, 0.96, 0.02), 2)
FB_TARGET, MIX_N, DELTA_TREES, POOL_SHARE = 5, 200_000, 20, 0.3
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def roll(x, n, fn):
    c = np.concatenate([[0], np.cumsum(fn(x))])
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - n, 0)]) / np.minimum(i, n)


def rollmax(x, n):
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(x, n, origin=(n - 1) // 2, mode="nearest")


def traj_features(p):
    p = p.astype(np.float64)
    hi = (p >= 0.5).astype(np.float64)
    run = np.zeros(len(p))
    c = 0
    for i, h in enumerate(hi):
        c = c + 1 if h else 0
        run[i] = c
    cols = [p] + [roll(p, n, lambda v: v) for n in (10, 30, 60)] + [rollmax(p, n) for n in (10, 60)] + \
           [roll(hi, n, lambda v: v) for n in (10, 30, 60)] + [roll(p, 10, lambda v: v) - roll(p, 60, lambda v: v),
                                                                np.minimum(run, 120)]
    return np.stack(cols, 1).astype(np.float32)


def main():
    cfg = load_config()
    out = config.RESULTS / f"e9_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    idx, fold_of = build_index(cfg)
    P = joblib.load(CACHE)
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
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))

    def score(rids, ev_of, chance=False):
        real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
        for r in rids:
            ev = ev_of(r)
            lens.append(ev[:, 1] - ev[:, 0])
            real.append(any_overlap(idx[r]["ref"], ev, idx[r]["dur"]))
            if chance:
                for j in range(N_SHIFT):
                    ch[j].append(any_overlap(shifts[r][j], ev, idx[r]["dur"]))
        a = aggregate(real)
        ln = np.concatenate(lens)
        res = dict(sens=a["sens"], fa_per_h=a["fa_per_h"], mean_event_s=float(ln.mean()) if len(ln) else 0.0)
        if chance:
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            res.update(chance=cs, excess=a["sens"] - cs, true_est=(a["sens"] - cs) / max(1 - cs, 1e-9))
        return res

    def feedback_thresholds(prob_of, kn):
        """E6 rule on given per-run probabilities: per patient, after 2 h, lowest t with past FA <= target,
        capped by the highest t that still caught every past seizure."""
        stats = {}
        for r in va:
            pr, t = prob_of(r)
            for th in TG:
                ev = events_from_decisions(k_of_n(pr >= th, *kn), t) if pr is not None else np.zeros((0, 2))
                a = any_overlap(idx[r]["ref"], ev, idx[r]["dur"])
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
        return per

    rows = []
    # reference: E6 generic + threshold feedback
    pe = lambda r: (P[r]["pe"], P[r]["t"]) if P[r] is not None else (None, None)

    def ev_rule(prob_of, kn, thr_of):
        def f(r):
            pr, t = prob_of(r)
            if pr is None:
                return np.zeros((0, 2))
            return events_from_decisions(k_of_n(pr >= thr_of(r), *kn), t)
        return f

    kn0 = (BASE["k"], BASE["n"])
    rows.append(dict(variant="E6 generic", **score(va, ev_rule(pe, kn0, lambda r: BASE["t"]), True)))
    per = feedback_thresholds(pe, kn0)
    rows.append(dict(variant="E6 threshold feedback", **score(va, ev_rule(pe, kn0, lambda r: per.get(r, BASE["t"])), True)))
    log(rows[-2:])

    # ---- S: learned alarm rule
    TF = {r: traj_features(P[r]["pe"]) for r in idx if P[r] is not None}
    lab = dict(pmap(lambda r: (r, cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"])), list(idx), 8))
    g = np.random.default_rng(1)
    Xs, ys, fs = [], [], []
    for r in tr:
        if P[r] is None:
            continue
        z = lab[r]
        sel = ((z["y"] == 1) & ~z["artifact"]) | ((z["y"] == 0) & ~z["artifact"] & (z["sz_overlap"] == 0) &
                                                    (g.random(len(z["y"])) < 0.02))
        Xs.append(TF[r][sel]); ys.append(z["y"][sel]); fs.append(np.full(int(sel.sum()), fold_of[r[0]]))
    Xs, ys, fs = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs)
    prm = dict(n_estimators=50, num_leaves=7, learning_rate=0.1, verbose=-1, random_state=cfg.seed, n_jobs=8,
               scale_pos_weight=float((ys == 0).sum() / ys.sum()))
    PS = {}
    for f in list(range(cfg.e1.cv_folds)) + [-1]:
        m = LGBMClassifier(**prm).fit(Xs[fs != f] if f >= 0 else Xs, ys[fs != f] if f >= 0 else ys)
        for r in ([q for q in tr if fold_of[q[0]] == f] if f >= 0 else va):
            if P[r] is not None:
                PS[r] = m.predict_proba(TF[r])[:, 1]
    log("stacker trained", Xs.shape)
    ps = lambda r: (PS[r], P[r]["t"]) if P[r] is not None else (None, None)
    grid = [(kn, th) for kn in ((1, 1), (3, 5), (6, 10)) for th in TG]
    res = pmap(lambda x: score(tr, ev_rule(ps, x[0], lambda r, th=x[1]: th)), grid, 8)
    O = pd.DataFrame([dict(k=kn[0], n=kn[1], t=th, **x) for (kn, th), x in zip(grid, res)])
    b = O[(O.fa_per_h <= 10) & (O.mean_event_s <= MAX_MEAN_EVENT_S)].sort_values("sens").iloc[-1]
    knS, tS = (int(b.k), int(b.n)), float(b.t)
    rows.append(dict(variant=f"S stacker generic {knS} t={tS}", **score(va, ev_rule(ps, knS, lambda r: tS), True)))
    perS = feedback_thresholds(ps, knS)
    rows.append(dict(variant="S stacker + threshold feedback",
                     **score(va, ev_rule(ps, knS, lambda r: perS.get(r, tS)), True)))
    log(rows[-2:])

    # ---- F: feedback fine-tuning with delta trees
    gen = joblib.load(CACHE.parent / "final_models.joblib")[(-1, "e")]
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    n_pos = sum(int(((lab[r]["y"] == 1) & ~lab[r]["artifact"]).sum()) for r in tr)
    n_neg = sum(int(((lab[r]["y"] == 0) & ~lab[r]["artifact"] & (lab[r]["sz_overlap"] == 0)).sum()) for r in tr)
    p_take = MIX_N / (n_pos + NEG_SCALE * cfg.e1.neg_ratio * n_pos)
    p_neg = NEG_SCALE * cfg.e1.neg_ratio * n_pos / n_neg

    def mix_part(args):
        r, seed = args
        z = lab[r]
        gg = np.random.default_rng(seed)
        sel = (((z["y"] == 1) & ~z["artifact"]) | ((z["y"] == 0) & ~z["artifact"] & (z["sz_overlap"] == 0) &
                                                   (gg.random(len(z["y"])) < p_neg))) & (gg.random(len(z["y"])) < p_take)
        if not sel.any():
            return np.zeros((0, 195), np.float32), np.zeros(0, np.int8)
        F = cache.load(idx[r]["path"], ["features"])["features"]
        return np.hstack([F, context(F)])[sel].astype(np.float32), z["y"][sel].astype(np.int8)

    parts = pmap(mix_part, [(r, i) for i, r in enumerate(tr)], 6)
    Xm, ym = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    del parts
    log("mix", Xm.shape, int(ym.sum()))

    def patient(s):
        runs = pats[s]
        FC = {}
        for r in runs:
            F = cache.load(idx[r]["path"], ["features"])["features"]
            FC[r] = np.hstack([F, context(F)]).astype(np.float32) if len(F) else np.zeros((0, 195), np.float32)
        model, thr = gen, BASE["t"]
        pool_X, pool_y, hist, hist_h = [], [], [], 0.0
        out_ev = {}
        for r in runs:
            t = P[r]["t"] if P[r] is not None else np.zeros(0)
            pr = model.predict_proba(FC[r])[:, 1] if len(FC[r]) else np.zeros(0)
            ev = events_from_decisions(k_of_n(pr >= thr, *kn0), t) if len(pr) else np.zeros((0, 2))
            out_ev[r] = ev
            ref, z = idx[r]["ref"], lab[r]
            if len(pr):
                hit = ((ref[:, None, 0] <= ev[None, :, 1]) & (ref[:, None, 1] >= ev[None, :, 0])).any(0) \
                    if len(ref) else np.zeros(len(ev), bool)
                fa_win = np.zeros(len(t), bool)
                for (on, off) in ev[~hit]:
                    fa_win |= (t >= on) & (t <= off + 4)
                fa_win &= (z["y"] == 0)
                pos_win = (z["y"] == 1) & ~z["artifact"]
                if fa_win.any() or pos_win.any():
                    pool_X.append(FC[r][fa_win | pos_win])
                    pool_y.append(z["y"][fa_win | pos_win].astype(np.int8))
            hist.append(r)
            hist_h += idx[r]["dur"] / 3600
            if hist_h >= 2 and pool_X:
                PX, PY = np.vstack(pool_X), np.concatenate(pool_y)
                w = np.concatenate([np.ones(len(ym)), np.full(len(PY), POOL_SHARE * len(ym) / len(PY))])
                X2, y2 = np.vstack([Xm, PX]), np.concatenate([ym, PY])
                model = LGBMClassifier(**{**lg, "n_estimators": DELTA_TREES}, verbose=-1, random_state=cfg.seed, n_jobs=2,
                                       scale_pos_weight=float((y2 == 0).sum() / y2.sum()))
                model.fit(X2, y2, sample_weight=w, init_model=gen.booster_)
                hp = {q: (model.predict_proba(FC[q])[:, 1] if len(FC[q]) else np.zeros(0)) for q in hist}
                fa, caught, nsz = {}, {}, sum(len(idx[q]["ref"]) for q in hist)
                for th in TG:
                    nf = nd = 0
                    for q in hist:
                        e2 = events_from_decisions(k_of_n(hp[q] >= th, *kn0), P[q]["t"]) if len(hp[q]) else np.zeros((0, 2))
                        a = any_overlap(idx[q]["ref"], e2, idx[q]["dur"])
                        nf += a["fp"]
                        nd += int(a["detected"].sum())
                    fa[th], caught[th] = nf / hist_h, nd
                okf = [th for th in TG if fa[th] <= FB_TARGET]
                t_fa = okf[0] if okf else TG[-1]
                if nsz:
                    cs = [th for th in TG if caught[th] >= nsz]
                    thr = min(t_fa, cs[-1] if cs else TG[0])
                else:
                    thr = t_fa
        return out_ev

    EV = {}
    for d in pmap(patient, sorted(pats), 4):
        EV.update(d)
    rows.append(dict(variant="F delta-tree + threshold feedback", **score(va, lambda r: EV[r], True)))
    R = pd.DataFrame(rows)
    R.to_csv(out / "final.csv", index=False)
    log("E9 (val)\n" + R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
