"""E1d: artifact handling on the patch (context features from E1c, LightGBM).
A ctx            : baseline (artifact windows excluded from training, as before)
B ctx+art_neg    : labeled artifact windows added as negatives
C ctx+art_gate   : separate artifact detector (labeled artifact vs clean) suppresses decisions (Ingolfsson 2024 idea)
D ctx+hard_neg   : hard-negative mining - patch OOF false-positive windows added as negatives, retrain
Val curves with chance sensitivity (seizures shifted to random positions)."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from e1c_context import context
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
N_SHIFT, MAX_MEAN_EVENT_S, HARD_THR, HARD_CAP = 3, 120, 0.5, 500_000
GATE_THRS = [0.5, 0.7, 0.9]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def load_fc(path):
    z = cache.load(path, ["features", "t0", "y", "artifact", "sz_overlap"])
    F = z["features"]
    FC = np.hstack([F, context(F)]).astype(np.float32) if len(F) else np.zeros((0, F.shape[1] * 5), np.float32)
    return FC, z


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e1d_{time.strftime('%Y%m%d_%H%M%S')}"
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
    tr_subs = sorted({r[0] for r in tr})
    nsz = {s: sum(len(idx[r]["ref"]) for r in tr if r[0] == s) for s in tr_subs}
    fold_of = make_folds(tr_subs, nsz, cfg.e1.cv_folds)
    for rid in va:
        v = idx[rid]
        v["shifts"] = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                r = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                r[:, 1] = np.maximum(r[:, 1], r[:, 0])
                v["shifts"].append(r)
            else:
                v["shifts"].append(v["ref"])

    lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = cfg.e1.neg_ratio * n_pos / n_neg
    del lab

    def sample(args):
        rid, seed = args
        FC, z = load_fc(idx[rid]["path"])
        g = np.random.default_rng(seed)
        clean = ~z["artifact"]
        pos = (z["y"] == 1) & clean
        neg = (z["y"] == 0) & clean & (z["sz_overlap"] == 0) & (g.random(len(z["y"])) < p_neg)
        art = z["artifact"] & (z["y"] == 0)
        sel = pos | neg | art
        return FC[sel], z["y"][sel].astype(np.int8), art[sel], np.full(int(sel.sum()), fold_of[rid[0]], np.int8)

    parts = pmap(sample, [(r, i) for i, r in enumerate(tr)])
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    isart = np.concatenate([p[2] for p in parts])
    sf = np.concatenate([p[3] for p in parts])
    del parts
    log("sample", X.shape, "pos", int(y.sum()), "artifact", int(isart.sum()))

    lg = dict(cfg.patch.lgbm)
    lg.pop("pos_weight", None)
    lg.pop("n_jobs", None)
    lg.update(verbose=-1, random_state=cfg.seed)

    def fit(Xf, yf, jobs=12):
        return LGBMClassifier(**lg, n_jobs=jobs, scale_pos_weight=float((yf == 0).sum() / max(yf.sum(), 1))).fit(Xf, yf)

    base = ~isart
    m_A = fit(X[base], y[base])
    m_B = fit(X, y)
    am = (y == 0)
    m_art = fit(X[am], isart[am].astype(np.int8))
    log("A, B, artifact detector trained")

    folds = list(range(cfg.e1.cv_folds))
    oof_models = dict(zip(folds, pmap(lambda f: fit(X[base & (sf != f)], y[base & (sf != f)], 4), folds, 3)))

    def hard(rid):
        FC, z = load_fc(idx[rid]["path"])
        if not len(FC):
            return np.zeros((0, X.shape[1]), np.float32)
        p = oof_models[fold_of[rid[0]]].predict_proba(FC)[:, 1]
        h = (p >= HARD_THR) & (z["y"] == 0) & (z["sz_overlap"] == 0)
        return FC[h]

    H = np.vstack(pmap(hard, tr, 6))
    log("hard negatives", len(H))
    if len(H) > HARD_CAP:
        H = H[rng.choice(len(H), HARD_CAP, replace=False)]
    m_D = fit(np.vstack([X[base], H]), np.concatenate([y[base], np.zeros(len(H), np.int8)]))
    del H, X
    log("D trained")

    VP = {}

    def vpred(rid):
        FC, z = load_fc(idx[rid]["path"])
        if not len(FC):
            return rid, dict(t=np.zeros(0), A=np.zeros(0), B=np.zeros(0), D=np.zeros(0), art=np.zeros(0))
        return rid, dict(t=z["t0"] + L, A=m_A.predict_proba(FC)[:, 1], B=m_B.predict_proba(FC)[:, 1],
                         D=m_D.predict_proba(FC)[:, 1], art=m_art.predict_proba(FC)[:, 1])

    for m in (m_A, m_B, m_D, m_art):
        m.set_params(n_jobs=2)
    VP = dict(pmap(vpred, va, 6))
    log("val predicted")

    variants = {"A_ctx": ("A", None), "B_art_neg": ("B", None), "D_hard_neg": ("D", None)}
    variants.update({f"C_art_gate{g}": ("A", g) for g in GATE_THRS})
    variants.update({f"DC_hard_neg+gate{g}": ("D", g) for g in GATE_THRS})
    grid = np.round(np.arange(0.2, 0.99, 0.02), 2)
    rows = []
    for name, (key, gthr) in variants.items():
        for thr in grid:
            real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
            for rid in va:
                d, v = VP[rid], idx[rid]
                if len(d["t"]):
                    dec = decide(d[key], thr, rule, None if gthr is None else d["art"] >= gthr)
                    ev = events_from_decisions(dec, d["t"])
                else:
                    ev = np.zeros((0, 2))
                lens.append(ev[:, 1] - ev[:, 0])
                real.append(any_overlap(v["ref"], ev, v["dur"]))
                for k in range(N_SHIFT):
                    ch[k].append(any_overlap(v["shifts"][k], ev, v["dur"]))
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
