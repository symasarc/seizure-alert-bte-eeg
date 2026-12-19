"""E3: cloud-side personalization of the patch (context LightGBM).
Per val patient, runs in order; calibration = runs up to and including the run with the K-th seizure,
evaluation = later runs. Patients need > K seizures.
G  generic model (curve over thresholds)
P1 personal threshold: largest threshold that still detects the calibration seizures, minus margin
P2 fine-tune: generic + extra trees trained on calibration data mixed with generic data (OTA delta)
P3 patient-only model on calibration data (e-Glass style)
Chance sensitivity: eval seizures shifted to random positions."""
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
KS, MARGINS, N_SHIFT = [1, 2], [0.0, 0.05, 0.1, 0.2], 3
GRID = np.round(np.arange(0.2, 0.99, 0.02), 2)
P1_GRID = np.round(np.arange(0.3, 0.99, 0.01), 2)
MIX_N, DELTA_TREES = 200_000, 20
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def run_key(r):
    try:
        return int(r)
    except ValueError:
        return r


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e3_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)
    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"],
                        ref=np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2))
    tr = [r for r, v in idx.items() if v["split"] == "train"]

    lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = cfg.e1.neg_ratio * n_pos / n_neg

    def sample(args):
        r, a, seed = args
        F = cache.load(idx[r]["path"], ["features"])["features"]
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        return np.hstack([F, context(F)])[sel].astype(np.float32), a["y"][sel].astype(np.int8)

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))])
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    del parts, lab
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed)
    gen = LGBMClassifier(**lg, n_jobs=12, scale_pos_weight=float((y == 0).sum() / y.sum())).fit(X, y)
    mix = rng.choice(len(y), MIX_N, replace=False)
    Xmix, ymix = X[mix], y[mix]
    del X, y
    gen.set_params(n_jobs=2)
    log("generic trained")

    pats = {}
    for r, v in idx.items():
        if v["split"] == "val":
            pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))

    def patient(s):
        runs = pats[s]
        data = []
        for r in runs:
            z = cache.load(idx[r]["path"], ["features", "t0", "y", "artifact", "sz_overlap"])
            F = z["features"]
            FC = np.hstack([F, context(F)]).astype(np.float32) if len(F) else np.zeros((0, 195), np.float32)
            data.append(dict(rid=r, FC=FC, t=z["t0"] + L, y=z["y"], art=z["artifact"], ov=z["sz_overlap"],
                             pg=gen.predict_proba(FC)[:, 1] if len(FC) else np.zeros(0)))
        nsz = np.cumsum([len(idx[r]["ref"]) for r in runs])
        res = []
        for K in KS:
            if nsz[-1] <= K:
                continue
            cut = int(np.searchsorted(nsz, K)) + 1
            cal, ev = data[:cut], data[cut:]
            if not any(len(idx[d["rid"]]["ref"]) for d in ev):
                continue
            prs = {"G": [d["pg"] for d in ev]}
            # P1: personal threshold from calibration
            best = None
            for thr in P1_GRID:
                det = sum(any_overlap(idx[d["rid"]]["ref"], events_from_decisions(decide(d["pg"], thr, rule), d["t"])
                                      if len(d["pg"]) else np.zeros((0, 2)), idx[d["rid"]]["dur"])["tp"] for d in cal)
                if det >= K:
                    best = thr
            p1_thr = {m: (None if best is None else max(0.2, best - m)) for m in MARGINS}
            # calibration training data
            Xc = np.vstack([d["FC"] for d in cal])
            yc = np.concatenate([d["y"] for d in cal]).astype(np.int8)
            okc = ~np.concatenate([d["art"] for d in cal]) & ((yc == 1) | (np.concatenate([d["ov"] for d in cal]) == 0))
            Xc, yc = Xc[okc], yc[okc]
            if yc.sum() >= 5:
                w_pat = len(ymix) / max(len(yc), 1)
                Xm = np.vstack([Xmix, Xc])
                ym = np.concatenate([ymix, yc])
                wm = np.concatenate([np.ones(len(ymix)), np.full(len(yc), w_pat)])
                p2 = LGBMClassifier(**{**lg, "n_estimators": DELTA_TREES}, n_jobs=2,
                                    scale_pos_weight=float((ym == 0).sum() / ym.sum()))
                p2.fit(Xm, ym, sample_weight=wm, init_model=gen.booster_)
                p3 = LGBMClassifier(**lg, n_jobs=2, scale_pos_weight=float((yc == 0).sum() / yc.sum())).fit(Xc, yc)
                prs["P2"] = [p2.predict_proba(d["FC"])[:, 1] if len(d["FC"]) else np.zeros(0) for d in ev]
                prs["P3"] = [p3.predict_proba(d["FC"])[:, 1] if len(d["FC"]) else np.zeros(0) for d in ev]
            res.append(dict(subject=s, K=K, ev=[(d["rid"], d["t"]) for d in ev], prs=prs, p1_thr=p1_thr,
                            cal_h=sum(idx[d["rid"]]["dur"] for d in cal) / 3600,
                            cal_pos=int(yc.sum())))
        return res

    allres = [r for rs in pmap(patient, sorted(pats), 4) for r in rs]
    log("patients processed", len(allres))

    shifts = {}
    for rid, v in idx.items():
        if v["split"] != "val":
            continue
        sh = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                q = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                q[:, 1] = np.maximum(q[:, 1], q[:, 0])
                sh.append(q)
            else:
                sh.append(v["ref"])
        shifts[rid] = sh

    def score(items):
        real, ch = [], [[] for _ in range(N_SHIFT)]
        for rid, t, p, thr in items:
            ev = events_from_decisions(decide(p, thr, rule), t) if len(p) else np.zeros((0, 2))
            real.append(any_overlap(idx[rid]["ref"], ev, idx[rid]["dur"]))
            for k in range(N_SHIFT):
                ch[k].append(any_overlap(shifts[rid][k], ev, idx[rid]["dur"]))
        a = aggregate(real)
        cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
        return dict(sens=a["sens"], fa_per_h=a["fa_per_h"], chance=cs, excess=a["sens"] - cs, n_sz=a["tp"] + a["fn"],
                    hours=a["duration_s"] / 3600)

    rows = []
    for K in KS:
        R = [r for r in allres if r["K"] == K and "P2" in r["prs"]]
        info = dict(K=K, n_patients=len(R), cal_h_median=float(np.median([r["cal_h"] for r in R])))
        log(info)
        for meth in ("G", "P2", "P3"):
            for thr in GRID:
                items = [(rid, t, p, thr) for r in R for (rid, t), p in zip(r["ev"], r["prs"][meth])]
                rows.append(dict(method=meth, param=float(thr), **score(items), **info))
        for m in MARGINS:
            items = []
            for r in R:
                thr = r["p1_thr"][m]
                for (rid, t), p in zip(r["ev"], r["prs"]["G"]):
                    items.append((rid, t, p, 0.99 if thr is None else thr))
            rows.append(dict(method="P1", param=m, **score(items), **info))
    d = pd.DataFrame(rows)
    d.to_csv(out / "results.csv", index=False)
    summ = []
    for (K, meth), g in d.groupby(["K", "method"], sort=False):
        r = dict(K=K, method=meth, n_patients=int(g.n_patients.iloc[0]), n_sz=int(g.n_sz.iloc[0]),
                 hours=round(float(g.hours.iloc[0]), 1))
        if meth == "P1":
            for _, x in g.iterrows():
                r[f"m{x.param}"] = f"{x.sens:.2f}@{x.fa_per_h:.1f} (ex {x.excess:.2f})"
        else:
            for fa in (2, 5, 10):
                ok = g[g.fa_per_h <= fa]
                b = ok.loc[ok.sens.idxmax()] if len(ok) else None
                r[f"@{fa}"] = None if b is None else f"{b.sens:.2f} (ex {b.excess:.2f})"
        summ.append(r)
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    log("summary\n" + pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
