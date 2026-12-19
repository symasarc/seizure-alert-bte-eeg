"""E1f: do new features help the context patch? Groups: base (39 v1), w2 (39 on last 2 s), ex (34 extra 4 s).
Each group gets causal context (E1c). Variants: base, base+w2, base+ex, all. Val curves with chance sensitivity."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import sz_of
from e1c_context import context
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.signal_processing import FEATURE_NAMES
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

import sys
sys.path.insert(0, str(config.PKG_ROOT / "scripts"))
from build_features_v2 import OUT as V2, names as v2_names  # noqa: E402

DS = "seizeit2"
N_SHIFT, MAX_MEAN_EVENT_S = 3, 120
VARIANTS = {"base": ["base"], "base+w2": ["base", "w2"], "base+ex": ["base", "ex"], "all": ["base", "w2", "ex"]}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def groups(path, rid):
    z = cache.load(path, ["features", "t0"])
    v2 = np.load(V2 / rid[0] / f"{rid[1]}.npz")
    assert len(v2["t0"]) == len(z["t0"]), rid
    F, X2 = z["features"], v2["X"]
    g = {"base": F, "w2": X2[:, :39], "ex": X2[:, 39:]}
    return {k: np.hstack([v, context(v)]).astype(np.float32) if len(v) else np.zeros((0, v.shape[1] * 5), np.float32)
            for k, v in g.items()}, z["t0"]


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e1f_{time.strftime('%Y%m%d_%H%M%S')}"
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
    p_neg = 0.5 * cfg.e1.neg_ratio * n_pos / n_neg  # 25x negatives: ~5 GB sample instead of ~10 GB (16 GB RAM)

    def sample(args):
        r, a, seed = args
        G, _ = groups(idx[r]["path"], r)
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        return {k: v[sel] for k, v in G.items()}, a["y"][sel].astype(np.int8)

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))], 6)
    XG = {k: np.vstack([p[0][k] for p in parts]) for k in ("base", "w2", "ex")}
    y = np.concatenate([p[1] for p in parts])
    del parts, lab
    log("sample", {k: v.shape for k, v in XG.items()})

    def colnames(gs):
        base = {"base": list(FEATURE_NAMES), "w2": v2_names(FEATURE_NAMES)[:39], "ex": v2_names(FEATURE_NAMES)[39:]}
        out_ = []
        for gname in gs:
            b = base[gname]
            out_ += b + [f"{n}|s" for n in b] + [f"{n}|d" for n in b] + [f"{n}|z" for n in b] + [f"{n}|sd" for n in b]
        return out_

    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, n_jobs=12, scale_pos_weight=float((y == 0).sum() / y.sum()))
    models = {}
    for name, gs in VARIANTS.items():
        X = np.hstack([XG[g] for g in gs])
        models[name] = LGBMClassifier(**lg).fit(X, y)
        imp = models[name].booster_.feature_importance("gain")
        imp = pd.DataFrame(dict(feature=colnames(gs), gain=imp / imp.sum())).sort_values("gain", ascending=False)
        imp.to_csv(out / f"importance_{name}.csv", index=False)
        models[name].set_params(n_jobs=2)
        log(name, "trained", X.shape, "top", imp.head(5).feature.tolist())
        del X
    del XG

    def vpred(r):
        G, t0 = groups(idx[r]["path"], r)
        if not len(t0):
            return r, {n: np.zeros(0) for n in VARIANTS}, t0
        return r, {n: models[n].predict_proba(np.hstack([G[g] for g in gs]))[:, 1] for n, gs in VARIANTS.items()}, t0 + L

    VP = {r: (p, t) for r, p, t in pmap(vpred, va, 6)}
    log("val predicted")
    grid = np.round(np.arange(0.2, 0.99, 0.02), 2)
    rows = []
    for name in VARIANTS:
        for thr in grid:
            real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
            for r in va:
                p, t = VP[r][0][name], VP[r][1]
                ev = events_from_decisions(decide(p, thr, rule), t) if len(p) else np.zeros((0, 2))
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
