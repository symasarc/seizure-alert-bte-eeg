"""E1e: (1) context time-constant variants for the patch, (2) where do false alarms / misses happen
(baseline s10_l300 at the threshold giving ~5 FA/h on val): per subject, clock hour, time since recording start,
missed seizures by type and vigilance."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyedflib
from lightgbm import LGBMClassifier
from scipy.signal import lfilter

from e1_patch import sz_of
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.seizeit2 import seizure_group
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
N_SHIFT, MAX_MEAN_EVENT_S, FA_TARGET = 3, 120, 5
VARIANTS = {"s10_l300": (10, [300]), "s5_l300": (5, [300]), "s30_l300": (30, [300]), "s10_l120": (10, [120]),
            "s10_l900": (10, [900]), "s10_l300+1800": (10, [300, 1800])}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def ema(x, tau):
    a = 1.0 / tau
    return lfilter([a], [1, -(1 - a)], x, axis=0, zi=((1 - a) * x[:1]))[0]


def ctx(F, short, longs):
    F = F.astype(np.float64)
    s = ema(F, short)
    out = [s]
    for lg in longs:
        m = ema(F, lg)
        v = ema((F - m) ** 2, lg)
        d = s - m
        out += [d, d / np.sqrt(v + 1e-9), np.sqrt(v)]
    return np.hstack([F] + out).astype(np.float32)


def main():
    cfg = load_config()
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e1e_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)
    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        sz = sz_of(rid)
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"], sz=sz,
                        ref=np.array([[s.onset, s.offset] for s in sz], float).reshape(-1, 2))
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]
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
        edf = next((config.SEIZEIT2 / rid[0] / "ses-01" / "eeg").glob(f"*_run-{rid[1]}_eeg.edf"))
        with pyedflib.EdfReader(str(edf)) as r:
            st = r.getStartdatetime()
        v["start_h"] = st.hour + st.minute / 60 + st.second / 3600

    lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"]), tr)
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = cfg.e1.neg_ratio * n_pos / n_neg
    masks = {}
    for i, (r, a) in enumerate(zip(tr, lab)):
        g = np.random.default_rng(i)
        masks[r] = ((a["y"] == 1) & ~a["artifact"]) | \
                   ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
    y = np.concatenate([a["y"][masks[r]] for r, a in zip(tr, lab)])
    del lab
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, n_jobs=12, scale_pos_weight=float((y == 0).sum() / y.sum()))
    grid = np.round(np.arange(0.2, 0.99, 0.02), 2)
    rows, keep_probs = [], {}

    for name, (short, longs) in VARIANTS.items():
        def samp(r):
            F = cache.load(idx[r]["path"], ["features"])["features"]
            return ctx(F, short, longs)[masks[r]] if len(F) else np.zeros((0, 39 * (2 + 3 * len(longs))), np.float32)

        X = np.vstack(pmap(samp, tr))
        mdl = LGBMClassifier(**lg).fit(X, y)
        del X
        mdl.set_params(n_jobs=2)

        def vp(r):
            z = cache.load(idx[r]["path"], ["features", "t0"])
            if not len(z["t0"]):
                return np.zeros(0), np.zeros(0)
            return mdl.predict_proba(ctx(z["features"], short, longs))[:, 1], z["t0"] + L

        P = dict(zip(va, pmap(vp, va, 6)))
        if name == "s10_l300":
            keep_probs = P
        for thr in grid:
            real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
            for r in va:
                p, t = P[r]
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
        log(name, "done")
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

    g = d[(d.variant == "s10_l300") & (d.fa_per_h <= FA_TARGET)]
    thr = float(g.loc[g.sens.idxmax()].thr)
    fa_rows, sz_rows = [], []
    for r in va:
        p, t = keep_probs[r]
        v = idx[r]
        ev = events_from_decisions(decide(p, thr, rule), t) if len(p) else np.zeros((0, 2))
        hit_ev = ((v["ref"][:, None, 0] <= ev[None, :, 1]) & (v["ref"][:, None, 1] >= ev[None, :, 0])) \
            if len(v["ref"]) else np.zeros((0, len(ev)), bool)
        for j, (on, off) in enumerate(ev):
            if not hit_ev[:, j].any():
                fa_rows.append(dict(subject=r[0], run=r[1], t_rec_h=on / 3600, clock_h=(v["start_h"] + on / 3600) % 24,
                                    len_s=off - on, max_p=float(p[(t >= on) & (t <= off)].max())))
        for i, s in enumerate(v["sz"]):
            sz_rows.append(dict(subject=r[0], group=seizure_group(s.label), vigilance=s.vigilance,
                                dur_s=s.offset - s.onset, detected=bool(hit_ev[i].any())))
    fa, sz = pd.DataFrame(fa_rows), pd.DataFrame(sz_rows)
    fa.to_csv(out / "false_alarms.csv", index=False)
    sz.to_csv(out / "seizures.csv", index=False)
    hours = sum(idx[r]["dur"] for r in va) / 3600
    log(f"analysis thr {thr}, FA {len(fa)} in {hours:.0f} h")
    log("FA per subject (top 10)\n" + fa.subject.value_counts().head(10).to_string())
    night = fa.clock_h.between(22, 24) | fa.clock_h.between(0, 7)
    log(f"FA at night (22-07): {night.mean():.2f}")
    log("FA by clock hour\n" + fa.clock_h.astype(int).value_counts().sort_index().to_string())
    log(f"FA in first 10 min of recording: {(fa.t_rec_h < 1/6).mean():.3f}; first hour {(fa.t_rec_h < 1).mean():.3f}")
    log("detection by seizure type\n" + sz.groupby("group").detected.agg(["mean", "count"]).to_string())
    log("detection by vigilance\n" + sz.groupby("vigilance").detected.agg(["mean", "count"]).to_string())
    sz["dur_bin"] = pd.cut(sz.dur_s, [0, 10, 20, 40, 80, 1e9])
    log("detection by duration\n" + sz.groupby("dur_bin", observed=True).detected.agg(["mean", "count"]).to_string())


if __name__ == "__main__":
    main()
