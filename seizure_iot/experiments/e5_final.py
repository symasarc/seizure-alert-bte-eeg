"""E5: honest final comparison. All thresholds chosen on train OOF (5 subject folds), measured once on val.
Rules (window level, then 8-of-10 + events):
  eeg          : pe >= t
  late_mean    : (pe + pc) / 2 >= t                     (both modules stream a score, phone fuses)
  early        : one EEG+ECG model >= t
  ecg_confirm  : kofn(pe >= t1) and pc10 >= t2          (ECG queried only while EEG is suspicious)
  hybrid       : kofn(pe >= th) or (kofn(pe >= tl) and pc10 >= t2)   (EEG sure -> alarm, mid -> ask ECG)
pc10 = mean ECG score over the last 10 s. ecg_use = fraction of time the ECG score is needed.
Personalization (E3 protocol, K=1): per-patient main threshold from the calibration runs, minus margin."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from e3_personal import run_key
from e4_ecg import load
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n, rule_of
from seizure_iot import feature_cache as cache

DS = "seizeit2"
N_SHIFT, MAX_MEAN_EVENT_S, NEG_SCALE = 3, 120, 0.5
FA_TARGETS = [10, 5]
MARGINS = [0.05, 0.1, 0.15, 0.2]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def rolling_mean(x, n=10):
    c = np.concatenate([[0], np.cumsum(x)])
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - n, 0)]) / np.minimum(i, n)


def grids():
    t = np.round(np.arange(0.2, 0.91, 0.02), 2)
    g = {"eeg": [dict(t=x) for x in t], "late_mean": [dict(t=x) for x in t], "early": [dict(t=x) for x in t]}
    g["ecg_confirm"] = [dict(t1=a, t2=b) for a in np.round(np.arange(0.2, 0.71, 0.05), 2)
                        for b in np.round(np.arange(0.2, 0.81, 0.05), 2)]
    g["hybrid"] = [dict(th=h, tl=l, t2=b) for h in (0.6, 0.7, 0.8, 0.9) for l in np.round(np.arange(0.2, 0.51, 0.05), 2)
                   for b in (0.3, 0.4, 0.5, 0.6, 0.7) if l < h]
    return g


def decision(rule, d, p, kn):
    if rule == "eeg":
        return k_of_n(d["pe"] >= p["t"], *kn), None
    if rule == "late_mean":
        return k_of_n((d["pe"] + d["pc"]) / 2 >= p["t"], *kn), np.ones(len(d["pe"]), bool)
    if rule == "early":
        return k_of_n(d["pf"] >= p["t"], *kn), np.ones(len(d["pe"]), bool)
    if rule == "ecg_confirm":
        q = k_of_n(d["pe"] >= p["t1"], *kn)
        return q & (d["pc10"] >= p["t2"]), q
    hi = k_of_n(d["pe"] >= p["th"], *kn)
    q = k_of_n(d["pe"] >= p["tl"], *kn) & ~hi
    return hi | (q & (d["pc10"] >= p["t2"])), q


def main():
    cfg = load_config()
    kn, L = rule_of("seizeit2", cfg), cfg.window.length_s
    out = config.RESULTS / f"e5_{time.strftime('%Y%m%d_%H%M%S')}"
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
    fold_of = make_folds(tr_subs, {s: sum(len(idx[r]["ref"]) for r in tr if r[0] == s) for s in tr_subs},
                         cfg.e1.cv_folds)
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
    p_neg = NEG_SCALE * cfg.e1.neg_ratio * n_pos / n_neg

    def sample(args):
        r, a, seed = args
        XE, XC, _ = load(idx[r]["path"], r)
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        return XE[sel], XC[sel], a["y"][sel].astype(np.int8), np.full(int(sel.sum()), fold_of[r[0]], np.int8)

    parts = pmap(sample, [(r, a, i) for i, (r, a) in enumerate(zip(tr, lab))], 6)
    XE = np.vstack([p[0] for p in parts])
    XC = np.vstack([p[1] for p in parts])
    y = np.concatenate([p[2] for p in parts])
    sf = np.concatenate([p[3] for p in parts])
    del parts, lab
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, scale_pos_weight=float((y == 0).sum() / y.sum()))
    folds = list(range(cfg.e1.cv_folds)) + [-1]

    def fit(args):
        f, kind = args
        m = (sf != f) if f >= 0 else np.ones(len(y), bool)
        X = {"e": XE, "c": XC}.get(kind)
        X = np.hstack([XE, XC]) [m] if kind == "f" else X[m]
        return (f, kind), LGBMClassifier(**lg, n_jobs=4).fit(X, y[m]).set_params(n_jobs=2)

    models = dict(pmap(fit, [(f, k) for f in folds for k in "ecf"], 3))
    del XE, XC
    log("models trained", len(models))

    def pred(r):
        XE, XC, t0 = load(idx[r]["path"], r)
        f = -1 if idx[r]["split"] == "val" else fold_of[r[0]]
        if not len(t0):
            return r, None
        pc = models[(f, "c")].predict_proba(XC)[:, 1]
        return r, dict(t=t0 + L, pe=models[(f, "e")].predict_proba(XE)[:, 1], pc=pc, pc10=rolling_mean(pc),
                       pf=models[(f, "f")].predict_proba(np.hstack([XE, XC]))[:, 1])

    P = dict(pmap(pred, list(idx), 6))
    log("predicted all")

    def evaluate(rids, rule, params, chance=False, per_rec_params=None):
        real, ch, lens, use, n = [], [[] for _ in range(N_SHIFT)], [], 0, 0
        for r in rids:
            d = P[r]
            if d is None:
                ev = np.zeros((0, 2))
            else:
                prm = per_rec_params.get(r, params) if per_rec_params else params
                dec, q = decision(rule, d, prm, kn)
                ev = events_from_decisions(dec, d["t"])
                if q is not None:
                    use += int(q.sum())
                n += len(d["t"])
            lens.append(ev[:, 1] - ev[:, 0])
            real.append(any_overlap(idx[r]["ref"], ev, idx[r]["dur"]))
            if chance:
                for k in range(N_SHIFT):
                    ch[k].append(any_overlap(idx[r]["shifts"][k], ev, idx[r]["dur"]))
        a = aggregate(real)
        ln = np.concatenate(lens)
        res = dict(sens=a["sens"], fa_per_h=a["fa_per_h"], ecg_use=use / max(n, 1),
                   mean_event_s=float(ln.mean()) if len(ln) else 0.0, n_sz=a["tp"] + a["fn"])
        if chance:
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            res.update(chance=cs, excess=a["sens"] - cs)
        return res

    G = grids()
    oof = []
    for rule, plist in G.items():
        rs = pmap(lambda p: evaluate(tr, rule, p), plist, 8)
        oof += [dict(rule=rule, params=p, **r) for p, r in zip(plist, rs)]
        log("oof grid", rule, len(plist))
    O = pd.DataFrame(oof)
    O.assign(params=O.params.astype(str)).to_csv(out / "oof_grid.csv", index=False)

    rows, chosen = [], {}
    for tgt in FA_TARGETS:
        for rule in G:
            g = O[(O.rule == rule) & (O.fa_per_h <= tgt) & (O.mean_event_s <= MAX_MEAN_EVENT_S)]
            b = g.sort_values(["sens", "ecg_use"], ascending=[False, True]).iloc[0]
            v = evaluate(va, rule, b.params, chance=True)
            chosen[(tgt, rule)] = b.params
            rows.append(dict(fa_target=tgt, rule=rule, params=str(b.params), train_sens=b.sens, train_fa=b.fa_per_h,
                             **{f"val_{k}": x for k, x in v.items()}))
            log(rows[-1])
    R = pd.DataFrame(rows)
    R.to_csv(out / "final.csv", index=False)
    log("FINAL (train-selected thresholds, val)\n" + R.drop(columns=["params"]).round(3).to_string(index=False))

    # personalization on val (E3 protocol, K=1), main threshold per patient
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    main_key = {"eeg": "t", "late_mean": "t", "early": "t", "ecg_confirm": "t1", "hybrid": "tl"}
    prow = []
    for rule in ("eeg", "late_mean", "ecg_confirm", "hybrid"):
        base = chosen[(10, rule)]
        ev_rids, per = {m: {} for m in MARGINS}, None
        ev_all = []
        for s, runs in pats.items():
            runs = sorted(runs, key=lambda r: run_key(r[1]))
            nsz = np.cumsum([len(idx[r]["ref"]) for r in runs])
            if nsz[-1] <= 1:
                continue
            cut = int(np.searchsorted(nsz, 1)) + 1
            cal, ev = runs[:cut], runs[cut:]
            if not any(len(idx[r]["ref"]) for r in ev):
                continue
            ev_all += ev
            best = None
            for x in np.round(np.arange(0.2, 0.96, 0.01), 2):
                p = {**base, main_key[rule]: x}
                if rule == "hybrid" and x >= p["th"]:
                    break
                if evaluate(cal, rule, p)["sens"] >= 1:
                    best = x
            for m in MARGINS:
                x = base[main_key[rule]] if best is None else max(0.2, best - m)
                for r in ev:
                    ev_rids[m][r] = {**base, main_key[rule]: x}
        g = evaluate(ev_all, rule, base, chance=True)
        prow.append(dict(rule=rule, method="generic", **g))
        for m in MARGINS:
            prow.append(dict(rule=rule, method=f"personal_m{m}", **evaluate(ev_all, rule, base, True, ev_rids[m])))
    PR = pd.DataFrame(prow)
    PR.to_csv(out / "personal.csv", index=False)
    log("PERSONALIZATION (val, after first seizure)\n" + PR.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
