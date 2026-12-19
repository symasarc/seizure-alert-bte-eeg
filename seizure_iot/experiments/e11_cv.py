"""E11: final recipe, 5-fold subject cross-validation over all 125 SeizeIT2 subjects (nested threshold selection).
Recipe (fixed): 39 features + causal context (10 s / 5 min), LightGBM (cfg.patch.lgbm), negatives 25x,
alarm 6-of-10, generic threshold = max train sensitivity with train FA <= 10/h (inner 4-fold subject OOF),
then online caregiver-feedback threshold per patient (past FA <= 5/h, capped to keep past seizures).
Reports pooled + per-fold metrics, chance-corrected estimate, seizure-type breakdown, 2-min incident count.
Deployment model: trained on all 125 subjects, threshold = median of fold thresholds.
Optional: --extra ROOT[:prefixes] adds feature tables (e.g. features_mov:eeg_) after the EEG columns, with the same causal context
(--extra-ctx keeps only some context blocks); importance.csv = fold-averaged LightGBM gain."""
import argparse
from pathlib import Path
import json
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from e1_patch import make_folds, sz_of
from e1c_context import ema
from e3_personal import run_key
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.seizeit2 import seizure_group
from seizure_iot.eval.metrics import aggregate, any_overlap, merge_events
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot.signal_processing import FEATURE_NAMES
from seizure_iot import feature_cache as cache

DS = "seizeit2"
K_OUT, K_IN, NEG_RATIO = 5, 4, 25
KN = (6, 10)
TG = np.round(np.arange(0.1, 0.96, 0.02), 2)
GEN_FA, FB_FA, MERGE_S, N_SHIFT = 10, 5, 120, 3
T0 = time.time()
COLS = np.arange(195)   # --bases: keep only these base features (all 5 views each), E12 pruning
EXTRA = []              # --extra: [dict(root, prefixes, sel, names)]
CTX_PRE = ("", "ema10_", "dev_", "z_", "sd_")
EXTRA_CTX = [0, 1, 2, 3, 4]   # --extra-ctx: context blocks kept for the extra tables (indices into CTX_PRE)
HOP = 1.0               # --hop: window hop in s (E13); context time constants and the 6-of-10 rule scale with it
ROOT = config.FEATURES  # --features-root: feature tables to use (E13 variants)


def context(F):
    """Causal context: 10 s / 5 min EMAs (in windows: 10/HOP, 300/HOP), deviation, z-score, long std."""
    if not len(F):
        return np.zeros((0, F.shape[1] * 4), np.float32)
    F = F.astype(np.float64)
    s, m = ema(F, 10 / HOP), ema(F, 300 / HOP)
    v = ema((F - m) ** 2, 300 / HOP)
    d = s - m
    return np.hstack([s, d, d / np.sqrt(v + 1e-9), np.sqrt(v)]).astype(np.float32)


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def context_nan(F):
    """context() that survives NaN: forward/back-filled for the EMAs, NaN again where the input was NaN."""
    F = F.astype(np.float64)
    nan = np.isnan(F)
    if not len(F) or nan.all():
        return np.full((len(F), 4 * F.shape[1]), np.nan, np.float32)
    C = context(pd.DataFrame(F).ffill().bfill().fillna(0).to_numpy())
    C[np.tile(nan, (1, 4))] = np.nan
    return C


def extra_path(e, path):
    return config.DATA / e["root"] / DS / path.parent.name / path.name


def fc(path):
    z = cache.load(path, ["features", "t0"])
    F = z["features"]
    X = np.hstack([F, context(F)]).astype(np.float32)[:, COLS] if len(F) else np.zeros((0, len(COLS)), np.float32)
    for e in EXTRA:
        f = extra_path(e, path)
        if f.exists():
            Z = np.load(f)
            assert np.array_equal(Z["t0"], z["t0"]), f
            E = Z["X"][:, e["sel"]]
            E = np.hstack([E, context_nan(E)]).astype(np.float32)
        else:
            E = np.full((len(z["t0"]), 5 * len(e["sel"])), np.nan, np.float32)
        if len(EXTRA_CTX) < 5:
            n = len(e["sel"])
            E = E[:, np.concatenate([np.arange(b * n, (b + 1) * n) for b in EXTRA_CTX])]
        X = np.hstack([X, E])
    return X, z["t0"] + 4


def setup_extra(spec):
    root, _, cols = spec.partition(":")
    prefixes = tuple(c for c in cols.split(",") if c)
    files = sorted((config.DATA / root / DS).glob("*/*.npz"))
    assert files, f"no tables under {config.DATA / root / DS}"
    names = [str(n) for n in np.load(files[0])["names"]]
    sel = np.array([i for i, n in enumerate(names) if not prefixes or n.startswith(prefixes)], int)
    assert len(sel), (spec, names)
    return dict(root=root, prefixes=prefixes, sel=sel, names=[names[i] for i in sel])


def main():
    global COLS, HOP, ROOT, KN, EXTRA, EXTRA_CTX
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default="", help="comma-separated base feature names (default: all 39)")
    ap.add_argument("--features-root", default="", help="feature tables root (default: data/features)")
    ap.add_argument("--hop", type=float, default=1.0, help="window hop in seconds of those tables")
    ap.add_argument("--name", default="", help="suffix for the results folder / artifact")
    ap.add_argument("--extra", action="append", default=[], metavar="ROOT[:prefixes]",
                    help="extra feature table under data/ (repeatable), e.g. features_mov:eeg_ (comma-separated prefixes)")
    ap.add_argument("--extra-ctx", default="raw,ema10,dev,z,sd",
                    help="context blocks kept for the --extra tables only (comma-separated subset of raw,ema10,dev,z,sd)")
    ap.add_argument("--no-artifact", action="store_true", help="do not save a deployment model")
    args = ap.parse_args()
    HOP = args.hop
    KN = (round(6 / HOP), round(10 / HOP))
    if args.features_root:
        ROOT = config.DATA / args.features_root          # e.g. features_e13/b1_25
    bases = [b for b in args.bases.split(",") if b]
    if bases:
        COLS = np.flatnonzero(np.isin(np.tile(FEATURE_NAMES, 5), bases))
        assert len(COLS) == 5 * len(bases), bases
    EXTRA = [setup_extra(x) for x in args.extra]
    blocks = [b for b in args.extra_ctx.split(",") if b]
    assert blocks and set(blocks) <= {p.rstrip("_") or "raw" for p in CTX_PRE}, args.extra_ctx
    EXTRA_CTX = [i for i, p in enumerate(CTX_PRE) if (p.rstrip("_") or "raw") in blocks]
    tag = (f"_{len(bases)}f" if bases else "") + (f"_{args.name}" if args.name else "")
    cfg = load_config()
    out = config.RESULTS / f"e11_cv{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    rng = np.random.default_rng(cfg.seed)
    idx = {}
    for p in sorted((Path(ROOT) / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        sz = sz_of(rid)
        idx[rid] = dict(path=p, dur=m["duration_s"], groups=[seizure_group(s.label) for s in sz],
                        ref=np.array([[s.onset, s.offset] for s in sz], float).reshape(-1, 2))
    rids = list(idx)
    subs = sorted({r[0] for r in rids})
    (out / "subjects.txt").write_text("\n".join(subs) + "\n", encoding="utf-8")
    log("subjects", len(subs), "recordings", len(rids))
    names = [pre + n for pre in ("", "ema10_", "dev_", "z_", "sd_") for n in FEATURE_NAMES]
    names = [names[i] for i in COLS] + [CTX_PRE[b] + n for e in EXTRA for b in EXTRA_CTX
                                        for n in e["names"]]
    nsz = {s: sum(len(idx[r]["ref"]) for r in rids if r[0] == s) for s in subs}
    outer = make_folds(subs, nsz, K_OUT)
    for r in rids:
        v, sh = idx[r], []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                q = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                q[:, 1] = np.maximum(q[:, 1], q[:, 0])
                sh.append(q)
            else:
                sh.append(v["ref"])
        v["shifts"] = sh

    lab = dict(pmap(lambda r: (r, cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap"])), rids))
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab.values())
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab.values())
    p_neg = NEG_RATIO * n_pos / n_neg

    def sample(args):
        r, seed = args
        a = lab[r]
        g = np.random.default_rng(seed)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        if not sel.any():
            return np.zeros((0, len(COLS)), np.float32), np.zeros(0, np.int8), []
        return fc(idx[r]["path"])[0][sel], a["y"][sel].astype(np.int8), [r[0]] * int(sel.sum())

    parts = pmap(sample, [(r, i) for i, r in enumerate(rids)], 6)
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    S = np.array([s for p in parts for s in p[2]])
    del parts, lab
    log("sample", X.shape, int(y.sum()))
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed)

    def fit(subset):
        m = np.isin(S, list(subset))
        return LGBMClassifier(**lg, n_jobs=12, scale_pos_weight=float((y[m] == 0).sum() / y[m].sum())).fit(X[m], y[m]) \
            .set_params(n_jobs=2)

    def predict(model_of, rr):
        def f(r):
            Xr, t = fc(idx[r]["path"])
            return r, (model_of(r).predict_proba(Xr)[:, 1] if len(Xr) else np.zeros(0), t)
        return dict(pmap(f, rr, 6))

    def events(p, t, th):
        return events_from_decisions(k_of_n(p >= th, *KN), t, hop_s=HOP) if len(p) else np.zeros((0, 2))

    def stats_grid(PR, rr):
        """per recording and threshold: (fp, detected mask, n seizures)"""
        st = {}
        for r in rr:
            p, t = PR[r]
            for th in TG:
                a = any_overlap(idx[r]["ref"], events(p, t, th), idx[r]["dur"])
                st[(r, th)] = (a["fp"], a["detected"])
        return st

    def feedback(st, rr):
        pats = {}
        for r in rr:
            pats.setdefault(r[0], []).append(r)
        per = {}
        for s, runs in pats.items():
            runs.sort(key=lambda r: run_key(r[1]))
            hist_h = 0.0
            for i, r in enumerate(runs):
                if hist_h >= 2 and i > 0:
                    past = runs[:i]
                    fa = {th: sum(st[(q, th)][0] for q in past) / hist_h for th in TG}
                    n = sum(len(idx[q]["ref"]) for q in past)
                    okf = [th for th in TG if fa[th] <= FB_FA]
                    t_fa = okf[0] if okf else TG[-1]
                    if n:
                        caught = [th for th in TG if sum(int(st[(q, th)][1].sum()) for q in past) >= n]
                        per[r] = min(t_fa, caught[-1] if caught else TG[0])
                    else:
                        per[r] = t_fa
                hist_h += idx[r]["dur"] / 3600
        return per

    def evaluate(PR, rr, thr_of):
        real, ch, inc, det_rows = [], [[] for _ in range(N_SHIFT)], 0, []
        for r in rr:
            p, t = PR[r]
            ev = events(p, t, thr_of(r))
            a = any_overlap(idx[r]["ref"], ev, idx[r]["dur"])
            real.append(a)
            for j in range(N_SHIFT):
                ch[j].append(any_overlap(idx[r]["shifts"][j], ev, idx[r]["dur"]))
            if len(ev):
                ref = idx[r]["ref"]
                hit = ((ref[:, None, 0] <= ev[None, :, 1]) & (ref[:, None, 1] >= ev[None, :, 0])).any(0) \
                    if len(ref) else np.zeros(len(ev), bool)
                fe = ev[~hit]
                inc += len(merge_events(fe, MERGE_S)) if len(fe) else 0
            det_rows += [(g, bool(d)) for g, d in zip(idx[r]["groups"], a["detected"])]
        a = aggregate(real)
        cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
        h = a["duration_s"] / 3600
        return dict(n_sz=a["tp"] + a["fn"], hours=h, sens=a["sens"], fa_per_h=a["fa_per_h"],
                    incidents_per_h=inc / h, chance=cs, true_est=(a["sens"] - cs) / max(1 - cs, 1e-9),
                    latency_med_s=a["median_latency_s"]), det_rows

    rows, dets, thrs, gains = [], {"generic": [], "feedback": []}, [], []
    for k in range(K_OUT):
        test_s = [s for s in subs if outer[s] == k]
        train_s = [s for s in subs if outer[s] != k]
        test_r = [r for r in rids if r[0] in test_s]
        train_r = [r for r in rids if r[0] in train_s]
        inner = make_folds(train_s, {s: nsz[s] for s in train_s}, K_IN)
        in_models = dict(zip(range(K_IN), pmap(lambda j: fit([s for s in train_s if inner[s] != j]), range(K_IN), 1)))
        OOF = predict(lambda r: in_models[inner[r[0]]], train_r)
        st_tr = stats_grid(OOF, train_r)
        H = sum(idx[r]["dur"] for r in train_r) / 3600
        nt = sum(len(idx[r]["ref"]) for r in train_r)
        best = None
        for th in TG:
            fa = sum(st_tr[(r, th)][0] for r in train_r) / H
            se = sum(int(st_tr[(r, th)][1].sum()) for r in train_r) / nt
            if fa <= GEN_FA and (best is None or se > best[1]):
                best = (th, se, fa)
        t_gen = float(best[0])
        thrs.append(t_gen)
        model = fit(train_s)
        gains.append(model.booster_.feature_importance("gain"))
        PR = predict(lambda r: model, test_r)
        g, dg = evaluate(PR, test_r, lambda r: t_gen)
        per = feedback(stats_grid(PR, test_r), test_r)
        f, df = evaluate(PR, test_r, lambda r: per.get(r, t_gen))
        dets["generic"] += dg
        dets["feedback"] += df
        rows.append(dict(fold=k, n_subjects=len(test_s), t=t_gen, train_sens=best[1], train_fa=best[2],
                         **{f"g_{a}": b for a, b in g.items()}, **{f"f_{a}": b for a, b in f.items()}))
        joblib.dump(PR, out / f"test_preds_fold{k}.joblib")
        log(f"fold {k}: t={t_gen} generic {g['sens']:.3f}@{g['fa_per_h']:.2f}  feedback {f['sens']:.3f}@{f['fa_per_h']:.2f}")
    G = np.array(gains)
    assert G.shape[1] == len(names), (G.shape, len(names))
    imp = pd.DataFrame({"feature": names, "gain": G.mean(0), "gain_share": (G / G.sum(1, keepdims=True)).mean(0),
                        **{f"gain_fold{k}": G[k] for k in range(len(G))}}).sort_values("gain", ascending=False)
    imp.to_csv(out / "importance.csv", index=False)
    R = pd.DataFrame(rows)
    R.to_csv(out / "folds.csv", index=False)

    def pooled(pref):
        n = R[f"{pref}_n_sz"]
        hrs = R[f"{pref}_hours"]
        return dict(sens=float((R[f"{pref}_sens"] * n).sum() / n.sum()),
                    fa_per_h=float((R[f"{pref}_fa_per_h"] * hrs).sum() / hrs.sum()),
                    incidents_per_h=float((R[f"{pref}_incidents_per_h"] * hrs).sum() / hrs.sum()),
                    chance=float((R[f"{pref}_chance"] * n).sum() / n.sum()),
                    sens_fold_mean=float(R[f"{pref}_sens"].mean()), sens_fold_std=float(R[f"{pref}_sens"].std()),
                    fa_fold_mean=float(R[f"{pref}_fa_per_h"].mean()), fa_fold_std=float(R[f"{pref}_fa_per_h"].std()),
                    n_sz=int(n.sum()), hours=float(hrs.sum()))

    summ = {"generic": pooled("g"), "feedback": pooled("f")}
    for m in summ:
        s = summ[m]
        s["true_est"] = (s["sens"] - s["chance"]) / (1 - s["chance"])
        d = pd.DataFrame(dets[m], columns=["group", "detected"])
        s["by_type"] = d.groupby("group").detected.agg(["mean", "count"]).round(3).to_dict("index")
    summ["thresholds"] = thrs

    if not args.no_artifact:
        final = fit(subs)
        t_dep = float(np.median(thrs))
        final.set_params(n_jobs=1)
        config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(model=final, threshold=t_dep, k_of_n=KN, context=dict(short_s=10, long_s=300),
                         neg_ratio=NEG_RATIO, feedback=dict(fa_target=FB_FA, min_history_h=2),
                         trained_on="all 125 subjects", bases=bases or list(FEATURE_NAMES), columns=COLS.tolist(),
                         cv=summ, **(dict(extra=args.extra, column_names=names) if EXTRA else {})), config.ARTIFACTS / f"patch_final{tag}.joblib")
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=float)
    log("FOLDS\n" + R[["fold", "n_subjects", "t", "g_n_sz", "g_sens", "g_fa_per_h", "f_sens", "f_fa_per_h",
                       "f_incidents_per_h", "f_true_est"]].round(3).to_string(index=False))
    log("POOLED\n" + json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
