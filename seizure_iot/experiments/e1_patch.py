import argparse
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot import seizeit2
from seizure_iot.signal_processing import FEATURE_NAMES
from seizure_iot.eval.metrics import (aggregate, any_overlap, breakdown, per_subject, seizure_records,
                                      sens_fa_curve, szcore, window_metrics)
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache
from seizure_iot.models.patch import PatchModel
from seizure_iot.models.preprocess import Preprocessor, amplitude_gate

DS = "seizeit2"
T0 = time.time()
TIMES = {}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


class stage:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.time()
        log("start", self.name)

    def __exit__(self, *_):
        TIMES[self.name] = round(time.time() - self.t, 1)
        log("done", self.name, f"{TIMES[self.name]}s")


def pmap(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def sz_of(rid):
    d = config.SEIZEIT2 / rid[0] / "ses-01" / "eeg"
    tsv = next(d.glob(f"*_run-{rid[1]}_events.tsv"), None)
    return [e for e in seizeit2.parse_events(tsv) if e.kind == "seizure"] if tsv else []


def make_folds(subjects, nsz, k):
    load, fold = np.zeros(k), {}
    for s in sorted(subjects, key=lambda s: -nsz[s]):
        f = int(np.argmin(load + 1e-3 * np.bincount(list(fold.values()), minlength=k)))
        fold[s] = f
        load[f] += nsz[s]
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    e = cfg.e1
    out = config.RESULTS / f"e1_{'quick_' if a.quick else ''}{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    json.dump(dict(cfg), open(out / "config.json", "w"), indent=1, default=str)
    length_s, szkw, gate_cfg = cfg.window.length_s, dict(cfg.scoring.szcore), cfg.patch.gate
    g = e.thr_grid
    step = 0.1 if a.quick else g.step
    grid = np.unique(np.round(np.concatenate([np.arange(g.lo, g.hi + step / 2, step), g.extra, [e.fixed_threshold]]), 4))

    with stage("index"):
        idx = {}
        for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
            m = cache.read_meta(p)
            idx[(m["subject"], m["run"])] = dict(path=p, split=m["split"], montage=m["montage"], dur=m["duration_s"])
        subs = sorted({k[0] for k in idx})
        sp_of = {k[0]: v["split"] for k, v in idx.items()}
        tr_subs = [s for s in subs if sp_of[s] == "train"]
        va_subs = [s for s in subs if sp_of[s] == "val"]
        if a.quick:
            tr_subs, va_subs = tr_subs[:12], va_subs[:4]
        keep = set(tr_subs + va_subs)
        idx = {k: v for k, v in idx.items() if k[0] in keep}
        mont = {k[0]: v["montage"] for k, v in idx.items()}
        for k, v in idx.items():
            v["sz"] = sz_of(k)
            v["ref"] = np.array([[s.onset, s.offset] for s in v["sz"]], float).reshape(-1, 2)
        nsz = {s: sum(len(v["sz"]) for k, v in idx.items() if k[0] == s) for s in tr_subs}
        fold_of = make_folds(tr_subs, nsz, e.cv_folds)
        hours = {sp: sum(v["dur"] for v in idx.values() if v["split"] == sp) / 3600 for sp in ("train", "val")}
        log(f"train subs {len(tr_subs)} ({hours['train']:.0f} h, {sum(nsz.values())} sz); "
            f"val subs {len(va_subs)} ({hours['val']:.0f} h, {sum(len(v['sz']) for v in idx.values() if v['split'] == 'val')} sz)")

    with stage("calibration"):
        base = Preprocessor(calibration_min=cfg.patch.calibration_min).calibrate_from_cache(DS, tr_subs + va_subs)

    variants_m = list(itertools.product(e.subject_norm, e.montage))
    pres = []
    for sn, mt in variants_m:
        p = Preprocessor(sn, mt, cfg.patch.calibration_min)
        p.stats = base.stats
        pres.append(p)
    fnames = [p.feature_names(FEATURE_NAMES) for p in pres]
    V = len(variants_m)

    with stage("sample"):
        S = cache.sample_training_set(DS, tr_subs, e.neg_ratio, cfg.seed)
        sf = np.array([fold_of[s] for s in S["subject"]])
        sm = np.array([mont[s] for s in S["subject"]])
        log(f"sample {len(S['y'])} rows, {int(S['y'].sum())} positives")

    oof_models = [dict() for _ in range(V)]
    final_models = [None] * V
    with stage("train_models"):
        for v in range(V):
            t = time.time()
            Xv = pres[v].transform(S["X"], S["subject"], sm)

            def fit(f):
                m = (sf != f) if f >= 0 else np.ones(len(sf), bool)
                return PatchModel(cfg, fnames[v], pres[v].state() if f < 0 else None).fit(Xv[m], S["y"][m])

            for f, m in zip(list(range(e.cv_folds)) + [-1], pmap(fit, list(range(e.cv_folds)) + [-1], 2)):
                if f < 0:
                    final_models[v] = m
                else:
                    oof_models[v][f] = m
            del Xv
            log(f"model variant {variants_m[v]} trained in {time.time() - t:.0f}s")
    for m in final_models + [m for d in oof_models for m in d.values()]:
        m.set_n_jobs(2)

    def predict(rid):
        info = idx[rid]
        z = cache.load(info["path"], ["features", "t0", "raw_rms", "y", "sz_overlap", "artifact"])
        n = len(z["t0"])
        probs = []
        for v in range(V):
            m = final_models[v] if info["split"] == "val" else oof_models[v][fold_of[rid[0]]]
            probs.append(m.predict_proba(pres[v].transform(z["features"], rid[0], info["montage"])) if n
                         else np.zeros(0, np.float32))
        d = dict(times=z["t0"] + length_s, gate=amplitude_gate(z["raw_rms"], gate_cfg.lo, gate_cfg.hi),
                 probs=probs, ref=info["ref"], duration_s=info["dur"], split=info["split"])
        if info["split"] == "val":
            d["y"], d["wmask"] = z["y"], ~z["artifact"] & ((z["y"] == 1) | (z["sz_overlap"] == 0))
        else:
            d["rms_sample"] = np.c_[z["raw_rms"][::20], z["y"][::20], z["artifact"][::20]]
        return d

    with stage("predict"):
        rids = list(idx)
        store = dict(zip(rids, pmap(predict, rids, 8)))
        rms = np.vstack([d["rms_sample"] for d in store.values() if d["split"] == "train"])

    with stage("rms_report"):
        ok = rms[:, 3] == 0
        pc = [1, 5, 25, 50, 75, 95, 99, 99.9]
        rep = dict(percentiles=pc, ch0=np.percentile(rms[ok, 0], pc).tolist(), ch1=np.percentile(rms[ok, 1], pc).tolist(),
                   min_ch=np.percentile(rms[ok, :2].min(1), pc).tolist(), max_ch=np.percentile(rms[ok, :2].max(1), pc).tolist())
        blk = amplitude_gate(rms[:, :2], gate_cfg.lo, gate_cfg.hi)
        rep.update(frac_blocked_all=float(blk.mean()), frac_blocked_neg=float(blk[ok & (rms[:, 2] == 0)].mean()),
                   frac_blocked_pos=float(blk[ok & (rms[:, 2] == 1)].mean()),
                   frac_blocked_artifact=float(blk[~ok].mean()) if (~ok).any() else None, n=int(len(rms)))
        json.dump(rep, open(out / "raw_rms.json", "w"), indent=1)
        log("raw_rms", json.dumps(rep))

    def inp(split, v, gate_on):
        return {k: dict(prob=d["probs"][v], times=d["times"], ref=d["ref"], duration_s=d["duration_s"],
                        **({"gate": d["gate"]} if gate_on else {})) for k, d in store.items() if d["split"] == split}

    combos = [(r, v, gt) for r in e.rules for v in range(V) for gt in e.gate]
    cname = lambda c: f"{'{}-of-{}'.format(*rule_of(c[0], cfg))}|sn={int(variants_m[c[1]][0])}|mt={int(variants_m[c[1]][1])}|gate={int(c[2])}"
    inputs = {sp: {(v, gt): inp(sp, v, gt) for v in range(V) for gt in e.gate} for sp in ("train", "val")}

    def curve_job(args):
        sp, c, thr = args
        r = sens_fa_curve(inputs[sp][(c[1], c[2])], [thr], rule_of(c[0], cfg), "any_overlap",
                          max_mean_event_s=e.max_mean_event_s)
        return [dict(variant=cname(c), split=sp, thr=float(t), sens=float(s), fa_per_h=float(f), fa_per_24h=float(f24))
                for t, s, f, f24 in zip(*(r[k] for k in ("thr", "sens", "fa_per_h", "fa_per_24h")))]

    with stage("oof_curves"):
        oof = pd.DataFrame([r for rs in pmap(curve_job, [("train", c, t) for c in combos for t in grid]) for r in rs])
        oof.to_csv(out / "oof_curves.csv", index=False)

    thr_sel = {}
    for c in combos:
        d = oof[oof.variant == cname(c)]
        for tg in e.sens_targets:
            ok = d[d.sens >= tg]
            thr_sel[(cname(c), f"oof{tg}")] = float(ok.sort_values(["fa_per_h", "thr"], ascending=[True, False]).iloc[0].thr) if len(ok) else None
        thr_sel[(cname(c), "fixed")] = float(e.fixed_threshold)

    def eval_job(args):
        c, thr = args
        rule, inp_ = rule_of(c[0], cfg), inputs["val"][(c[1], c[2])]
        A, Z = [], []
        for r in inp_.values():
            ev = events_from_decisions(decide(r["prob"], thr, rule, r.get("gate")), r["times"], 1.0)
            A.append(any_overlap(r["ref"], ev, r["duration_s"]))
            Z.append(szcore(r["ref"], ev, r["duration_s"], **szkw))
        return aggregate(A), aggregate(Z)

    with stage("val_eval"):
        jobs = [(c, k, t) for c in combos for (vn, k), t in thr_sel.items() if vn == cname(c) and t is not None]
        res = pmap(eval_job, [(c, t) for c, _, t in jobs])
        wm = []
        for v in range(V):
            y = np.concatenate([d["y"][d["wmask"]] for d in store.values() if d["split"] == "val"])
            p = np.concatenate([d["probs"][v][d["wmask"]] for d in store.values() if d["split"] == "val"])
            wm.append(window_metrics(y, p))
        vg = np.concatenate([d['gate'] for d in store.values() if d['split'] == 'val'])
        gfrac = float(vg.mean())
        oofd = oof.set_index(["variant", "thr"])
        rows = []
        for (c, k, t), (A, Z) in zip(jobs, res):
            o = oofd.loc[(cname(c), t)] if (cname(c), t) in oofd.index else dict(sens=np.nan, fa_per_h=np.nan)
            rows.append(dict(variant=cname(c), rule="{}-of-{}".format(*rule_of(c[0], cfg)), sn=int(variants_m[c[1]][0]),
                             mt=int(variants_m[c[1]][1]), gate=int(c[2]), val_blocked_frac=gfrac if c[2] else 0.0, op=k, thr=t, oof_sens=o.sens, oof_fa_per_h=o.fa_per_h,
                             sens=A["sens"], fa_per_h=A["fa_per_h"], fa_per_24h=A["fa_per_24h"], sz_sens=Z["sens"], sz_prec=Z["prec"],
                             sz_f1=Z["f1"], sz_fa_per_24h=Z["fa_per_24h"], sz_median_latency_s=Z["median_latency_s"],
                             auroc=wm[c[1]]["auroc"], aupr=wm[c[1]]["aupr"]))
        table = pd.DataFrame(rows)
        table.to_csv(out / "variants.csv", index=False)

    with stage("val_curves"):
        vc = pd.DataFrame([r for rs in pmap(curve_job, [("val", c, t) for c in combos for t in grid]) for r in rs])
        vc.to_csv(out / "val_curves.csv", index=False)

    ref_t = table[table.op == f"oof{e.best_target}"].dropna(subset=["oof_fa_per_h"])
    best_row = ref_t.sort_values("oof_fa_per_h").iloc[0]
    bc = next(c for c in combos if cname(c) == best_row.variant)
    bthr = {k: v for (vn, k), v in thr_sel.items() if vn == best_row.variant}
    log("best variant", best_row.variant, "thr", bthr)

    with stage("best_analysis"):
        bv = vc[vc.variant == best_row.variant].sort_values("fa_per_h")
        fa_at = {s: (float(bv[bv.sens >= s].fa_per_h.min()) if (bv.sens >= s).any() else None) for s in e.curve_fa_sens}
        m = bv[bv.sens >= e.refs.SVM.sens].sort_values("fa_per_h")
        matched = m.iloc[0].to_dict() if len(m) else None
        rule, inp_ = rule_of(bc[0], cfg), inputs["val"][(bc[1], bc[2])]
        thr = bthr[f"oof{e.best_target}"]
        A, Z, S_, recs_a, recs_z = [], [], [], [], []
        for rid, r in inp_.items():
            ev = events_from_decisions(decide(r["prob"], thr, rule, r.get("gate")), r["times"], 1.0)
            a_, z_ = any_overlap(r["ref"], ev, r["duration_s"]), szcore(r["ref"], ev, r["duration_s"], **szkw)
            A.append(a_); Z.append(z_); S_.append(rid[0])
            sz = idx[rid]["sz"]
            recs_a += seizure_records(sz, a_, rid[0])
            recs_z += seizure_records(sz, z_, rid[0])
        bd = dict(any_overlap=breakdown(recs_a), szcore=breakdown(recs_z))
        pa, pz = per_subject(A, S_), per_subject(Z, S_)
        ps = pd.DataFrame([dict(subject=s, hours=pa[s]["duration_s"] / 3600, n_sz=pa[s]["tp"] + pa[s]["fn"], sens=pa[s]["sens"],
                                fa_per_h=pa[s]["fa_per_h"], sz_sens=pz[s]["sens"], sz_fa_per_24h=pz[s]["fa_per_24h"],
                                sz_f1=pz[s]["f1"], montage=mont[s]) for s in pa])
        ps.to_csv(out / "best_per_subject.csv", index=False)
        pm = final_models[bc[1]]
        imp = pm.model.booster_.feature_importance("gain")
        imp = pd.DataFrame(dict(feature=pm.feature_names, gain=imp / imp.sum())).sort_values("gain", ascending=False)
        imp.to_csv(out / "best_importance.csv", index=False)
        size = pm.size_report()
        json.dump(dict(best=best_row.to_dict(), thresholds=bthr, fa_at_sens=fa_at, matched_svm=matched, breakdown=bd, size=size,
                       top_features=imp.head(15).to_dict("records")), open(out / "best.json", "w"), indent=1, default=float)

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(bv.fa_per_h, bv.sens, "o-", ms=3, label=f"LightGBM {best_row.variant}")
        for n_, r_ in e.refs.items():
            ax.plot(r_.fa_per_h, r_.sens, "s", ms=8, label=n_)
        ax.set_xscale("log"); ax.set_xlabel("FA/h (any-overlap)"); ax.set_ylabel("Sensitivity"); ax.grid(alpha=.3); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "best_curve.png", dpi=130); plt.close(fig)
        t15 = imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(t15.feature, t15.gain); ax.set_xlabel("gain share"); fig.tight_layout()
        fig.savefig(out / "best_importance.png", dpi=130); plt.close(fig)

        pm.save(config.ARTIFACTS / "patch_lgbm.joblib", variant=best_row.variant, thresholds=bthr, rule=list(rule),
                gate=dict(enabled=bool(bc[2]), lo=gate_cfg.lo, hi=gate_cfg.hi), size=size)
        log("fa_at_sens", fa_at, "matched", matched, "size", size)

    json.dump(TIMES, open(out / "timings.json", "w"), indent=1)
    log("timings", TIMES, "out", out)


if __name__ == "__main__":
    main()
