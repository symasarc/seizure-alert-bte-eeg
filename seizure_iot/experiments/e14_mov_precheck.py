"""E14: movement pre-check without a new model.
Uses the out-of-fold test predictions of the final 6-feature model (e11_cv_6f_20261114_162840), recreates its alarm events
(6-of-10 at the fold's generic threshold) and asks: do false alarms coincide with high motion of the EEG module (acc dynamic
RMS over the last 30 s, gyro RMS over the last 30 s), and would a simple motion veto remove them without losing detections?
Needs data/features_mov tables (build_features_mov.py); recordings without movement data are skipped."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from e1_patch import sz_of
from seizure_iot import config
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n

RUN = config.RESULTS / "e11_cv_6f_20261114_162840"
MOV = config.DATA / "features_mov" / "seizeit2"
KN, W30 = (6, 10), 30
PCT = (50, 75, 90, 95)


def load_mov(rid):
    f = MOV / rid[0] / f"{rid[1]}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    names = list(z["names"])
    acc = z["X"][:, names.index("eeg_act30")].astype(np.float64)
    g = np.exp(2 * z["X"][:, names.index("eeg_gyr_lrms")].astype(np.float64))
    ok = ~np.isnan(g)
    c = np.concatenate([[0], np.cumsum(np.where(ok, g, 0))])
    n = np.concatenate([[0], np.cumsum(ok)])
    i1 = np.arange(1, len(g) + 1)
    i0 = np.maximum(i1 - W30, 0)
    cnt = n[i1] - n[i0]
    gyr = np.where(cnt > 0, 0.5 * np.log(np.maximum(c[i1] - c[i0], 0) / np.maximum(cnt, 1) + 1e-12), np.nan)
    if np.isnan(acc).all() and np.isnan(gyr).all():
        return None
    return z["t0"] + 4.0, acc, gyr


def at(t, v, x):
    i = np.searchsorted(t, x, side="right") - 1
    return v[i] if 0 <= i < len(t) and x - t[i] <= 2 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(RUN))
    a = ap.parse_args()
    run = Path(a.run)
    th = pd.read_csv(run / "folds.csv")["t"].to_numpy()
    bg = {"acc": [], "gyr": []}
    ev_rows, on_rows, used = [], [], []
    for k in range(len(th)):
        for rid, (p, t) in joblib.load(run / f"test_preds_fold{k}.joblib").items():
            m = load_mov(rid)
            if m is None or not len(p):
                continue
            tm, acc, gyr = m
            assert len(tm) == len(t), rid
            used.append(rid)
            ref = np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2)
            inside = np.zeros(len(t), bool)
            for o, f in ref:
                inside |= (t >= o - W30) & (t <= f)
            bg["acc"].append(acc[~inside])
            bg["gyr"].append(gyr[~inside])
            ev = events_from_decisions(k_of_n(p >= th[k], *KN), t, hop_s=1)
            hit = ((ref[:, None, 0] <= ev[None, :, 1]) & (ref[:, None, 1] >= ev[None, :, 0])) if len(ev) and len(ref) \
                else np.zeros((len(ref), len(ev)), bool)
            for j, (s, e) in enumerate(ev):
                ev_rows.append(dict(rid=rid, true=bool(hit[:, j].any()), sz=np.flatnonzero(hit[:, j]).tolist(),
                                    acc=at(t, acc, e), gyr=at(t, gyr, e)))
            for i, (o, f) in enumerate(ref):
                on_rows.append(dict(rid=rid, i=i, acc=at(t, acc, o), gyr=at(t, gyr, o),
                                    n_hit=int(hit[i].sum()) if hit.size else 0))
    bgv = {k: np.concatenate(v) if v else np.zeros(0) for k, v in bg.items()}
    E, O = pd.DataFrame(ev_rows), pd.DataFrame(on_rows)
    res = dict(source=str(run.name), thresholds=th.tolist(), n_recordings=len(used),
               subjects=sorted({r[0] for r in used}), background_hours=len(bgv["acc"]) / 3600)
    if E.empty:
        res["note"] = "no alarm events on recordings with movement data"
        E = pd.DataFrame(columns=["rid", "true", "sz", "acc", "gyr"])
    res["n_events"] = len(E)
    res["n_false"] = int((~E["true"]).sum()) if len(E) else 0
    res["n_true_events"] = int(E["true"].sum()) if len(E) else 0
    res["n_seizures"] = len(O)
    res["n_seizures_detected"] = int((O["n_hit"] > 0).sum()) if len(O) else 0
    levels = {}
    for key in ("acc", "gyr"):
        b = bgv[key][~np.isnan(bgv[key])]
        if not len(b):
            continue
        q = {p: float(np.percentile(b, p)) for p in PCT}
        d = dict(bg_percentiles=q)
        for name, sub in (("false_alarms", E[~E["true"]]), ("true_alarms", E[E["true"]]), ("seizure_onsets", O)):
            v = sub[key].to_numpy(float)
            v = v[~np.isnan(v)]
            d[name] = dict(n=len(v), median=float(np.median(v)) if len(v) else None,
                           frac_above_p75=float((v > q[75]).mean()) if len(v) else None,
                           frac_above_p90=float((v > q[90]).mean()) if len(v) else None)
        veto = []
        for p in PCT:
            thr = q[p]
            fa = E[~E["true"] & E[key].notna()]
            fa_v = (fa[key] > thr)
            tr = E[E["true"] & E[key].notna()]
            tr_v = (tr[key] > thr)
            lost_sz = 0
            for i, r in O[O["n_hit"] > 0].iterrows():
                mine = tr[[r["rid"] == x and r["i"] in s for x, s in zip(tr["rid"], tr["sz"])]]
                if len(mine) and (mine[key] > thr).all():
                    lost_sz += 1
            veto.append(dict(bg_percentile=p, threshold=thr, false_removed=int(fa_v.sum()), false_total=len(fa),
                             true_events_vetoed=int(tr_v.sum()), true_events_total=len(tr), seizures_lost=lost_sz,
                             seizures_detected=res["n_seizures_detected"]))
        d["veto"] = veto
        levels[key] = d
    res["levels"] = levels
    out = config.RESULTS / f"e14_precheck_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    json.dump(res, open(out / "precheck.json", "w"), indent=1, default=float)
    L = [f"# E14 movement pre-check ({res['source']})", "",
         f"Recordings with movement data: {res['n_recordings']} ({len(res['subjects'])} subjects: {', '.join(res['subjects'])}), "
         f"background {res['background_hours']:.0f} h. Alarm events: {res['n_events']} "
         f"({res['n_false']} false, {res['n_true_events']} true). Seizures: {res['n_seizures']}, detected {res['n_seizures_detected']}.", ""]
    for key, d in levels.items():
        lab = {"acc": "EEG-module dynamic acc, RMS over last 30 s (log)", "gyr": "EEG-module gyro RMS over last 30 s (log)"}[key]
        L += [f"## {lab}", "", "Background percentiles: " + ", ".join(f"p{p}={v:.2f}" for p, v in d["bg_percentiles"].items()), "",
              "| group | n | median | above bg p75 | above bg p90 |", "|---|---|---|---|---|"]
        for g in ("false_alarms", "true_alarms", "seizure_onsets"):
            s = d[g]
            f = lambda x: "-" if x is None else f"{x:.2f}"
            L.append(f"| {g} | {s['n']} | {f(s['median'])} | {f(s['frac_above_p75'])} | {f(s['frac_above_p90'])} |")
        L += ["", "Motion veto (suppress alarm if level > background percentile):", "",
              "| bg pct | false removed | true events vetoed | seizures lost |", "|---|---|---|---|"]
        for v in d["veto"]:
            L.append(f"| p{v['bg_percentile']} | {v['false_removed']}/{v['false_total']} | "
                     f"{v['true_events_vetoed']}/{v['true_events_total']} | {v['seizures_lost']}/{v['seizures_detected']} |")
        L.append("")
    (out / "precheck.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print("saved", out)


if __name__ == "__main__":
    main()
