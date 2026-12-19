"""E12: SHAP analysis of the deployed patch model (train-only twin, sub-001..096) + feature pruning for TinyML.
Part A (interpretation, val subjects 097..125): exact TreeSHAP via LightGBM pred_contrib (log-odds units).
  Sets: seizure windows (y=1, no artifact), normal windows (random y=0, no seizure overlap),
        false-alarm windows (y=0, no seizure overlap, 6-of-10 decision on at threshold 0.5 = windows that ring).
  Groupings: 195 columns -> base feature (39) x view (raw, ema10, dev, z, std300); family; channel.
Part B (--prune): rank the 39 base features by mean |SHAP| on the TRAINING sample (no val leakage),
  retrain with the top-K base features (all 5 views each), evaluate on val: window AUROC, event sens/FA at the
  deployed threshold 0.5, and best sens with FA <= 10/h (same val-selected rule for every K, relative comparison)."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from e1_patch import sz_of
from e1c_context import context
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.signal_processing import FEATURE_NAMES
from seizure_iot.eval.metrics import any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DS, KN, TH, NEG_RATIO = "seizeit2", (6, 10), 0.5, 25
VIEWS = ["raw", "ema10", "dev", "z", "std300"]
NAMES = [f"{f}|{v}" for v in VIEWS for f in FEATURE_NAMES]
BASE = np.array([n.split("|")[0] for n in NAMES])
VIEW = np.array([n.split("|")[1] for n in NAMES])
TG = np.round(np.arange(0.1, 0.96, 0.02), 2)
KS = [39, 25, 15, 10, 6]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def family(f):
    n = f.split("_", 1)[-1]
    if f == "xcorr":
        return "xcorr"
    if n in ("line_length", "log_var", "rms") or n.startswith("logpow"):
        return "amplitude/power"
    if n.startswith("rel"):
        return "relative power"
    if n == "sef":
        return "sef"
    return "shape (zcr/hjorth/skew/kurt)"


def channel(f):
    return "ch0 (BTE left)" if f.startswith("ch0") else "ch1 (cross-head)" if f.startswith("ch1") else "both"


def recs(split):
    out = []
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        if (m["split"] == "train") == (split == "train"):
            out.append(dict(path=p, rid=(m["subject"], m["run"]), dur=m["duration_s"]))
    return out


def load_X(path):
    z = cache.load(path, ["features", "t0", "y", "artifact", "sz_overlap"])
    F = z["features"]
    X = np.hstack([F, context(F)]).astype(np.float32) if len(F) else np.zeros((0, 195), np.float32)
    return X, z


def shap_of(model, X):
    return model.booster_.predict(X, pred_contrib=True)[:, :-1].astype(np.float32)


def part_a(model, out, rng):
    sets = {"seizure": [], "normal": [], "false_alarm": []}
    for r in recs("val"):
        X, z = load_X(r["path"])
        if not len(X):
            continue
        p = model.predict_proba(X)[:, 1]
        clean = ~z["artifact"]
        neg = (z["y"] == 0) & clean & (z["sz_overlap"] == 0)
        on = k_of_n(p >= TH, *KN)
        pos = np.flatnonzero((z["y"] == 1) & clean)
        fa = np.flatnonzero(neg & on)
        nrm = np.flatnonzero(neg & (rng.random(len(X)) < 0.004))
        fa = rng.choice(fa, min(len(fa), 400), replace=False) if len(fa) else fa
        for k, ix in (("seizure", pos), ("normal", nrm), ("false_alarm", fa)):
            if len(ix):
                sets[k].append((X[ix], p[ix], r["rid"][0]))
        log(r["rid"], len(pos), len(nrm), len(fa))
    S, Xs, P = {}, {}, {}
    for k, v in sets.items():
        Xs[k] = np.vstack([a[0] for a in v])
        P[k] = np.concatenate([a[1] for a in v])
        S[k] = shap_of(model, Xs[k])
        log(k, Xs[k].shape)
    joblib.dump(dict(S=S, X=Xs, P=P, names=NAMES), out / "shap_val.joblib")

    # balanced reference set: seizure + equal-size normal (importance = mean |SHAP|)
    n = min(len(S["seizure"]), len(S["normal"]))
    ref = np.vstack([S["seizure"][rng.choice(len(S["seizure"]), n, replace=False)],
                     S["normal"][rng.choice(len(S["normal"]), n, replace=False)]])
    imp = np.abs(ref).mean(0)
    gain = model.booster_.feature_importance("gain")
    T = pd.DataFrame(dict(name=NAMES, base=BASE, view=VIEW, family=[family(b) for b in BASE],
                          channel=[channel(b) for b in BASE], mean_abs_shap=imp, share=imp / imp.sum(),
                          gain_share=gain / gain.sum(),
                          mean_shap_seizure=S["seizure"].mean(0), mean_shap_normal=S["normal"].mean(0),
                          mean_shap_false_alarm=S["false_alarm"].mean(0)))
    T.sort_values("share", ascending=False).to_csv(out / "shap_columns.csv", index=False)
    grp = {g: T.groupby(g)[["share", "gain_share"]].sum().sort_values("share", ascending=False)
           for g in ("base", "view", "family", "channel")}
    for g, d in grp.items():
        d.to_csv(out / f"shap_by_{g}.csv")

    # which feature families push seizure vs false-alarm windows up (signed, log-odds)
    def fam_signed(k):
        return pd.Series(S[k].mean(0), index=T.family).groupby(level=0).sum()
    signed = pd.DataFrame({k: fam_signed(k) for k in S}).round(3)
    signed.loc["(sum = logit - base)"] = signed.sum()
    signed.to_csv(out / "signed_by_family.csv")
    vsigned = pd.DataFrame({k: pd.Series(S[k].mean(0), index=T.view).groupby(level=0).sum() for k in S}).round(3)
    vsigned.to_csv(out / "signed_by_view.csv")

    top = T.sort_values("share", ascending=False)
    summary = dict(
        n=dict((k, int(len(v))) for k, v in S.items()),
        top10_columns=top.head(10)[["name", "share", "gain_share"]].round(4).to_dict("records"),
        top1_share=float(top.share.iloc[0]), top10_share=float(top.share.head(10).sum()),
        n_columns_for_90pct=int((top.share.cumsum() < 0.9).sum() + 1),
        **{f"by_{g}": d.round(4).to_dict("index") for g, d in grp.items()},
        signed_by_family=signed.to_dict(), signed_by_view=vsigned.to_dict(),
        mean_prob=dict((k, float(v.mean())) for k, v in P.items()))
    json.dump(summary, open(out / "summary_a.json", "w"), indent=1, default=float)
    plots(T, grp, S, Xs, out)
    log("TOP 15\n" + top.head(15)[["name", "share", "gain_share", "mean_shap_seizure",
                                    "mean_shap_false_alarm"]].round(4).to_string(index=False))
    for g, d in grp.items():
        log(f"BY {g.upper()}\n" + d.round(4).to_string())
    log("SIGNED BY FAMILY (mean log-odds contribution)\n" + signed.to_string())
    log("SIGNED BY VIEW\n" + vsigned.to_string())
    return T


def plots(T, grp, S, Xs, out):
    top = T.sort_values("share", ascending=False).head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.name, top.share * 100, color="#3b6fb6", label="SHAP")
    ax.scatter(top.gain_share * 100, top.name, color="#d0632b", zorder=3, s=14, label="gain")
    ax.set_xlabel("share of importance (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "top20.png", dpi=150)
    plt.close(fig)

    # beeswarm-like: seizure + normal windows, colour = feature value percentile
    idx = T.sort_values("share", ascending=False).index[:15][::-1]
    Sb = np.vstack([S["seizure"], S["normal"]])
    Xb = np.vstack([Xs["seizure"], Xs["normal"]])
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Sb), min(len(Sb), 6000), replace=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    for row, j in enumerate(idx):
        v = Xb[sub, j]
        c = (np.argsort(np.argsort(v)) / max(len(v) - 1, 1))
        ax.scatter(Sb[sub, j], row + rng.uniform(-0.3, 0.3, len(sub)), c=c, cmap="coolwarm", s=2, alpha=0.5)
    ax.set_yticks(range(len(idx)), [NAMES[j] for j in idx])
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("SHAP value (log-odds); colour: feature value low (blue) -> high (red)")
    fig.tight_layout()
    fig.savefig(out / "beeswarm.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, g in zip(axs, ("view", "family")):
        d = grp[g][::-1]
        ax.barh(d.index, d.share * 100, color="#3b6fb6")
        ax.set_xlabel("share of |SHAP| (%)")
        ax.set_title(g)
    fig.tight_layout()
    fig.savefig(out / "groups.png", dpi=150)
    plt.close(fig)

    fam = pd.DataFrame({k: pd.Series(S[k].mean(0), index=T.family).groupby(level=0).sum() for k in S})
    fig, ax = plt.subplots(figsize=(7, 3.5))
    fam.plot.barh(ax=ax, color={"seizure": "#c0392b", "normal": "#7f8c8d", "false_alarm": "#e67e22"})
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("mean SHAP (log-odds), positive = pushes toward alarm")
    fig.tight_layout()
    fig.savefig(out / "seizure_vs_false_alarm.png", dpi=150)
    plt.close(fig)


def part_b(model, out, cfg):
    tr = recs("train")
    pool = ThreadPoolExecutor(6)
    lab = list(pool.map(lambda r: cache.load(r["path"], ["y", "artifact", "sz_overlap"]), tr))
    n_pos = sum(int(((a["y"] == 1) & ~a["artifact"]).sum()) for a in lab)
    n_neg = sum(int(((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0)).sum()) for a in lab)
    p_neg = NEG_RATIO * n_pos / n_neg

    def sample(i):
        a, g = lab[i], np.random.default_rng(i)
        sel = ((a["y"] == 1) & ~a["artifact"]) | \
              ((a["y"] == 0) & ~a["artifact"] & (a["sz_overlap"] == 0) & (g.random(len(a["y"])) < p_neg))
        if not sel.any():
            return np.zeros((0, 195), np.float32), np.zeros(0, np.int8)
        return load_X(tr[i]["path"])[0][sel], a["y"][sel].astype(np.int8)
    parts = list(pool.map(sample, range(len(tr))))
    X = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    del parts, lab
    log("train sample", X.shape, int(y.sum()))

    St = shap_of(model, X)
    rank = pd.Series(np.abs(St).mean(0), index=BASE).groupby(level=0).sum().sort_values(ascending=False)
    rank.to_csv(out / "train_rank_base.csv")
    del St
    lg = dict(cfg.patch.lgbm)
    for k in ("pos_weight", "n_jobs"):
        lg.pop(k, None)
    lg.update(verbose=-1, random_state=cfg.seed, n_jobs=12, scale_pos_weight=float((y == 0).sum() / y.sum()))
    models = {}
    for K in KS:
        cols = np.flatnonzero(np.isin(BASE, rank.index[:K]))
        mdl = LGBMClassifier(**lg).fit(X[:, cols], y).set_params(n_jobs=4)
        df = mdl.booster_.trees_to_dataframe()
        models[K] = (cols, mdl, int(df.split_feature.isna().sum()), len(df))
        log("fit K", K, len(cols))
    del X, y

    va = recs("val")
    acc = {K: dict(y=[], p=[], st={th: [0, 0, 0] for th in TG}) for K in KS}
    H = 0.0
    for r in va:
        Xv, z = load_X(r["path"])
        if not len(Xv):
            continue
        ref = np.array([[s.onset, s.offset] for s in sz_of(r["rid"])], float).reshape(-1, 2)
        t = z["t0"] + 4
        H += r["dur"] / 3600
        keep = ~z["artifact"]
        for K, (cols, mdl, *_ ) in models.items():
            p = mdl.predict_proba(Xv[:, cols])[:, 1]
            sub = np.flatnonzero(keep)[::10]
            acc[K]["y"].append(z["y"][sub])
            acc[K]["p"].append(p[sub])
            for th in TG:
                ev = events_from_decisions(k_of_n(p >= th, *KN), t)
                a = any_overlap(ref, ev, r["dur"])
                s = acc[K]["st"][th]
                s[0] += a["fp"]
                s[1] += int(a["detected"].sum())
                s[2] += len(ref)
        log("val", r["rid"])
    rows = []
    for K, (cols, mdl, leaves, nodes) in models.items():
        a = acc[K]
        yy, pp = np.concatenate(a["y"]), np.concatenate(a["p"])
        st = a["st"]
        n_sz = st[TG[0]][2]
        fixed = st[TH]
        ok = [(st[th][1] / n_sz, st[th][0] / H, th) for th in TG if st[th][0] / H <= 10]
        best = max(ok) if ok else (np.nan, np.nan, np.nan)
        rows.append(dict(K_base=K, n_columns=len(cols), base=", ".join(rank.index[:K]) if K <= 15 else "",
                         auroc=roc_auc_score(yy == 1, pp), sens_t05=fixed[1] / n_sz, fa_t05=fixed[0] / H,
                         best_sens_fa10=best[0], best_fa=best[1], best_t=best[2], leaves=leaves, nodes=nodes))
    R = pd.DataFrame(rows)
    R.to_csv(out / "prune.csv", index=False)
    log("RANK (train, base)\n" + (rank / rank.sum()).round(4).to_string())
    log("PRUNE\n" + R.drop(columns="base").round(3).to_string(index=False))
    log("bases K<=15:\n" + "\n".join(f"{r.K_base}: {r.base}" for r in R.itertuples() if r.base))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--skip-a", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    out = config.RESULTS / f"e12_shap_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    model = joblib.load(config.ARTIFACTS / "patch_trainonly.joblib")["model"]
    model.set_params(n_jobs=8)
    log("out", out)
    if not a.skip_a:
        part_a(model, out, np.random.default_rng(cfg.seed))
    if a.prune:
        part_b(model, out, cfg)


if __name__ == "__main__":
    main()
