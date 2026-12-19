"""E2 CNN: phone-side confirmer on raw EEG.
A) patch (OOF on train, final on val) -> 8-of-10 candidates at PTHR (cached)
B) raw 30 s segments ending WAIT s after alarm, filtered, 128 Hz (cached)
   train = patch false alarms (hard negatives, subsampled) + crops from all train seizures
C) 1D CNN (5-fold OOF on train subjects + final), val cascade curve with chance sensitivity."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyedflib
import torch
from torch import nn

from e1_patch import make_folds, sz_of
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.signal_processing import design_sos, filter_offline
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import decide, events_from_decisions, rule_of
from seizure_iot import feature_cache as cache
from seizure_iot.models.patch import PatchModel

DS = "seizeit2"
PTHR, WAIT, SEG_S, PAD_S, FS_OUT = 0.5, 10, 30, 60, 128
N_NEG_TRAIN, N_SHIFT = 40000, 3
CACHE = config.RESULTS / "e2_cache"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def index(cfg):
    idx = {}
    for p in sorted((config.FEATURES / DS).glob("*/*.npz")):
        m = cache.read_meta(p)
        rid = (m["subject"], m["run"])
        idx[rid] = dict(path=p, split=m["split"], dur=m["duration_s"],
                        ref=np.array([[s.onset, s.offset] for s in sz_of(rid)], float).reshape(-1, 2),
                        edf=next((config.SEIZEIT2 / rid[0] / "ses-01" / "eeg").glob(f"*_run-{rid[1]}_eeg.edf")))
    tr = sorted({k[0] for k, v in idx.items() if v["split"] == "train"})
    nsz = {s: sum(len(v["ref"]) for k, v in idx.items() if k[0] == s) for s in tr}
    return idx, make_folds(tr, nsz, cfg.e1.cv_folds)


def stage_candidates(cfg, idx, fold_of):
    f = CACHE / "cands.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=True))
    tr = sorted({k[0] for k, v in idx.items() if v["split"] == "train"})
    S = cache.sample_training_set(DS, tr, cfg.e1.neg_ratio, cfg.seed)
    sf = np.array([fold_of[s] for s in S["subject"]])
    folds = list(range(cfg.e1.cv_folds)) + [-1]

    def fit(k):
        m = (sf != k) if k >= 0 else np.ones(len(sf), bool)
        return PatchModel(cfg).fit(S["X"][m], S["y"][m]).set_n_jobs(2)

    with ThreadPoolExecutor(3) as ex:
        models = dict(zip(folds, ex.map(fit, folds)))
    del S
    rule, L = rule_of("seizeit2", cfg), cfg.window.length_s

    def run(rid):
        info = idx[rid]
        z = cache.load(info["path"], ["features", "t0"])
        if not len(z["t0"]):
            return []
        p = models[-1 if info["split"] == "val" else fold_of[rid[0]]].predict_proba(z["features"])
        times = z["t0"] + L
        d = decide(p, PTHR, rule)
        ev = events_from_decisions(d, times)
        st = np.flatnonzero(np.diff(np.concatenate([[0], d.astype(np.int8)])) == 1)
        ref = info["ref"]
        return [(rid[0], rid[1], on, off, times[i],
                 int(bool(len(ref)) and bool(((ref[:, 0] <= off) & (ref[:, 1] >= on)).any())))
                for (on, off), i in zip(ev, st)]

    with ThreadPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(run, list(idx)) for r in rs]
    c = dict(subject=np.array([r[0] for r in rows]), run=np.array([r[1] for r in rows]),
             on=np.array([r[2] for r in rows]), off=np.array([r[3] for r in rows]),
             t_alarm=np.array([r[4] for r in rows]), y=np.array([r[5] for r in rows], np.int8))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, **c)
    return c


def read_segments(edf_path, ends, notch):
    """Filtered 2-ch segments [end-SEG_S, end], causal filter warmed on PAD_S before; resampled to FS_OUT."""
    out = np.zeros((len(ends), 2, SEG_S * FS_OUT), np.float16)
    with pyedflib.EdfReader(str(edf_path)) as r:
        fs = r.getSampleFrequency(0)
        n_tot = min(int(x) for x in r.getNSamples()[:2])
        sos = design_sos(fs, notch=notch)
        step = int(fs // FS_OUT)
        for j, e in enumerate(ends):
            b = int(round(e * fs))
            a = b - int((SEG_S + PAD_S) * fs)
            a0, b0 = max(a, 0), min(b, n_tot)
            if b0 - a0 <= 0:
                continue
            x = np.stack([r.readSignal(i, start=a0, n=b0 - a0) for i in (0, 1)])
            x = np.pad(x, ((0, 0), (a0 - a, b - b0)))
            y = filter_offline(x, sos)[:, -SEG_S * int(fs):][:, ::step]
            out[j] = np.clip(y, -6e4, 6e4)
    return out


def stage_segments(cfg, idx, cands):
    f = CACHE / f"segs_w{WAIT}.npz"
    if f.exists():
        return dict(np.load(f, allow_pickle=True))
    rng = np.random.default_rng(cfg.seed)
    split = np.array([idx[(s, r)]["split"] for s, r in zip(cands["subject"], cands["run"])])
    tr_neg = np.flatnonzero((split == "train") & (cands["y"] == 0))
    keep = np.zeros(len(split), bool)
    keep[split == "val"] = True
    keep[(split == "train") & (cands["y"] == 1)] = True
    keep[rng.choice(tr_neg, min(N_NEG_TRAIN, len(tr_neg)), replace=False)] = True
    items = [dict(subject=s, run=r, end=t + WAIT, y=int(y), split=sp, cand=i)
             for i, (s, r, t, y, sp) in enumerate(zip(cands["subject"], cands["run"], cands["t_alarm"], cands["y"], split))
             if keep[i]]
    for (s, r), v in idx.items():
        if v["split"] != "train":
            continue
        for on, off in v["ref"]:
            for e in np.arange(on + 10, min(off, on + 60) + 1e-6, 5):
                items.append(dict(subject=s, run=r, end=float(e), y=1, split="train", cand=-1))
    df = pd.DataFrame(items)
    notch = cfg.signal.notch_seizeit2

    def job(g):
        (s, r), d = g
        return d.index.values, read_segments(idx[(s, r)]["edf"], d.end.values, notch)

    X = np.zeros((len(df), 2, SEG_S * FS_OUT), np.float16)
    with ThreadPoolExecutor(8) as ex:
        for ii, seg in ex.map(job, df.groupby(["subject", "run"])):
            X[ii] = seg
    out = dict(X=X, **{k: df[k].values for k in df.columns})
    np.savez(f, **out)
    log("segments", len(df), "train pos", int(((df.split == "train") & (df.y == 1)).sum()))
    return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        ch, layers, c_in = [32, 64, 64, 128, 128], [], 2
        for c in ch:
            layers += [nn.Conv1d(c_in, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(4 if c_in != 128 else 2)]
            c_in = c
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * c_in, 1))

    def forward(self, x):
        h = self.f(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


def prep(x):
    x = torch.as_tensor(np.asarray(x, np.float32)) / 50.0
    return torch.sign(x) * torch.log1p(x.abs())


def train(X, y, dev, epochs=12, seed=0):
    torch.manual_seed(seed)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        net.train()
        sel = np.concatenate([rng.choice(pos, len(neg) // 4), neg])
        rng.shuffle(sel)
        for b in range(0, len(sel), 256):
            ii = sel[b:b + 256]
            xb = prep(X[ii])
            if rng.random() < 0.5:
                xb = -xb
            sh = int(rng.integers(0, 256))
            xb = torch.roll(xb, sh, -1).to(dev)
            loss = lossf(net(xb), torch.as_tensor(y[ii], dtype=torch.float32, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


@torch.no_grad()
def predict(net, X, dev):
    net.eval()
    return np.concatenate([torch.sigmoid(net(prep(X[b:b + 1024]).to(dev))).cpu().numpy()
                           for b in range(0, len(X), 1024)]) if len(X) else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = config.RESULTS / f"e2_cnn_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    idx, fold_of = index(cfg)
    cands = stage_candidates(cfg, idx, fold_of)
    log("candidates", len(cands["y"]), "pos", int(cands["y"].sum()))
    S = stage_segments(cfg, idx, cands)
    log("segments loaded", S["X"].shape, "device", dev)

    tr = S["split"] == "train"
    Xtr, ytr = S["X"][tr], S["y"][tr].astype(np.int64)
    ftr = np.array([fold_of[s] for s in S["subject"][tr]])
    oof = np.zeros(len(ytr))
    for k in range(cfg.e1.cv_folds):
        net = train(Xtr[ftr != k], ytr[ftr != k], dev, a.epochs, k)
        oof[ftr == k] = predict(net, Xtr[ftr == k], dev)
        log("fold", k, "done")
    from sklearn.metrics import average_precision_score, roc_auc_score
    hard = S["cand"][tr] >= 0
    log("train OOF auroc (candidates only)", roc_auc_score(ytr[hard], oof[hard]),
        "aupr", average_precision_score(ytr[hard], oof[hard]))
    net = train(Xtr, ytr, dev, a.epochs, 99)
    torch.save(net.state_dict(), out / "phone_cnn.pt")

    va = S["split"] == "val"
    pv = predict(net, S["X"][va], dev)
    cand_v = S["cand"][va]
    rng = np.random.default_rng(cfg.seed)
    vrecs = [(rid, v) for rid, v in idx.items() if v["split"] == "val"]
    shifts = {}
    for rid, v in vrecs:
        sh = []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                r = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                r[:, 1] = np.maximum(r[:, 1], r[:, 0])
                sh.append(r)
            else:
                sh.append(v["ref"])
        shifts[rid] = sh
    by_rec = {}
    for c, p in zip(cand_v, pv):
        by_rec.setdefault((cands["subject"][c], cands["run"][c]), []).append((cands["on"][c], cands["off"][c], p))
    rows = []
    for t in np.concatenate([[-1], np.round(np.arange(0.05, 1.0, 0.05), 2), [0.97, 0.99]]):
        real, ch = [], [[] for _ in range(N_SHIFT)]
        for rid, v in vrecs:
            ev = np.array([[on, off] for on, off, p in by_rec.get(rid, []) if p >= t], float).reshape(-1, 2)
            real.append(any_overlap(v["ref"], ev, v["dur"]))
            for k in range(N_SHIFT):
                ch[k].append(any_overlap(shifts[rid][k], ev, v["dur"]))
        ag = aggregate(real)
        cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
        rows.append(dict(phone_thr=float(t), sens=ag["sens"], fa_per_h=ag["fa_per_h"], chance_sens=cs,
                         excess_sens=ag["sens"] - cs))
    d = pd.DataFrame(rows)
    d.to_csv(out / "val_curve.csv", index=False)
    log("val curve (thr -1 = patch only)\n" + d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
