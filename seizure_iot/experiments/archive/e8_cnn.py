"""E8: small CNN on raw EEG (EpiDeNet-like idea, Ingolfsson 2023) for the patch.
1) every recording: causal filter (same as pipeline), 256 -> 128 Hz, float16 to data/raw128/seizeit2/<sub>/<run>.npy
2) 4 s windows at the v1 cache times; training sample = all positives + 25x negatives (as E6)
3) CNN, 5 subject folds (OOF on train) + final model; probabilities for every window
4) variants: lgbm (E6 cache), cnn, avg; thresholds + k-of-n from train OOF, val once; feedback personalization."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from e3_personal import run_key
from e6_tune import CACHE, build_index
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot import seizeit2
from seizure_iot.signal_processing import StreamingFilter, design_sos
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

RAW = config.DATA / "raw128" / "seizeit2"
FS, WIN = 128, 512
N_SHIFT, MAX_MEAN_EVENT_S, NEG_SCALE = 3, 120, 0.5
KN = [(6, 10), (8, 10), (4, 5)]
EPOCHS, BATCH = 4, 512
PRED_CACHE = config.RESULTS / "e8_cache" / "pcnn.joblib"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


def to_raw(rec):
    out = RAW / rec.subject / f"{rec.run}.npy"
    if out.exists():
        return 0
    cfg = load_config()
    filt = StreamingFilter(design_sos(rec.fs, cfg.signal.band, cfg.signal.filter_order, cfg.signal.notch_seizeit2), 2)
    parts, start = [], 0.0
    while start < rec.duration_s:
        x, _ = seizeit2.load_eeg(rec, start, start + 1800)
        if x.shape[1] == 0:
            break
        parts.append(filt.process(np.nan_to_num(x))[:, ::2])
        start += 1800
    x = np.concatenate(parts, 1) if parts else np.zeros((2, 0), np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.clip(x, -6e4, 6e4).astype(np.float16))
    return 1


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c_in = [], 2
        for c, k, p in [(16, 7, 4), (32, 5, 4), (32, 5, 4), (64, 3, 2)]:
            layers += [nn.Conv1d(c_in, c, k, padding=k // 2), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(p)]
            c_in = c
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * c_in, 1))

    def forward(self, x):
        h = self.f(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1)).squeeze(1)


def prep(x):
    x = torch.as_tensor(np.asarray(x, np.float32)) / 50.0
    return torch.sign(x) * torch.log1p(x.abs())


def windows(sig, t0):
    s = np.clip((t0 * FS).astype(np.int64), 0, max(sig.shape[1] - WIN, 0))
    idx = s[:, None] + np.arange(WIN)[None]
    idx = np.minimum(idx, sig.shape[1] - 1)
    return sig[:, idx].transpose(1, 0, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = config.RESULTS / f"e8_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)

    recs = seizeit2.list_recordings()
    with ProcessPoolExecutor(a.workers) as ex:
        n_new = sum(ex.map(to_raw, recs, chunksize=4))
    log("raw128 ready, new", n_new)

    idx, fold_of = build_index(cfg)
    P = joblib.load(CACHE)
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]
    sig = lambda r: np.load(RAW / r[0] / f"{r[1]}.npy", mmap_mode="r")

    if PRED_CACHE.exists():
        C = joblib.load(PRED_CACHE)
    else:
        lab = pmap(lambda r: cache.load(idx[r]["path"], ["y", "artifact", "sz_overlap", "t0"]), tr)
        n_pos = sum(int(((z["y"] == 1) & ~z["artifact"]).sum()) for z in lab)
        n_neg = sum(int(((z["y"] == 0) & ~z["artifact"] & (z["sz_overlap"] == 0)).sum()) for z in lab)
        p_neg = NEG_SCALE * cfg.e1.neg_ratio * n_pos / n_neg

        def sample(args):
            r, z, seed = args
            g = np.random.default_rng(seed)
            sel = ((z["y"] == 1) & ~z["artifact"]) | \
                  ((z["y"] == 0) & ~z["artifact"] & (z["sz_overlap"] == 0) & (g.random(len(z["y"])) < p_neg))
            if not sel.any():
                return np.zeros((0, 2, WIN), np.float16), np.zeros(0, np.int8), np.zeros(0, np.int8)
            return windows(np.asarray(sig(r)), z["t0"][sel]).astype(np.float16), z["y"][sel].astype(np.int8), \
                np.full(int(sel.sum()), fold_of[r[0]], np.int8)

        parts = pmap(sample, [(r, z, i) for i, (r, z) in enumerate(zip(tr, lab))], 6)
        X = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts])
        sf = np.concatenate([p[2] for p in parts])
        del parts, lab
        log("train windows", X.shape, "pos", int(y.sum()))

        def train(mask, seed):
            torch.manual_seed(seed)
            g = np.random.default_rng(seed)
            net = Net().to(dev)
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
            ii = np.flatnonzero(mask)
            pw = torch.tensor(float((y[ii] == 0).sum() / max(y[ii].sum(), 1)), device=dev)
            for ep in range(EPOCHS):
                net.train()
                g.shuffle(ii)
                for b in range(0, len(ii), BATCH):
                    j = np.sort(ii[b:b + BATCH])
                    xb = prep(X[j]).to(dev)
                    if g.random() < 0.5:
                        xb = -xb
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        net(xb), torch.as_tensor(y[j], dtype=torch.float32, device=dev), pos_weight=pw)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                log(f"  seed {seed} epoch {ep} loss {loss.item():.4f}")
            return net.eval()

        @torch.no_grad()
        def infer(net, r):
            t0 = cache.load(idx[r]["path"], ["t0"])["t0"]
            if not len(t0):
                return np.zeros(0, np.float32)
            s = np.asarray(sig(r))
            outp = []
            for b in range(0, len(t0), 4096):
                outp.append(torch.sigmoid(net(prep(windows(s, t0[b:b + 4096])).to(dev))).cpu().numpy())
            return np.concatenate(outp).astype(np.float32)

        C = {}
        for f in list(range(cfg.e1.cv_folds)) + [-1]:
            net = train((sf != f) if f >= 0 else np.ones(len(y), bool), f + 20)
            tgt = [r for r in tr if fold_of[r[0]] == f] if f >= 0 else va
            for r in tgt:
                C[r] = infer(net, r)
            if f < 0:
                torch.save(net.state_dict(), out / "cnn.pt")
            log("fold", f, "done")
        del X
        PRED_CACHE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(C, PRED_CACHE)
    log("CNN params", sum(p.numel() for p in Net().parameters()))

    rng = np.random.default_rng(cfg.seed)
    shifts = {}
    for r in va:
        v, sh = idx[r], []
        for _ in range(N_SHIFT):
            if len(v["ref"]) and v["dur"] > 1200:
                q = (v["ref"] + rng.uniform(600, v["dur"] - 600)) % v["dur"]
                q[:, 1] = np.maximum(q[:, 1], q[:, 0])
                sh.append(q)
            else:
                sh.append(v["ref"])
        shifts[r] = sh

    def events(var, r, p):
        d = P[r]
        if d is None:
            return np.zeros((0, 2))
        pr = {"lgbm": d["pe"], "cnn": C[r], "avg": (d["pe"] + C[r]) / 2}[var]
        return events_from_decisions(k_of_n(pr >= p["t"], p["k"], p["n"]), d["t"])

    def evaluate(rids, var, p, chance=False, per=None):
        real, ch, lens = [], [[] for _ in range(N_SHIFT)], []
        for r in rids:
            ev = events(var, r, per.get(r, p) if per else p)
            lens.append(ev[:, 1] - ev[:, 0])
            real.append(any_overlap(idx[r]["ref"], ev, idx[r]["dur"]))
            if chance:
                for j in range(N_SHIFT):
                    ch[j].append(any_overlap(shifts[r][j], ev, idx[r]["dur"]))
        a = aggregate(real)
        ln = np.concatenate(lens)
        res = dict(sens=a["sens"], fa_per_h=a["fa_per_h"], mean_event_s=float(ln.mean()) if len(ln) else 0.0)
        if chance:
            cs = float(np.mean([aggregate(c)["sens"] for c in ch]))
            res.update(chance=cs, excess=a["sens"] - cs)
        return res

    tg = np.round(np.arange(0.1, 0.96, 0.02), 2)
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))
    rows = []
    for var in ("lgbm", "cnn", "avg"):
        grid = [dict(k=k, n=n, t=t) for k, n in KN for t in tg]
        res = pmap(lambda p: evaluate(tr, var, p), grid, 8)
        O = pd.DataFrame([dict(**p, **x) for p, x in zip(grid, res)])
        for tgt in (10, 5):
            b = O[(O.fa_per_h <= tgt) & (O.mean_event_s <= MAX_MEAN_EVENT_S)].sort_values("sens").iloc[-1]
            p = dict(k=int(b.k), n=int(b.n), t=float(b.t))
            v = evaluate(va, var, p, chance=True)
            rows.append(dict(variant=var, mode=f"generic_fa{tgt}", params=str(p), train_sens=b.sens, train_fa=b.fa_per_h,
                             **{f"val_{k}": x for k, x in v.items()}))
            if tgt != 10:
                continue
            stats = {}
            for r in va:
                for t in tg:
                    a2 = any_overlap(idx[r]["ref"], events(var, r, {**p, "t": t}), idx[r]["dur"])
                    stats[(r, t)] = (a2["fp"], int(a2["detected"].sum()), len(idx[r]["ref"]))
            per = {}
            for s, runs in pats.items():
                hist_h = 0.0
                for i, r in enumerate(runs):
                    if hist_h >= 2 and i > 0:
                        past = runs[:i]
                        fa = {t: sum(stats[(q, t)][0] for q in past) / hist_h for t in tg}
                        nsz = sum(stats[(q, tg[0])][2] for q in past)
                        okf = [t for t in tg if fa[t] <= 5]
                        t_fa = okf[0] if okf else tg[-1]
                        if nsz:
                            caught = [t for t in tg if sum(stats[(q, t)][1] for q in past) >= nsz]
                            t_sel = min(t_fa, caught[-1] if caught else tg[0])
                        else:
                            t_sel = t_fa
                        per[r] = {**p, "t": float(t_sel)}
                    hist_h += idx[r]["dur"] / 3600
            v = evaluate(va, var, p, chance=True, per=per)
            rows.append(dict(variant=var, mode="feedback_fa5", params=str(p), **{f"val_{k}": x for k, x in v.items()}))
        log(var, "done")
    R = pd.DataFrame(rows)
    R.to_csv(out / "final.csv", index=False)
    log("E8 (train-selected, val once)\n" + R.drop(columns=["params"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
