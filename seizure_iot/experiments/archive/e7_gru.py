"""E7: recurrent patch model. A small GRU reads the 39 per-second features as a stream and learns its own memory
(instead of hand-made 10 s / 5 min context). ~20K parameters (~20 KB int8).
Variants on val: lgbm (E6 context model, cached), gru, avg (mean of both).
Thresholds + k-of-n from train OOF (5 subject folds), val once; then online feedback personalization (as E6)."""
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from e3_personal import run_key
from e6_tune import CACHE, build_index
from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.eval.metrics import aggregate, any_overlap
from seizure_iot.eval.postprocess import events_from_decisions, k_of_n
from seizure_iot import feature_cache as cache

N_SHIFT, MAX_MEAN_EVENT_S = 3, 120
CHUNK, BURN, BATCH, STEPS, HIDDEN = 600, 60, 64, 3000, 64
KN = [(6, 10), (8, 10), (4, 5)]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def pmap(fn, items, w=8):
    with ThreadPoolExecutor(w) as ex:
        return list(ex.map(fn, items))


class GRU(nn.Module):
    def __init__(self, d_in=39, h=HIDDEN):
        super().__init__()
        self.rnn = nn.GRU(d_in, h, batch_first=True)
        self.head = nn.Linear(h, 1)

    def forward(self, x, h0=None):
        o, h = self.rnn(x, h0)
        return self.head(o).squeeze(-1), h


def train_gru(recs, data, dev, seed):
    g = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = GRU().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    lens = np.array([len(data[r]["y"]) for r in recs])
    ok = lens > CHUNK
    recs = [r for r, o in zip(recs, ok) if o]
    lens = lens[ok]
    sz_pos = [(i, j) for i, r in enumerate(recs) for j in np.flatnonzero(np.diff(np.concatenate([[0], data[r]["y"]])) == 1)]
    pw = torch.tensor(10.0, device=dev)
    for step in range(STEPS):
        X, Y, M = [], [], []
        for b in range(BATCH):
            if b % 2 == 0 and sz_pos:
                i, j = sz_pos[g.integers(len(sz_pos))]
                s = int(np.clip(j - g.integers(BURN + 30, CHUNK - 30), 0, lens[i] - CHUNK))
            else:
                i = int(g.choice(len(recs), p=lens / lens.sum()))
                s = int(g.integers(0, lens[i] - CHUNK))
            d = data[recs[i]]
            X.append(d["x"][s:s + CHUNK])
            Y.append(d["y"][s:s + CHUNK])
            M.append(d["m"][s:s + CHUNK])
        x = torch.as_tensor(np.stack(X).astype(np.float32), device=dev)
        y = torch.as_tensor(np.stack(Y).astype(np.float32), device=dev)
        m = torch.as_tensor(np.stack(M), device=dev)
        m[:, :BURN] = False
        if g.random() < 0.5:
            x = x + 0.05 * torch.randn_like(x)
        logit, _ = net(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logit[m], y[m], pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0:
            log(f"  step {step} loss {loss.item():.4f}")
    return net


@torch.no_grad()
def run_gru(net, x, dev):
    net.eval()
    out, h = [], None
    for s in range(0, len(x), 20000):
        lo, h = net(torch.as_tensor(x[s:s + 20000].astype(np.float32), device=dev)[None], h)
        out.append(torch.sigmoid(lo[0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def main():
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = config.RESULTS / f"e7_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True)
    idx, fold_of = build_index(cfg)
    P = joblib.load(CACHE)
    tr = [r for r, v in idx.items() if v["split"] == "train"]
    va = [r for r, v in idx.items() if v["split"] == "val"]

    samp = np.vstack([f[::50] for f in pmap(lambda r: cache.load(idx[r]["path"], ["features"])["features"], tr[::5])
                      if len(f)])
    lo, hi = np.percentile(samp, 1, 0), np.percentile(samp, 99, 0)
    mu, sd = np.clip(samp, lo, hi).mean(0), np.clip(samp, lo, hi).std(0) + 1e-6
    del samp

    def ld(r):
        z = cache.load(idx[r]["path"], ["features", "y", "artifact", "sz_overlap"])
        y = z["y"].astype(np.int8)
        return r, dict(x=((np.clip(z["features"], lo, hi) - mu) / sd).astype(np.float16), y=y,
                       m=~z["artifact"] & ((y == 1) | (z["sz_overlap"] == 0)))

    data = dict(pmap(ld, list(idx), 8))
    log("data ready", dev)

    G = {}
    for f in list(range(cfg.e1.cv_folds)) + [-1]:
        recs = [r for r in tr if fold_of[r[0]] != f] if f >= 0 else tr
        net = train_gru(recs, data, dev, seed=f + 10)
        tgt = [r for r in tr if fold_of[r[0]] == f] if f >= 0 else va
        for r in tgt:
            G[r] = run_gru(net, data[r]["x"], dev) if len(data[r]["x"]) else np.zeros(0)
        if f < 0:
            torch.save(net.state_dict(), out / "gru.pt")
        log("fold", f, "done")
    n_params = sum(p.numel() for p in GRU().parameters())
    log("GRU params", n_params)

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

    def prob(var, r):
        d = P[r]
        if d is None:
            return None, None
        if var == "lgbm":
            return d["pe"], d["t"]
        if var == "gru":
            return G[r], d["t"]
        return (d["pe"] + G[r]) / 2, d["t"]

    def events(var, r, p):
        pr, t = prob(var, r)
        if pr is None:
            return np.zeros((0, 2))
        return events_from_decisions(k_of_n(pr >= p["t"], p["k"], p["n"]), t)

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
    rows = []
    pats = {}
    for r in va:
        pats.setdefault(r[0], []).append(r)
    for s in pats:
        pats[s].sort(key=lambda r: run_key(r[1]))
    for var in ("lgbm", "gru", "avg"):
        grid = [dict(k=k, n=n, t=t) for k, n in KN for t in tg]
        res = pmap(lambda p: evaluate(tr, var, p), grid, 8)
        O = pd.DataFrame([dict(**p, **x) for p, x in zip(grid, res)])
        O.to_csv(out / f"oof_{var}.csv", index=False)
        for tgt in (10, 5):
            b = O[(O.fa_per_h <= tgt) & (O.mean_event_s <= MAX_MEAN_EVENT_S)].sort_values("sens").iloc[-1]
            p = dict(k=int(b.k), n=int(b.n), t=float(b.t))
            v = evaluate(va, var, p, chance=True)
            rows.append(dict(variant=var, mode=f"generic_fa{tgt}", params=str(p), train_sens=b.sens, train_fa=b.fa_per_h,
                             **{f"val_{k}": x for k, x in v.items()}))
            if tgt == 10:
                stats = {}
                for r in va:
                    for t in tg:
                        a = any_overlap(idx[r]["ref"], events(var, r, {**p, "t": t}), idx[r]["dur"])
                        stats[(r, t)] = (a["fp"], int(a["detected"].sum()), len(idx[r]["ref"]))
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
    log("E7 (train-selected, val once)\n" + R.drop(columns=["params"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
