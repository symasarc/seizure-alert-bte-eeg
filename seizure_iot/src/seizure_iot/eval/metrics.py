import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..seizeit2 import seizure_group
from .postprocess import decide, events_from_decisions


def _arr(ev):
    return np.array([[e.onset, e.offset] if hasattr(e, "onset") else e for e in ev], float).reshape(-1, 2)


def merge_events(ev, merge_s):
    ev = _arr(ev)
    ev = ev[np.argsort(ev[:, 0])]
    out = []
    for on, off in ev:
        if out and on - out[-1][1] <= merge_s:
            out[-1][1] = max(out[-1][1], off)
        else:
            out.append([on, off])
    return np.array(out, float).reshape(-1, 2)


def split_events(ev, max_len_s):
    out = []
    for on, off in ev:
        edges = np.arange(on, off, max_len_s)
        out.extend(zip(edges, np.minimum(edges + max_len_s, off)))
    return np.array(out, float).reshape(-1, 2)


def _overlap(a, b):
    return (a[:, None, 0] <= b[None, :, 1]) & (a[:, None, 1] >= b[None, :, 0])


def _result(tp, fn, fp, duration_s, detected, latency, n_pred=None):
    h = duration_s / 3600
    return dict(
        tp=tp, fn=fn, fp=fp, duration_s=duration_s, n_pred=n_pred,
        sens=tp / (tp + fn) if tp + fn else np.nan,
        prec=tp / (tp + fp) if tp + fp else np.nan,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fn + fp else np.nan,
        fa_per_h=fp / h if h else np.nan, fa_per_24h=fp / h * 24 if h else np.nan,
        detected=np.asarray(detected, bool), latency=np.asarray(latency, float))


def _score(ref, pred, ref_ext, duration_s):
    ov = _overlap(ref_ext, pred)
    detected = ov.any(1)
    fp = int((~ov.any(0)).sum())
    first = pred[ov.argmax(1), 0] if len(pred) else np.zeros(len(ref))
    latency = np.where(detected, first - ref[:, 0], np.nan)
    tp = int(detected.sum())
    return _result(tp, len(ref) - tp, fp, duration_s, detected, latency, len(pred))


def szcore(ref_events, pred_events, duration_s, pre_s=30, post_s=60, merge_s=90, max_len_s=300):
    ref = _arr(ref_events)
    pred = split_events(merge_events(pred_events, merge_s), max_len_s)
    return _score(ref, pred, ref + [-pre_s, post_s], duration_s)


def any_overlap(ref_events, pred_events, duration_s):
    ref = _arr(ref_events)
    return _score(ref, _arr(pred_events), ref, duration_s)


SCORERS = {"szcore": szcore, "any_overlap": any_overlap}


def window_metrics(y, prob, mask=None, thr=0.5):
    y, prob = np.asarray(y).astype(int), np.asarray(prob, float)
    if mask is not None:
        y, prob = y[mask], prob[mask]
    pos, neg = y == 1, y == 0
    p = prob >= thr
    return dict(
        auroc=roc_auc_score(y, prob) if pos.any() and neg.any() else np.nan,
        aupr=average_precision_score(y, prob) if pos.any() else np.nan,
        sens=(p & pos).sum() / pos.sum() if pos.any() else np.nan,
        spec=(~p & neg).sum() / neg.sum() if neg.any() else np.nan)


def aggregate(results):
    tp, fn, fp = (sum(r[k] for r in results) for k in ("tp", "fn", "fp"))
    dur = sum(r["duration_s"] for r in results)
    det = np.concatenate([r["detected"] for r in results]) if results else np.zeros(0, bool)
    lat = np.concatenate([r["latency"] for r in results]) if results else np.zeros(0)
    out = _result(tp, fn, fp, dur, det, lat, sum(r["n_pred"] or 0 for r in results))
    out["median_latency_s"] = float(np.nanmedian(lat)) if np.isfinite(lat).any() else np.nan
    return out


def per_subject(results, subjects):
    groups = {}
    for r, s in zip(results, subjects):
        groups.setdefault(s, []).append(r)
    return {s: aggregate(g) for s, g in sorted(groups.items())}


def seizure_records(seizures, result, subject=""):
    return [dict(subject=subject, vigilance=s.vigilance, sz_group=seizure_group(s.label),
                 detected=bool(d), latency=float(l))
            for s, d, l in zip(seizures, result["detected"], result["latency"])]


def breakdown(records, by=("vigilance", "sz_group")):
    out = {}
    for key in by:
        cats = {}
        for r in records:
            n, d = cats.get(r[key], (0, 0))
            cats[r[key]] = (n + 1, d + r["detected"])
        out[key] = {c: dict(n=n, detected=d, rate=d / n) for c, (n, d) in sorted(cats.items())}
    return out


def sens_fa_curve(prob_by_recording, thresholds, rule=(3, 4), scoring="szcore", hop_s=1.0,
                  max_mean_event_s=300, **score_kw):
    """prob_by_recording: {id: dict(prob, times, ref, duration_s[, gate])}; times are window ends.

    Degenerate guard: at low thresholds nearly every window fires and the predictions fuse into a few
    giant events (sens -> 1, FA/h -> 0). SzCORE also splits events at max_len_s, but for both scorers a
    threshold is dropped when the mean raw predicted-event length exceeds max_mean_event_s, so the curve
    only covers operating points where events are alarm-like. Returns arrays over kept thresholds.
    """
    fn = SCORERS[scoring]
    rows = []
    for thr in thresholds:
        res, lens = [], []
        for r in prob_by_recording.values():
            ev = events_from_decisions(decide(r["prob"], thr, rule, r.get("gate")), r["times"], hop_s)
            lens.extend(ev[:, 1] - ev[:, 0])
            res.append(fn(r["ref"], ev, r["duration_s"], **score_kw))
        if lens and np.mean(lens) > max_mean_event_s:
            continue
        a = aggregate(res)
        rows.append((thr, a["sens"], a["fa_per_h"], a["fa_per_24h"]))
    cols = [np.array(c, float) for c in zip(*rows)] if rows else [np.zeros(0)] * 4
    return dict(zip(("thr", "sens", "fa_per_h", "fa_per_24h"), cols))
