import numpy as np

from ..config import load_config


def rule_of(name=None, cfg=None):
    a = (cfg or load_config()).alarm
    r = a.rules[name or a.rule]
    return r["k"], r["n"]


def binarize(prob, thr):
    return np.asarray(prob) >= thr


def k_of_n(binary, k, n):
    b = np.asarray(binary, np.int32)
    c = np.concatenate([[0], np.cumsum(b)])
    i = np.arange(1, len(b) + 1)
    return (c[i] - c[np.maximum(i - n, 0)]) >= k


def decide(prob, thr, rule=None, gate=None):
    d = k_of_n(binarize(prob, thr), *(rule or rule_of()))
    return d & ~np.asarray(gate, bool) if gate is not None else d


def alarms(decisions, times, refractory_s=None):
    refractory_s = load_config().alarm.refractory_s if refractory_s is None else refractory_s
    d = np.asarray(decisions, bool)
    t = np.asarray(times, float)
    cand = t[d & ~np.concatenate([[False], d[:-1]])]
    out, last = [], -np.inf
    for a in cand:
        if a - last >= refractory_s:
            out.append(a)
            last = a
    return np.array(out, float)


def events_from_decisions(decisions, times, hop_s=1.0):
    """Positive run -> [first decision time - hop, last decision time]; decision times are window ends."""
    d = np.asarray(decisions, bool).astype(np.int8)
    t = np.asarray(times, float)
    edge = np.diff(np.concatenate([[0], d, [0]]))
    s, e = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1) - 1
    return np.stack([t[s] - hop_s, t[e]], 1).reshape(-1, 2)
