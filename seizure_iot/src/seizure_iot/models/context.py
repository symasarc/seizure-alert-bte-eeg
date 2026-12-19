"""Causal context features (E1c): per feature a short EMA, a long EMA mean/variance, their difference and z-score.
Output per window: [F, short, short - long, (short - long) / std_long, std_long]. Offline and streaming give the same
numbers; the streaming state is 3 x n_features floats (what the patch keeps in RAM)."""
import numpy as np
from scipy.signal import lfilter

SHORT_S, LONG_S = 10, 300


def _ema(x, tau, zi):
    a = 1.0 / tau
    return lfilter([a], [1, -(1 - a)], x, axis=0, zi=zi)


class StreamingContext:
    def __init__(self, short_s=SHORT_S, long_s=LONG_S):
        self.short_s, self.long_s = short_s, long_s
        self.zi = None

    def update(self, F):
        F = np.asarray(F, np.float64)
        if not len(F):
            return np.zeros((0, F.shape[1] * 4), np.float32)
        if self.zi is None:
            x0 = F[:1]
            self.zi = dict(s=(1 - 1 / self.short_s) * x0, m=(1 - 1 / self.long_s) * x0, v=np.zeros_like(x0))
        s, self.zi["s"] = _ema(F, self.short_s, self.zi["s"])
        m, self.zi["m"] = _ema(F, self.long_s, self.zi["m"])
        v, self.zi["v"] = _ema((F - m) ** 2, self.long_s, self.zi["v"])
        d = s - m
        return np.hstack([s, d, d / np.sqrt(v + 1e-9), np.sqrt(v)]).astype(np.float32)


def context(F, short_s=SHORT_S, long_s=LONG_S):
    return StreamingContext(short_s, long_s).update(F)


def with_context(F, short_s=SHORT_S, long_s=LONG_S):
    F = np.asarray(F)
    return np.hstack([F, context(F, short_s, long_s)]).astype(np.float32)
