"""Patch logic, run on every new chunk of raw EEG (what the device firmware does each second):
causal filter -> 4 s windows (1 s hop) -> features -> causal context -> LightGBM -> k-of-n alarm rule.
The final model (E12) uses 6 base features x 5 views = 30 columns; all 39 are computed here (simulation) and the
artifact's `columns` are selected. The device firmware (TinyML) computes only the 6.
Same math as the offline pipeline; results do not depend on how the signal is chunked."""
from collections import deque
from dataclasses import dataclass

import joblib
import numpy as np

from .. import config
from ..config import load_config
from ..signal_processing import design_sos, features, StreamingFilter, StreamingWindower
from ..models.context import StreamingContext

DEFAULT_MODEL = config.ARTIFACTS / "patch_final.joblib"
SHADOW_THRESHOLDS = np.round(np.arange(0.10, 0.95, 0.02), 2)   # 43 candidate thresholds for cloud personalization


@dataclass
class Step:
    t: float          # window end, seconds since recording start
    prob: float       # model seizure probability
    decision: bool    # k-of-n rule fired
    alarm: bool       # rising edge of decision -> raise an alarm
    shadow: np.ndarray = None   # indices of SHADOW_THRESHOLDS whose k-of-n rule had a rising edge now


class ShadowRule:
    """k-of-n rule evaluated in parallel for every candidate threshold (43 comparisons per second).
    Lets the cloud know how many alarms each threshold *would* have raised, without sending EEG."""

    def __init__(self, k, n, thresholds=SHADOW_THRESHOLDS):
        self.k, self.th = k, np.asarray(thresholds)
        self.recent = deque(maxlen=n)
        self.prev = np.zeros(len(self.th), bool)

    def update(self, p):
        self.recent.append(p)
        dec = (np.asarray(self.recent)[:, None] >= self.th[None]).sum(0) >= self.k
        edges = np.flatnonzero(dec & ~self.prev)
        self.prev = dec
        return edges


class PatchEngine:
    def __init__(self, fs, dataset="seizeit2", model_path=DEFAULT_MODEL, threshold=None, n_channels=2):
        cfg = load_config()
        art = joblib.load(model_path)
        self.model = art["model"]
        self.cols = np.asarray(art.get("columns", np.arange(195)))   # E12: final model uses 6 base features (30 columns)
        self.k, self.n = art["k_of_n"]
        self.threshold = float(art["threshold"] if threshold is None else threshold)
        self.fs = fs
        self.length_s = cfg.window.length_s
        self.bands, self.sef = cfg.features.bands, cfg.features.sef
        sos = design_sos(fs, cfg.signal.band, cfg.signal.filter_order, cfg.signal[f"notch_{dataset}"])
        self.filt = StreamingFilter(sos, n_channels)
        self.win = StreamingWindower(fs, cfg.window.length_s, cfg.window.hop_s, n_channels)
        self.ctx = StreamingContext(art["context"]["short_s"], art["context"]["long_s"])
        self.recent = deque(maxlen=self.n)
        self.active = False
        self.shadow = ShadowRule(self.k, self.n)

    def set_threshold(self, threshold):
        self.threshold = float(threshold)

    def push(self, chunk):
        starts, w = self.win.push(self.filt.process(np.nan_to_num(np.asarray(chunk, np.float64))))
        if not len(starts):
            return []
        F = features(w, self.fs, self.bands, self.sef)
        X = np.hstack([F, self.ctx.update(F)]).astype(np.float32)[:, self.cols]
        probs = self.model.predict_proba(X)[:, 1]
        out = []
        for t0, p in zip(starts, probs):
            self.recent.append(p >= self.threshold)
            dec = sum(self.recent) >= self.k
            out.append(Step(float(t0 + self.length_s), float(p), dec, dec and not self.active, self.shadow.update(p)))
            self.active = dec
        return out
