import numpy as np

from .. import config
from .. import feature_cache as cache

MONTAGES = ("left", "right", "generalized")


def calibration_stats(X, t0, minutes=60, length_s=4):
    m = np.asarray(t0) + length_s <= minutes * 60
    if not m.any():
        raise ValueError("empty calibration period")
    q1, med, q3 = np.nanpercentile(X[m], [25, 50, 75], axis=0)
    iqr = q3 - q1
    return med.astype(np.float32), np.where(iqr > 1e-6, iqr, 1.0).astype(np.float32)


def earliest_run_path(dataset, subject):
    return min((config.FEATURES / dataset / subject).glob("*.npz"), key=lambda p: p.stem)


class Preprocessor:
    def __init__(self, subject_norm=False, montage=False, calibration_min=60):
        self.subject_norm, self.montage, self.calibration_min = subject_norm, montage, calibration_min
        self.stats = {}

    def calibrate(self, subject, X, t0):
        """Statistics from the first calibration_min minutes of the subject's earliest run only."""
        self.stats[subject] = calibration_stats(X, t0, self.calibration_min)

    def calibrate_from_cache(self, dataset, subjects):
        for s in subjects:
            a = cache.load(earliest_run_path(dataset, s), ["features", "t0"])
            self.calibrate(s, a["features"], a["t0"])
        return self

    def feature_names(self, base):
        return list(base) + ([f"montage_{m}" for m in MONTAGES] if self.montage else [])

    def transform(self, X, subject, montage):
        """subject/montage: scalar (one recording) or per-row arrays."""
        X = np.asarray(X, np.float32)
        if self.subject_norm:
            X = X.copy()
            scalar = np.ndim(subject) == 0
            for s in ([subject] if scalar else np.unique(subject)):
                m = slice(None) if scalar else np.asarray(subject) == s
                med, iqr = self.stats[s]
                X[m] = (X[m] - med) / iqr
        if self.montage:
            oh = (np.asarray(montage)[..., None] == np.array(MONTAGES)).astype(np.float32)
            X = np.hstack([X, np.broadcast_to(oh, (len(X), len(MONTAGES)))])
        return X

    def state(self):
        return dict(subject_norm=self.subject_norm, montage=self.montage,
                    calibration_min=self.calibration_min, stats=self.stats)

    @classmethod
    def from_state(cls, st):
        p = cls(st["subject_norm"], st["montage"], st["calibration_min"])
        p.stats = st["stats"]
        return p


def amplitude_gate(raw_rms, lo=13.0, hi=150.0):
    """True = window blocked (any channel raw RMS outside [lo, hi] uV)."""
    r = np.asarray(raw_rms)
    return ((r < lo) | (r > hi)).any(axis=1)
