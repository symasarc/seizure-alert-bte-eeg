# Signal processing, in three steps:
# 1) Filter:   causal 0.5-40 Hz band-pass + 50 Hz notch (removes offset, drift, mains hum, muscle noise).
# 2) Windows:  4 s windows, a new one every 1 s.
# 3) Features: 39 numbers per window. Per channel (19): 8 time-domain + 5 log band powers + 5 relative band powers
#              + spectral edge frequency. Plus 1 cross-correlation between the two channels.
# "Streaming" classes keep state between calls, so the signal can arrive in pieces (live device) and the result
# is identical to processing the whole recording at once (tested).

# Where each choice comes from:
# - Band-pass 0.5-40 Hz: our choice between published ranges (SeizeIT2 paper / Bhagubai 2025: 1-25 Hz;
#   ChronoNet in the same paper: 0.5-60 Hz; e-Glass / Zanetti 2025: 1-20 Hz). Compared with them in E13.
# - 50 Hz notch --> ChronoNet (Bhagubai 2025) uses the same.
# - No future samples. Live device cannot see the future. E-Glass uses a zero-phase filter, which is not real-time.
# - Butterworth, order 4: standard IIR filter, flat pass band (does not distort band powers), cheap on a MCU.
# - 4 s window: as e-Glass (SeizeIT2 SVM uses 2 s); 2 s tested, no gain.
# - 1 s hop: one decision per second; 0.5 s compared in E13.
# - 39 features computed; final model uses 6 of them after SHAP analysis
# - 5 bands (delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-40 Hz): standard clinical EEG bands. Gamma stops at 40 because of the band-pass.
# - Tried and dropped: amplitude gate (SeizeIT2 paper: drop windows with RMS outside 13-150 uV) and per-patient normalization; both made results worse.
import itertools

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from .config import load_config


# 1) Filter (clean up)

def design_sos(fs, band=None, order=None, notch=None, notch_q=30):
    # Design the filter: Butterworth band-pass (default 0.5-40 Hz, order 4) + optional notch.
    # Returns 'second-order sections'  one row of 6 coefficients per small 2nd-order filter. The signal
    # passes through the rows one after another because numerically safer than one big formula. 5 rows with the notch.
    # notch_q: notch quality factor, width ~ notch / q (50 / 30 ~ 1.7 Hz). Defaults come from default.yaml.
    # Applied by StreamingFilter.
    
    cfg = load_config().signal
    band = cfg.band if band is None else band
    order = cfg.filter_order if order is None else order
    sos = signal.butter(order, band, btype="bandpass", fs=fs, output="sos")
    if notch:
        sos = np.vstack([sos, signal.tf2sos(*signal.iirnotch(notch, notch_q, fs=fs))])
    return sos


class StreamingFilter:
    # Filter that remembers its initial state (zi) between chunks.

    def __init__(self, sos, n_channels):
        self.sos = np.asarray(sos, np.float64)
        self.n_channels = n_channels
        self.reset()

    def reset(self):
        self.zi = np.zeros((len(self.sos), self.n_channels, 2))

    def process(self, chunk):
        y, self.zi = signal.sosfilt(self.sos, np.asarray(chunk, np.float64), axis=-1, zi=self.zi)
        return y.astype(np.float32)


def filter_offline(x, sos):
    # Filter a whole signal at once (same result as feeding it in chunks).
    return StreamingFilter(sos, x.shape[0]).process(x)


# 2) Windows

def _window_samples(fs, length_s, hop_s):
    # Window length and hop in samples.
    cfg = load_config().window
    length_s = cfg.length_s if length_s is None else length_s
    hop_s = cfg.hop_s if hop_s is None else hop_s
    return int(round(length_s * fs)), int(round(hop_s * fs))


def sliding_windows(x, fs, length_s=None, hop_s=None):
    # Whole signal (C, n) -> start times (N,) and windows (N, C, W).
    W, H = _window_samples(fs, length_s, hop_s)
    if x.shape[1] < W:
        return np.zeros(0), np.zeros((0, x.shape[0], W), x.dtype)
    windows = sliding_window_view(x, W, axis=1)[:, ::H].swapaxes(0, 1)
    return np.arange(len(windows)) * H / fs, windows


class StreamingWindower:
    # Cuts windows out of a signal that arrives in chunks of any size.
    # Buf holds the samples not yet fully used. Buf_start is the index of buf[0];
    # next_start is the index where the next window starts.

    def __init__(self, fs, length_s=None, hop_s=None, n_channels=2):
        self.fs = fs
        self.W, self.H = _window_samples(fs, length_s, hop_s)
        self.buf = np.zeros((n_channels, 0), np.float32)
        self.buf_start = 0
        self.next_start = 0

    def push(self, chunk):
        # Add a chunk; return (start times, windows) of every window that is now complete
        self.buf = np.concatenate([self.buf, np.asarray(chunk)], axis=1)
        starts, windows = [], []
        while self.next_start - self.buf_start + self.W <= self.buf.shape[1]:
            i = self.next_start - self.buf_start
            windows.append(self.buf[:, i:i + self.W])
            starts.append(self.next_start / self.fs)
            self.next_start += self.H
        drop = min(self.next_start - self.buf_start, self.buf.shape[1])   # samples no future window needs
        out = (np.array(starts, np.float64),
               np.stack(windows) if windows else np.zeros((0, self.buf.shape[0], self.W), self.buf.dtype))
        self.buf, self.buf_start = self.buf[:, drop:], self.buf_start + drop
        return out


# 3) Features

TIME_FEATURES = ["line_length", "log_var", "rms", "zcr", "mobility", "complexity", "skew", "kurt"] # some features from papers
_EPS = 1e-12                                    # log(0) error fix
_CHUNK = 1024                                   # windows processed per batch (limits memory)
_F32_MAX = float(np.finfo(np.float32).max)      # fix of infinite 


def feature_names(n_channels=2, bands=None):
    bands = bands or load_config().features.bands
    per_channel = TIME_FEATURES + [f"logpow_{b}" for b in bands] + [f"rel_{b}" for b in bands] + ["sef"]
    names = [f"ch{c}_{n}" for c in range(n_channels) for n in per_channel]
    pairs = itertools.combinations(range(n_channels), 2)
    return names + ["xcorr" if n_channels == 2 else f"xcorr_{i}_{j}" for i, j in pairs]


FEATURE_NAMES = feature_names(2)


def _safe_div(a, b):
    # a / b, and 0 where b is (almost) 0
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b > _EPS)


def _features_batch(x, fs, band_masks, sef_mask, freqs, sef):
    # x: (n windows, C channels, W samples) -> (n, C * 19 + pairs)
    n, C, W = x.shape
    x = x - x.mean(-1, keepdims=True)                       # remove offset

    # time domain
    dx = np.diff(x, axis=-1)                                # 1st difference (slope)
    ddx = np.diff(dx, axis=-1)                              # 2nd difference (curvature)
    var, var_dx, var_ddx = (x * x).mean(-1), (dx * dx).mean(-1), (ddx * ddx).mean(-1)
    std = np.sqrt(var)
    mobility = np.sqrt(_safe_div(var_dx, var))              # Hjorth mobility mean frequency
    complexity = _safe_div(np.sqrt(_safe_div(var_ddx, var_dx)), mobility)
    z = _safe_div(x, std[..., None])
    line_length = np.abs(dx).mean(-1)
    zero_crossing_rate = (x[..., :-1] * x[..., 1:] < 0).mean(-1)
    skew = (z ** 3).mean(-1)
    kurt = (z ** 4).mean(-1) - 3 * (std > 0)                # excess kurtosis (0 for a flat window)

    # frequency domain
    taper = np.hanning(W)
    power = np.abs(np.fft.rfft(x * taper, axis=-1)) ** 2 / (fs * (taper ** 2).sum())
    band_power = power @ band_masks * (freqs[1] - freqs[0])  # (n, C, 5): power in each band
    rel_power = _safe_div(band_power, band_power.sum(-1, keepdims=True))
    cum = np.cumsum(power * sef_mask, axis=-1)               # spectral edge: frequency below which `sef` of power lies
    sef_hz = freqs[np.argmax(cum >= sef * cum[..., -1:], axis=-1)] * (cum[..., -1] > _EPS)

    per_channel = [line_length, np.log(var + _EPS), std, zero_crossing_rate, mobility, complexity, skew, kurt]
    per_channel += list(np.moveaxis(np.log(band_power + _EPS), -1, 0))
    per_channel += list(np.moveaxis(rel_power, -1, 0))
    per_channel.append(sef_hz)
    per_channel = np.stack(per_channel, axis=-1).reshape(n, -1)     # channel 0's 19, then channel 1's 19

    xcorr = [_safe_div((x[:, i] * x[:, j]).mean(-1), std[:, i] * std[:, j])[:, None]
             for i, j in itertools.combinations(range(C), 2)]
    return np.concatenate([per_channel] + xcorr, axis=1)


def features(windows, fs, bands=None, sef=None):
    # windows (N, C, W) -> features (N, 39) float32. NaN/inf inputs give finite outputs.
    cfg = load_config().features
    bands = bands or cfg.bands
    sef = cfg.sef if sef is None else sef
    N, C, W = windows.shape
    freqs = np.fft.rfftfreq(W, 1 / fs)
    band_masks = np.stack([(freqs >= lo) & (freqs < hi) for lo, hi in bands.values()], 1).astype(np.float64)
    lo, hi = min(b[0] for b in bands.values()), max(b[1] for b in bands.values())
    sef_mask = ((freqs >= lo) & (freqs < hi)).astype(np.float64)

    out = np.zeros((N, len(feature_names(C, bands))), np.float32)
    for s in range(0, N, _CHUNK):
        x = np.nan_to_num(np.asarray(windows[s:s + _CHUNK], np.float64), nan=0.0, posinf=_F32_MAX, neginf=-_F32_MAX)
        with np.errstate(all="ignore"):
            f = _features_batch(x, fs, band_masks, sef_mask, freqs, sef)
        out[s:s + _CHUNK] = np.clip(np.nan_to_num(f, nan=0.0, posinf=_F32_MAX, neginf=-_F32_MAX), -_F32_MAX, _F32_MAX)
    return out
