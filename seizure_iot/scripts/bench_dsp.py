import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"

import time
import tracemalloc

from seizure_iot import seizeit2
from seizure_iot.signal_processing import design_sos, features, filter_offline, sliding_windows

SECS = 3600


def timed(fn):
    tracemalloc.start()
    t = time.perf_counter()
    r = fn()
    dt = time.perf_counter() - t
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    return r, dt, peak


rec = seizeit2.list_recordings()[0]
x, fs = seizeit2.load_eeg(rec, 0, SECS)
hours = x.shape[1] / fs / 3600
sos = design_sos(fs, notch=50)
y, t_f, m_f = timed(lambda: filter_offline(x, sos))
(starts, w), t_w, m_w = timed(lambda: sliding_windows(y, fs, 4, 1))
F, t_x, m_x = timed(lambda: features(w, fs))
sel = w[:1000]
t = time.perf_counter()
for i in range(len(sel)):
    features(sel[i : i + 1], fs)
t_one = (time.perf_counter() - t) / len(sel) * 1000

print(f"{rec.subject} {rec.run}  {hours:.2f} h  fs={fs:g}  windows={len(w)}  features={F.shape[1]}")
print(f"{'stage':<10}{'s/EEG-hour':>12}{'peak MB':>10}")
for n, a, b in (("filter", t_f, m_f), ("windows", t_w, m_w), ("features", t_x, m_x)):
    print(f"{n:<10}{a / hours:>12.3f}{b:>10.1f}")
print(f"single-window features: {t_one:.3f} ms (mean of {len(sel)})")
