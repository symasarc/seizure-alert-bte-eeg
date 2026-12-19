import numpy as np
import pytest

from seizure_iot import config
from seizure_iot.signal_processing import design_sos, FEATURE_NAMES, features, filter_offline, sliding_windows, StreamingFilter, StreamingWindower

FS = 256
BANDS = ("delta", "theta", "alpha", "beta", "gamma")
needs_sz = pytest.mark.skipif(not (config.SEIZEIT2 / "participants.tsv").exists(), reason="no seizeit2")


def sine(f, secs=4, amp=50.0, C=2):
    t = np.arange(int(secs * FS)) / FS
    return np.tile(amp * np.sin(2 * np.pi * f * t), (C, 1)).astype(np.float32)


def chunks(x, rng):
    i = 0
    while i < x.shape[1]:
        n = int(rng.integers(1, 700))
        yield x[:, i : i + n]
        i += n


def rel(f):
    return [f[FEATURE_NAMES.index(f"ch0_rel_{b}")] for b in BANDS]


def test_streaming_filter_equals_offline():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 5000)).astype(np.float32) * 30
    sos = design_sos(FS, notch=50)
    f = StreamingFilter(sos, 2)
    y = np.concatenate([f.process(c) for c in chunks(x, rng)], axis=1)
    np.testing.assert_allclose(y, filter_offline(x, sos), rtol=1e-5, atol=1e-5)
    f.reset()
    np.testing.assert_allclose(f.process(x), y, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("f,lo,hi", [(10, 0.9, 1.1), (50, 0, 0.05), (0.1, 0, 0.3), (60, 0, 0.2)])
def test_frequency_response(f, lo, hi):
    y = filter_offline(sine(f, secs=60)[:1], design_sos(FS, notch=50))
    assert lo <= np.abs(y[0, 20 * FS :]).max() / 50 <= hi


def test_windower_equals_sliding():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 3000)).astype(np.float32)
    t0, w0 = sliding_windows(x, FS, 4, 1)
    sw = StreamingWindower(FS, 4, 1, 2)
    out = [sw.push(c) for c in chunks(x, rng)]
    np.testing.assert_allclose(np.concatenate([o[0] for o in out]), t0)
    np.testing.assert_array_equal(np.concatenate([o[1] for o in out]), w0)
    assert w0.shape == (len(t0), 2, 4 * FS)


def test_windower_hop_larger_than_length():
    x = np.random.default_rng(2).standard_normal((1, 2000)).astype(np.float32)
    t0, w0 = sliding_windows(x, FS, 1, 2)
    sw = StreamingWindower(FS, 1, 2, 1)
    out = [sw.push(x[:, i : i + 100]) for i in range(0, 2000, 100)]
    np.testing.assert_allclose(np.concatenate([o[0] for o in out]), t0)
    np.testing.assert_array_equal(np.concatenate([o[1] for o in out]), w0)


def test_batch_equals_single():
    x = np.random.default_rng(3).standard_normal((2, 12 * FS)).astype(np.float32) * 20
    _, w = sliding_windows(x, FS, 4, 1)
    F = features(w, FS)
    assert F.shape == (len(w), 39) and F.dtype == np.float32 and len(FEATURE_NAMES) == 39
    for i in (0, 3, len(w) - 1):
        np.testing.assert_array_equal(F[i], features(w[i : i + 1], FS)[0])


def test_extreme_windows_finite():
    W, rng = 4 * FS, np.random.default_rng(4)
    w = np.stack([np.zeros((2, W)), np.full((2, W), 7.0), rng.standard_normal((2, W)) * 1e18,
                  np.full((2, W), np.nan), np.full((2, W), np.inf),
                  rng.standard_normal((2, W)) * 1e-20]).astype(np.float32)
    F = features(w, FS)
    assert np.isfinite(F).all() and F.dtype == np.float32


def test_alpha_sine():
    f = features(sine(10)[None], FS)[0]
    r = rel(f)
    assert np.argmax(r) == 2 and r[2] > 0.9
    assert 10 <= f[FEATURE_NAMES.index("ch0_sef")] <= 13


def test_delta_sine():
    assert np.argmax(rel(features(sine(2)[None], FS)[0])) == 0


def test_hjorth_mobility_sine():
    f = features(sine(10)[None], FS)[0]
    assert f[FEATURE_NAMES.index("ch0_mobility")] == pytest.approx(2 * np.pi * 10 / FS, rel=0.02)


def test_xcorr():
    a = np.random.default_rng(5).standard_normal((1, 2, 4 * FS)).astype(np.float32)
    i = FEATURE_NAMES.index("xcorr")
    assert features(np.repeat(a[:, :1], 2, 1), FS)[0, i] == pytest.approx(1, abs=1e-5)
    assert abs(features(a, FS)[0, i]) < 0.15


def test_multichannel_count():
    w = np.random.default_rng(6).standard_normal((3, 4, 256)).astype(np.float32)
    assert features(w, FS).shape == (3, 4 * 19 + 6)


@needs_sz
@pytest.mark.slow
def test_real_smoke():
    from seizure_iot import seizeit2

    x, fs = seizeit2.load_eeg(seizeit2.list_recordings()[0], 0, 60)
    _, w = sliding_windows(filter_offline(x, design_sos(fs, notch=50)), fs, 4, 1)
    F = features(w, fs)
    assert F.shape == (57, 39) and np.isfinite(F).all()
