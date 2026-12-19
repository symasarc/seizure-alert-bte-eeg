import numpy as np

from seizure_iot.models.patch import PatchModel
from seizure_iot.models.preprocess import MONTAGES, Preprocessor, amplitude_gate, calibration_stats


def _data(n=600, d=5, seed=0):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.2).astype(int)
    X = r.normal(size=(n, d)) + y[:, None] * 2
    return X.astype(np.float32), y


def test_patch_roundtrip(tmp_path):
    X, y = _data()
    m = PatchModel(feature_names=list("abcde"), n_estimators=10, n_jobs=2).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all() and p[y == 1].mean() > p[y == 0].mean()
    m.save(tmp_path / "m.joblib")
    m2 = PatchModel.load(tmp_path / "m.joblib")
    assert np.allclose(m2.predict_proba(X), p) and m2.feature_names == list("abcde")
    assert np.allclose(PatchModel(n_estimators=10, n_jobs=2).fit(X, y).predict_proba(X), p)
    r = m.size_report()
    assert r["n_trees"] == 10 and r["n_nodes"] > 10 and r["mcu_bytes_est"] > 0 and r["joblib_bytes"] > 0


def test_subject_norm_uses_calibration_only():
    r = np.random.default_rng(1)
    X = r.normal(5, 2, size=(2000, 3)).astype(np.float32)
    t0 = np.arange(2000, dtype=np.float32)
    X2 = X.copy()
    X2[3600:] += 1000
    a, b = calibration_stats(X, t0), calibration_stats(X2, t0)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
    X3 = X.copy()
    X3[1000:] += 1000
    assert not np.allclose(calibration_stats(X3, t0, minutes=10)[0], a[0])
    p = Preprocessor(subject_norm=True)
    p.calibrate("s", X, t0)
    mixed = p.transform(np.vstack([X[:5], X[:5]]), np.array(["s"] * 10), np.array(["left"] * 10))
    assert np.allclose(mixed[:5], mixed[5:])
    assert np.allclose(mixed[:5], p.transform(X[:5], "s", "left"))


def test_calibration_window_limit():
    t0 = np.arange(5000, dtype=np.float32)
    X = np.where(t0 < 3596, 1.0, 100.0)[:, None].astype(np.float32)
    med, _ = calibration_stats(X, t0, minutes=60)
    assert med[0] == 1.0


def test_montage_onehot():
    p = Preprocessor(montage=True)
    X = np.zeros((4, 2), np.float32)
    out = p.transform(X, "s", "right")
    assert out.shape == (4, 2 + len(MONTAGES)) and (out[:, 2:] == [0, 1, 0]).all()
    out = p.transform(X, ["s"] * 4, np.array(MONTAGES + ("left",)))
    assert out[:, 2:].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
    assert p.feature_names(["a", "b"])[2:] == ["montage_left", "montage_right", "montage_generalized"]
    assert Preprocessor().transform(X, "s", "left").shape == (4, 2)


def test_amplitude_gate():
    rms = np.array([[20, 30], [10, 30], [20, 200], [13, 150], [100, 100]], np.float32)
    assert amplitude_gate(rms, 13, 150).tolist() == [False, True, True, False, False]
