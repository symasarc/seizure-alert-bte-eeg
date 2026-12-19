import numpy as np
import pytest

from seizure_iot import config
from seizure_iot.eval.postprocess import k_of_n
from seizure_iot.models.context import StreamingContext, context

MODEL = config.ARTIFACTS / "patch_final.joblib"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="artifacts/patch_final.joblib missing")


def test_streaming_context_matches_offline():
    F = np.random.default_rng(0).normal(size=(1000, 39)).astype(np.float32)
    sc = StreamingContext()
    parts = [sc.update(F[a:b]) for a, b in [(0, 1), (1, 7), (7, 400), (400, 401), (401, 1000)]]
    np.testing.assert_allclose(np.vstack(parts), context(F), rtol=1e-5, atol=1e-5)


@needs_model
def test_patch_engine_chunking_invariant():
    from seizure_iot.system.patch import PatchEngine
    x = np.random.default_rng(1).normal(scale=30, size=(2, 256 * 600))
    a = PatchEngine(256)
    one = a.push(x)
    b = PatchEngine(256)
    many = [s for i in range(0, x.shape[1], 256) for s in b.push(x[:, i:i + 256])]
    assert len(one) == len(many) == 597
    np.testing.assert_allclose([s.prob for s in one], [s.prob for s in many], rtol=1e-5, atol=1e-6)
    assert [s.decision for s in one] == [s.decision for s in many]


@pytest.mark.slow
@needs_model
def test_patch_engine_matches_offline_cache():
    """Real val recording with a seizure: streamed 1 s at a time == cached features + context + model + k-of-n."""
    from seizure_iot import seizeit2
    from seizure_iot import feature_cache as cache
    from seizure_iot.models.context import with_context
    from seizure_iot.system.patch import PatchEngine
    import joblib
    recs = [r for r in seizeit2.list_recordings(split="val") if r.n_seizures and r.duration_s < 2 * 3600]
    rec = min(recs, key=lambda r: r.duration_s)
    eng = PatchEngine(rec.fs)
    steps = []
    for s in np.arange(0, rec.duration_s, 60.0):
        x, _ = seizeit2.load_eeg(rec, s, s + 60)
        for i in range(0, x.shape[1], int(rec.fs)):
            steps += eng.push(x[:, i:i + int(rec.fs)])
    p = next((config.FEATURES / "seizeit2" / rec.subject).glob(f"*{rec.run}*.npz"))
    z = cache.load(p, ["features", "t0"])
    art = joblib.load(MODEL)
    cols = art.get("columns", np.arange(195))
    probs = art["model"].predict_proba(with_context(z["features"])[:, cols])[:, 1]
    assert len(steps) == len(probs)
    np.testing.assert_allclose([s.t for s in steps], z["t0"] + 4, atol=1e-6)
    np.testing.assert_allclose([s.prob for s in steps], probs, atol=1e-4)
    dec = k_of_n(probs >= art["threshold"], *art["k_of_n"])
    assert np.mean(np.array([s.decision for s in steps]) == dec) > 0.999


def test_shadow_rule_matches_offline_k_of_n():
    from seizure_iot.system.patch import SHADOW_THRESHOLDS, ShadowRule
    p = np.random.default_rng(3).random(2000) ** 3
    sr = ShadowRule(6, 10)
    edges = [[] for _ in SHADOW_THRESHOLDS]
    for i, x in enumerate(p):
        for j in sr.update(x):
            edges[j].append(i)
    for j, th in enumerate(SHADOW_THRESHOLDS):
        d = k_of_n(p >= th, 6, 10)
        expect = np.flatnonzero(d & ~np.concatenate([[False], d[:-1]]))
        assert edges[j] == list(expect)
