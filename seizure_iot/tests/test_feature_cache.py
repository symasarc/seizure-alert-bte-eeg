import numpy as np
import pyedflib
import pytest

from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot.seizeit2 import Event, Recording
from seizure_iot import feature_cache as cache
from seizure_iot.feature_cache import extract_recording, fingerprint, SZ_GROUP, VIGILANCE, window_labels

needs_sz = pytest.mark.skipif(not (config.SEIZEIT2 / "participants.tsv").exists(), reason="no seizeit2")
L = 4.0


def sz(a, b, label="sz_foc_ia_ia", vig="awake"):
    return Event(a, b, "seizure", label, vig)


def test_label_boundaries():
    r = window_labels([0, 7.9, 8, 6, 9, 18, 10, 30], L, [sz(10, 20)])
    assert r["y"].tolist() == [0, 0, 1, 0, 1, 1, 1, 0]
    assert r["sz_overlap"][2] == pytest.approx(0.5)
    assert r["sz_overlap"][1] == pytest.approx(0.475)
    assert r["sz_id"].tolist() == [-1, 0, 0, -1, 0, 0, 0, -1]
    assert r["vigilance"][0] == -1 and r["vigilance"][6] == VIGILANCE["awake"]


def test_short_seizure_inside():
    r = window_labels([0, 1, 3, 4], L, [sz(2, 3.5)])
    assert r["y"].tolist() == [1, 1, 0, 0]
    assert r["sz_overlap"][2] == pytest.approx(0.125)


def test_two_seizures_largest_wins():
    ev = [sz(0, 5, "sz_foc_a_a"), sz(6, 14, "sz_foc_f2b_f2b", "asleep")]
    r = window_labels([4], L, ev)
    assert r["sz_id"][0] == 1 and r["y"][0] == 1
    assert r["sz_overlap"][0] == pytest.approx(0.5)
    assert r["sz_group"][0] == SZ_GROUP["FBTC"] and r["vigilance"][0] == VIGILANCE["asleep"]


def test_artifact_flag():
    ev = [Event(10, 12, "artifact", "impd"), Event(11, 13, "artifact", "impd")]
    r = window_labels([0, 6, 6.5, 9, 12.9, 13, 20], L, ev)
    assert r["artifact"].tolist() == [False, False, True, True, True, False, False]


def make_rec(tmp_path, minutes=70, fs=256, events=()):
    n = minutes * 60 * fs
    rng = np.random.default_rng(1)
    t = np.arange(n) / fs
    sig = [30 * np.sin(2 * np.pi * 10 * t) + rng.normal(0, 10, n),
           20 * np.sin(2 * np.pi * 3 * t) + rng.normal(0, 10, n)]
    p = tmp_path / "x.edf"
    with pyedflib.EdfWriter(str(p), 2) as w:
        w.setSignalHeaders([dict(label=f"c{i}", dimension="uV", sample_frequency=fs, physical_min=-1000,
                                 physical_max=1000, digital_min=-32768, digital_max=32767,
                                 transducer="", prefilter="") for i in range(2)])
        w.writeSamples(sig)
    return Recording("seizeit2", "sub-001", "01", p, fs, float(minutes * 60), ["c0", "c1"], "m",
                     list(events), "train")


def test_blocked_equals_oneshot(tmp_path):
    ev = [sz(1000, 1100), sz(2500, 2501), Event(3000, 3010, "artifact", "impd")]
    rec = make_rec(tmp_path, events=ev)
    cfg = load_config()
    a = extract_recording(rec, cfg, block_s=600)
    b = extract_recording(rec, cfg, block_s=1e9)
    assert a["meta"]["n_windows"] == b["meta"]["n_windows"] == 4200 - 4 + 1
    for k in a:
        if k != "meta":
            np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-6, err_msg=k)
    assert a["y"].sum() > 100 and a["artifact"].any()
    assert a["raw_rms"].shape == (len(a["t0"]), 2)


def fake_out(n, fp="fp", **kw):
    rng = np.random.default_rng(0)
    y = np.zeros(n, np.int8)
    y[10:15] = 1
    out = dict(t0=np.arange(n, dtype=np.float32), features=rng.normal(size=(n, 3)).astype(np.float32),
               raw_rms=np.ones((n, 2), np.float32), y=y, sz_overlap=y.astype(np.float32),
               sz_id=np.where(y == 1, 0, -1).astype(np.int16), artifact=np.zeros(n, bool),
               vigilance=np.where(y == 1, 0, -1).astype(np.int8), sz_group=np.where(y == 1, 0, -1).astype(np.int8))
    out.update(kw)
    out["meta"] = dict(dataset="seizeit2", subject="sub-001", run="01", split="train", montage="m",
                       channels=["a", "b"], fs=256.0, duration_s=float(n), n_windows=n, fingerprint=fp)
    return out


@pytest.fixture
def feat_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FEATURES", tmp_path / "feat")
    return tmp_path


def test_cache_roundtrip_and_fingerprint(feat_dir):
    out = fake_out(50)
    rec = Recording("seizeit2", "sub-001", "01", feat_dir, 256.0, 50.0, ["a", "b"])
    p = cache.save(rec, out)
    assert p == config.FEATURES / "seizeit2" / "sub-001" / "01.npz"
    got = cache.load(rec)
    np.testing.assert_array_equal(got["features"], out["features"])
    assert set(cache.load(p, ["y", "t0"])) == {"y", "t0"}
    assert cache.load(p, ["meta"])["meta"]["subject"] == "sub-001"
    assert cache.is_valid(p, "fp") and not cache.is_valid(p, "other")
    assert not cache.is_valid(feat_dir / "missing.npz", "fp")
    cfg = load_config()
    f1 = fingerprint(cfg, "seizeit2", 256)
    assert f1 != fingerprint(load_config(**{"window.hop_s": 2}), "seizeit2", 256)
    assert f1 != fingerprint(load_config(**{"features.sef": 0.95}), "seizeit2", 256)
    assert f1 != fingerprint(load_config(**{"signal.notch_seizeit2": 60}), "seizeit2", 256) and f1 != fingerprint(cfg, "seizeit2", 128)
    assert [r.run for r, _ in cache.iter_recordings("seizeit2", ["sub-001"], "train")] == ["01"]
    assert list(cache.iter_recordings("seizeit2", split="val")) == []


def test_sample_training_set(feat_dir):
    n = 200
    art = np.zeros(n, bool)
    art[[12, 50, 51]] = True
    amb = fake_out(n)["sz_overlap"].copy()
    amb[[8, 9, 60]] = 0.25
    r = lambda s: Recording("seizeit2", s, "01", feat_dir, 256.0, n, [], "")
    cache.save(r("sub-001"), fake_out(n, artifact=art, sz_overlap=amb))
    for sub in ("sub-002", "sub-003"):
        o = fake_out(n, y=np.zeros(n, np.int8), sz_overlap=np.zeros(n, np.float32))
        o["meta"]["subject"] = sub
        cache.save(r(sub), o)

    s = cache.sample_training_set("seizeit2", None, 30, seed=1)
    assert s["y"].sum() == 4 and abs((s["y"] == 0).sum() - 120) <= 1
    assert {"sub-002", "sub-003"} <= set(s["subject"][s["y"] == 0])
    bad = (s["subject"] == "sub-001") & np.isin(s["t0"], [12, 50, 51, 8, 9, 60])
    assert not bad.any()
    s2 = cache.sample_training_set("seizeit2", None, 30, seed=1)
    s3 = cache.sample_training_set("seizeit2", None, 30, seed=2)
    np.testing.assert_array_equal(s["X"], s2["X"])
    assert not np.array_equal(s["X"], s3["X"])
    s4 = cache.sample_training_set("seizeit2", ["sub-001"], 3, seed=0, drop_artifact=False, drop_ambiguous=False)
    assert s4["y"].sum() == 5 and (s4["y"] == 0).sum() == 15
    s5 = cache.sample_training_set("seizeit2", None, 1e6, seed=0)
    assert s5["y"].sum() == 4 and (s5["y"] == 0).sum() == 590


@needs_sz
@pytest.mark.slow
def test_real_smoke():
    from seizure_iot import seizeit2

    cands = []
    for sub in seizeit2.list_subjects()[:10]:
        cands += [r for r in seizeit2.list_recordings([sub]) if r.n_seizures]
    rec = min(cands, key=lambda r: r.duration_s)
    out = extract_recording(rec, load_config())
    assert abs(out["meta"]["n_windows"] - (rec.duration_s - 4)) <= 2
    assert np.isfinite(out["features"]).all()
    pos = int(out["y"].sum())
    D = [e.duration for e in rec.seizures]
    assert pos > 0
    assert sum(max(d - 1, 0) for d in D) - 2 <= pos <= sum(d + 4 for d in D)
