import numpy as np

from seizure_iot.seizeit2 import Event
from seizure_iot.eval.metrics import (aggregate, any_overlap, breakdown, per_subject, seizure_records,
                                      sens_fa_curve, szcore, window_metrics)
from seizure_iot.eval.postprocess import alarms, binarize, decide, events_from_decisions, k_of_n

REF = [[100.0, 200.0]]
D = 3600.0


def ev(a):
    return [[a, a + 1]]


def test_k_of_n_and_causality():
    b = np.array([1, 1, 0, 1, 1, 1, 0, 0, 0, 0])
    out = k_of_n(b, 3, 4)
    assert out.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]
    b2 = b.copy()
    b2[7:] = 1
    assert (k_of_n(b2, 3, 4)[:7] == out[:7]).all()
    assert k_of_n(np.ones(10), 8, 10).tolist() == [False] * 7 + [True] * 3
    assert binarize([0.2, 0.5, 0.9], 0.5).tolist() == [False, True, True]


def test_gate():
    assert not decide(np.ones(5), 0.5, (1, 1), gate=np.ones(5, bool)).any()


def test_alarms_refractory():
    t = np.arange(300.0)
    d = np.zeros(300, bool)
    d[[10, 11, 40, 100, 200]] = True
    assert alarms(d, t, 60).tolist() == [10, 100, 200]
    assert alarms(d, t, 0).tolist() == [10, 40, 100, 200]


def test_events_from_decisions():
    t = np.arange(10.0) + 4
    d = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1], bool)
    assert events_from_decisions(d, t, 1).tolist() == [[4, 6], [8, 9], [12, 13]]
    assert events_from_decisions(np.zeros(5, bool), t[:5]).shape == (0, 2)


def test_szcore_pre_post():
    assert szcore(REF, ev(80), D)["tp"] == 1
    assert szcore(REF, ev(60), D)["tp"] == 0
    assert szcore(REF, ev(250), D)["tp"] == 1
    assert szcore(REF, ev(270), D)["tp"] == 0
    r = szcore(REF, ev(80), D)
    assert r["fp"] == 0 and r["latency"][0] == -20


def test_szcore_merge_and_split():
    r = szcore(REF, [[120, 121], [181, 182]], D)
    assert r["tp"] == 1 and r["n_pred"] == 1
    assert szcore([], [[1000, 1001], [1060, 1061]], D)["fp"] == 1
    assert szcore([], [[1000, 1001], [1200, 1201]], D)["fp"] == 2
    r = szcore([], [[1000, 1720]], D)
    assert r["n_pred"] == 3 and r["fp"] == 3
    r = szcore([[1100, 1110]], [[1000, 1720]], D)
    assert r["tp"] == 1 and r["fp"] == 2


def test_szcore_rates_and_empty():
    r = szcore(REF, [[1000, 1001], [2000, 2001]], 7200)
    assert r["fp"] == 2 and r["fa_per_h"] == 1 and r["fa_per_24h"] == 24 and r["sens"] == 0
    e = szcore([], [], D)
    assert e["fp"] == 0 and np.isnan(e["sens"])


def test_any_overlap():
    assert any_overlap(REF, ev(80), D)["tp"] == 0
    assert any_overlap(REF, ev(150), D)["tp"] == 1
    assert any_overlap(REF, [[190, 250]], D)["tp"] == 1
    r = any_overlap(REF, [[10, 11], [20, 21], [150, 151]], D)
    assert r["tp"] == 1 and r["fp"] == 2
    ref = [[100, 110], [500, 530]]
    r = any_overlap(ref, ref, D)
    assert (r["tp"], r["fn"], r["fp"], r["sens"], r["prec"]) == (2, 0, 0, 1, 1)


def test_aggregate_and_breakdown():
    a = szcore(REF, ev(150), 3600)
    b = szcore([[10, 20], [300, 310]], [[10, 12], [900, 901]], 7200)
    g = aggregate([a, b])
    assert (g["tp"], g["fn"], g["fp"], g["duration_s"]) == (2, 1, 1, 10800)
    assert np.isclose(g["fa_per_h"], 1 / 3)
    ps = per_subject([a, b], ["s1", "s2"])
    assert ps["s1"]["tp"] == 1 and ps["s2"]["fn"] == 1
    sz = [Event(10, 20, "seizure", "sz_foc_ia", "awake"), Event(300, 310, "seizure", "sz_gen_tc", "asleep")]
    bd = breakdown(seizure_records(sz, b, "s2"))
    assert bd["vigilance"]["awake"] == dict(n=1, detected=1, rate=1.0)
    assert bd["sz_group"]["OTHER"]["detected"] == 0


def test_window_metrics():
    y = np.array([0, 0, 1, 1] * 10)
    m = window_metrics(y, y.astype(float))
    assert m["auroc"] == 1 and m["aupr"] == 1 and m["sens"] == 1 and m["spec"] == 1
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    assert abs(window_metrics(y, rng.random(5000))["auroc"] - 0.5) < 0.05
    assert window_metrics(y, y.astype(float), mask=np.arange(5000) < 100)["auroc"] == 1


def test_curve():
    rng = np.random.default_rng(1)
    n = 3600
    p = rng.random(n) * 0.5
    for on in (500, 1500, 2500):
        p[on:on + 60] = 0.6 + 0.4 * rng.random(60)
    data = {"a": dict(prob=p, times=np.arange(n) + 4.0, duration_s=float(n),
                      ref=[[o + 2, o + 60] for o in (500, 1500, 2500)])}
    thr = np.linspace(0.0, 0.95, 20)
    for sc in ("szcore", "any_overlap"):
        c = sens_fa_curve(data, thr, (3, 4), sc)
        assert len(c["thr"]) and c["thr"][0] > 0
        assert (np.diff(c["sens"]) <= 1e-9).all()
        assert c["fa_per_h"][-1] <= c["fa_per_h"].max() and c["fa_per_h"][-1] == 0
        assert c["sens"][np.searchsorted(c["thr"], 0.7)] == 1
