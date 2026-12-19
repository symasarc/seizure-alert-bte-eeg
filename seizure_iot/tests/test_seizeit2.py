import numpy as np
import pyedflib
import pytest

from seizure_iot import config, seizeit2
from seizure_iot.seizeit2 import seizure_group

needs_sz = pytest.mark.skipif(not (config.SEIZEIT2 / "participants.tsv").exists(), reason="no seizeit2")


def write_edf(path, labels=("A", "B"), fs=64, secs=10):
    w = pyedflib.EdfWriter(str(path), len(labels))
    w.setSignalHeaders([dict(label=l, dimension="uV", sample_frequency=fs, physical_min=-1000,
                             physical_max=1000, digital_min=-32768, digital_max=32767,
                             transducer="", prefilter="") for l in labels])
    w.writeSamples([np.sin(np.arange(fs * secs) / 10.0 + i) * 100 for i in range(len(labels))])
    w.close()


def test_edf_roundtrip(tmp_path):
    p = tmp_path / "t.edf"
    write_edf(p)
    h = seizeit2.read_header(p)
    assert h.labels == ["A", "B"] and h.fs == [64.0, 64.0] and h.duration_s == 10
    assert h.n_samples == [640, 640] and h.dimensions == ["uV", "uV"]
    x, fs = seizeit2.read_signals(p, ["B", 0], 2, 5)
    assert x.shape == (2, 192) and x.dtype == np.float32 and fs == 64


def test_events_tsv(tmp_path):
    p = tmp_path / "e.tsv"
    hdr = "onset\tduration\teventType\tlateralization\tlocalization\tvigilance\tconfidence\tchannels\tdateTime\trecordingDuration\n"
    p.write_text(hdr
                 + "0\t100\tbckg\tn/a\tn/a\tn/a\tn/a\tn/a\tx\t100\n"
                 + "10\t20\tsz_foc_ia_nm\tleft\tn/a\tawake\tn/a\tn/a\tx\t100\n"
                 + "50\t5\timpd\tn/a\tn/a\tn/a\tn/a\tn/a\tx\t100\n")
    ev = seizeit2.parse_events(p)
    assert [(e.kind, e.onset, e.offset) for e in ev] == [("seizure", 10, 30), ("artifact", 50, 55)]
    assert seizure_group("sz_foc_ia_nm") == "FIA" and seizure_group("sz_foc_a_m_x") == "FA"
    assert seizure_group("sz_foc_f2b") == "FBTC" and seizure_group("sz_uo_m") == "OTHER"
    assert seizure_group("sz_foc_ua_nm") == "OTHER"




@needs_sz
@pytest.mark.slow
def test_seizeit2_real():
    recs = seizeit2.list_recordings()
    assert len({r.subject for r in recs}) == 125
    assert len(recs) == 2850
    assert sum(r.n_seizures for r in recs) == 883
    assert abs(sum(r.hours for r in recs) - 11626) < 5
    tr = seizeit2.list_recordings(split="train")
    va = seizeit2.list_recordings(split="val")
    assert sum(r.n_seizures for r in tr) == 702 and sum(r.n_seizures for r in va) == 181
    r97 = [r for r in recs if r.subject == "sub-097"]
    assert sum(r.n_seizures for r in r97) > 0 and sum(len(r.artifacts) for r in r97) > 0
    x, fs = seizeit2.load_eeg(recs[0], 10, 20)
    assert fs == 256 and x.shape == (2, 2560)
