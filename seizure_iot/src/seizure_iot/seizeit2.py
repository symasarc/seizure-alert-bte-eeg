"""SeizeIT2 dataset
Raw files in project/data/seizeit2/: sub-XXX/ses-01/eeg/*_run-YY_eeg.edf (signal),
*_eeg.json (recording info, e.g. montage), *_events.tsv (seizures and bad-contact intervals, in seconds).
1) EDF reading
2) Recording / Event structures
3) listing recordings, labels and train/val split."""

# labels     = ['BTEright SD', 'CROSStop SD'] --> channel name
# fs         = [256.0, 256.0] --> frequency of sampling
# n_samples  = [19601664, 19601664] --> total sampling of the channel 
# duration_s = 76569.0 --> the duration of the recording
# dimensions = ['uV', 'uV'] --> the channel voltage units

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

from . import config
from .config import load_config


# 1) EDF files

@dataclass
class EdfHeader:
    labels: list        # channel
    fs: list            # samples per second, per channel
    n_samples: list     # samples per channel
    duration_s: float
    dimensions: list    # units


def read_header(path) -> EdfHeader:
    # Read headers
    with pyedflib.EdfReader(str(path)) as r:
        n = r.signals_in_file
        return EdfHeader(labels=[l.strip() for l in r.getSignalLabels()],
                         fs=[float(r.getSampleFrequency(i)) for i in range(n)],
                         n_samples=[int(x) for x in r.getNSamples()],
                         duration_s=float(r.getFileDuration()),
                         dimensions=[r.getPhysicalDimension(i).strip() for i in range(n)])


def read_signals(path, channels, start_s=None, stop_s=None):
    # Read channels (names or indices) between start_s and stop_s -> (array (C, n) float32 in uV, fs).
    with pyedflib.EdfReader(str(path)) as r:
        labels = [l.strip() for l in r.getSignalLabels()]
        idx = [labels.index(c) if isinstance(c, str) else int(c) for c in channels]
        rates = {float(r.getSampleFrequency(i)) for i in idx}
        if len(rates) != 1:
            raise ValueError(f"unequal fs across channels: {rates}")
        fs = rates.pop()
        total = min(int(r.getNSamples()[i]) for i in idx)
        a = 0 if start_s is None else int(round(start_s * fs))                  # seconds -> sample numbers
        b = total if stop_s is None else min(total, int(round(stop_s * fs)))
        if b <= a:
            return np.zeros((len(idx), 0), np.float32), fs
        return np.stack([r.readSignal(i, start=a, n=b - a) for i in idx]).astype(np.float32), fs


# 2) Recording and events

@dataclass
class Event:
    """One row of _events.tsv: a seizure or an artifact (bad contact), in seconds from recording start."""
    onset: float
    offset: float
    kind: str                     # "seizure" or "artifact"
    label: str = ""               # original type, e.g. sz_foc_ia_nm, impd
    vigilance: str = "un"         # awake / asleep / un(known)
    lateralization: str = "n/a"
    localization: str = "n/a"

    @property
    def duration(self):
        return self.offset - self.onset


@dataclass
class Recording:
    # One recording (one run of one subject) and its events
    dataset: str
    subject: str                  # sub-001 ...
    run: str                      # 01, 02 ...
    path: Path                    # the .edf file
    fs: float
    duration_s: float
    channels: list
    montage: str = ""             # left / right / ...
    events: list = field(default_factory=list)
    split: str | None = None      # train / val

    @property
    def seizures(self):
        return [e for e in self.events if e.kind == "seizure"]

    @property
    def artifacts(self):
        return [e for e in self.events if e.kind == "artifact"]

    @property
    def n_seizures(self):
        return len(self.seizures)

    @property
    def hours(self):
        return self.duration_s / 3600


def seizure_group(label: str) -> str:
    # Seizure label -> 4 groups: FIA (focal, impaired awareness), FA (focal aware), FBTC (tonic-clonic), OTHER.
    if label.startswith("sz_foc_ia"):
        return "FIA"
    if label.startswith("sz_foc_a"):
        return "FA"
    if label.startswith("sz_foc_f2b"):
        return "FBTC"
    return "OTHER"


# 3) Listing, labels, split

NAME = "seizeit2"
skipped: list = []                # unreadable files found by the last list_recordings() call


def list_subjects():
    return sorted(p.name for p in config.SEIZEIT2.glob("sub-*") if p.is_dir())


def split_of(subject, cfg=None):
    # sub-001..096 -> train, sub-097..125 -> val (ranges in default.yaml).
    n = int(subject.split("-")[1])
    for name, (lo, hi) in (cfg or load_config()).split.seizeit2.items():
        if lo <= n <= hi:
            return name
    return None


def parse_events(tsv):
    # _events.tsv -> Events. Keeps seizures (sz*) and bad contact (impd); skips background (bckg) and empty rows.
    events = []
    for r in pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False).itertuples():
        kind = "seizure" if r.eventType.startswith("sz") else "artifact" if r.eventType == "impd" else None
        if kind is None or float(r.duration) <= 0:
            continue
        on = float(r.onset)
        events.append(Event(on, on + float(r.duration), kind, r.eventType, r.vigilance or "un",
                            r.lateralization, r.localization))
    return events


def list_recordings(subjects=None, split=None):
    # Every recording (header + json + events.tsv).
    skipped.clear()
    cfg = load_config()
    recs = []
    for sub in subjects or list_subjects():
        sp = split_of(sub, cfg)
        if split and sp != split:
            continue
        folder = config.SEIZEIT2 / sub / "ses-01" / "eeg"
        for edf in sorted(folder.glob("*_eeg.edf")):
            stem = edf.name[: -len("_eeg.edf")]
            try:
                if edf.stat().st_size == 0:
                    raise ValueError("empty EDF")
                h = read_header(edf)
                montage = json.loads((folder / f"{stem}_eeg.json").read_text()).get("EEGMontage", "")
                tsv = folder / f"{stem}_events.tsv"
                events = parse_events(tsv) if tsv.exists() else []
            except Exception as e:
                skipped.append((edf.name, f"{type(e).__name__}: {e}"))
                continue
            recs.append(Recording(NAME, sub, stem.split("_run-")[-1], edf, h.fs[0], h.duration_s, h.labels[:2],
                                  montage, events, sp))
    return recs


def load_eeg(rec, start_s=None, stop_s=None):
    # The 2 EEG channels of a recording between start_s and stop_s
    return read_signals(rec.path, [0, 1], start_s, stop_s)
