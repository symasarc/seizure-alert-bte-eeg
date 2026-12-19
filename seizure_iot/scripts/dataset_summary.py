import argparse
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from seizure_iot import config, seizeit2
from seizure_iot.seizeit2 import seizure_group

GROUPS = ["FIA", "FA", "FBTC", "OTHER"]
VIGS = ["awake", "asleep", "un"]
NUM = ["runs", "hours", "seizures", *GROUPS, *VIGS, "artifact_h"]


def summarize(recs):
    rows = []
    for sub in sorted({r.subject for r in recs}):
        rs = [r for r in recs if r.subject == sub]
        sz = [e for r in rs for e in r.seizures]
        g = Counter(seizure_group(e.label) for e in sz)
        v = Counter(e.vigilance if e.vigilance in VIGS else "un" for e in sz)
        rows.append(dict(
            subject=sub, split=rs[0].split, runs=len(rs), hours=sum(r.hours for r in rs),
            seizures=len(sz), **{k: g[k] for k in GROUPS}, **{k: v[k] for k in VIGS},
            montage="/".join(sorted({r.montage for r in rs})),
            channels="|".join(sorted({",".join(r.channels) for r in rs})),
            artifact_h=sum(e.duration for r in rs for e in r.artifacts) / 3600))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["seizeit2"])
    ap.add_argument("--out")
    a = ap.parse_args()
    t = time.time()
    recs = seizeit2.list_recordings()
    print(f"listing: {time.time() - t:.1f}s")
    df = summarize(recs)
    tot = df[NUM].sum()
    print(f"subjects={len(df)} runs={int(tot.runs)} hours={tot.hours:.1f} "
          f"seizures={int(tot.seizures)} artifact_h={tot.artifact_h:.2f}")
    if df.split.notna().any():
        g = df.groupby("split")
        sp = g[NUM].sum()
        sp.insert(0, "subjects", g.size())
        print(sp.round(1).to_string())
    print(tot[GROUPS + VIGS].astype(int).to_string())
    print("montage:", dict(Counter(r.montage for r in recs)))
    print(f"skipped={len(seizeit2.skipped)}")
    for s in seizeit2.skipped:
        print("  skip", *s)
    out = Path(a.out) if a.out else config.RESULTS / f"summary_{a.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
