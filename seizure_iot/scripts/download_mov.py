"""Downloads SeizeIT2 movement data (sub-*/ses-01/mov) from OpenNeuro into config.SEIZEIT2.
Run: python scripts/download_mov.py [val|train|all]   (val first: sub-097..125)"""
import sys
import time

import openneuro

from seizure_iot import config

DATASET, TAG = "ds005873", "1.1.0"


def subjects(which):
    val = range(97, 126)
    train = range(1, 97)
    return {"val": val, "train": train, "all": list(val) + list(train)}[which]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "val"
    for n in subjects(which):
        sub = f"sub-{n:03d}"
        ses = config.SEIZEIT2 / sub / "ses-01"
        if not ses.exists():
            continue
        if len(list((ses / "mov").glob("*_mov.edf"))) >= len(list((ses / "eeg").glob("*_eeg.edf"))):
            continue
        for attempt in range(20):
            print(sub, "attempt", attempt, flush=True)
            try:
                openneuro.download(dataset=DATASET, tag=TAG, target_dir=config.SEIZEIT2,
                                   include=[f"{sub}/ses-01/mov/*"], max_retries=10, verify_hash=False,
                                   max_concurrent_downloads=16)
                break
            except KeyboardInterrupt:
                raise
            except BaseException as e:      # openneuro may sys.exit() on network errors
                print(sub, "failed:", type(e).__name__, str(e)[:200], flush=True)
                if "Could not find path" in str(e):
                    break
                time.sleep(min(60, 5 * (attempt + 1)))


if __name__ == "__main__":
    main()
