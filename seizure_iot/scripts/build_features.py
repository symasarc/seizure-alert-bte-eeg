import argparse
import time
import traceback

from joblib import Parallel, delayed

from seizure_iot import config
from seizure_iot.config import load_config
from seizure_iot import seizeit2
from seizure_iot import feature_cache as cache
from seizure_iot.feature_cache import extract_recording, fingerprint


def work(rec):
    t = time.time()
    try:
        out = extract_recording(rec, load_config())
        cache.save(rec, out)
        return dict(rec=rec, ok=True, sec=time.time() - t, hours=rec.hours,
                    windows=out["meta"]["n_windows"], pos=int(out["y"].sum()))
    except Exception as e:
        return dict(rec=rec, ok=False, sec=time.time() - t,
                    err=f"{type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-3].strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["seizeit2"])
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--split", choices=["train", "val"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    cfg = load_config()
    recs = seizeit2.list_recordings(a.subjects) if a.subjects else seizeit2.list_recordings()
    if a.split:
        recs = [r for r in recs if r.split == a.split]
    print(f"listed {len(recs)} recordings ({len(seizeit2.skipped)} unreadable at listing)", flush=True)
    todo, cached = [], []
    for r in recs:
        ok = not a.force and cache.is_valid(cache.cache_path(r), fingerprint(cfg, r.dataset, r.fs))
        (cached if ok else todo).append(r)
    print(f"to build {len(todo)}, cached {len(cached)}", flush=True)

    res = Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(work)(r) for r in todo)
    built, failed = [], []
    for i, o in enumerate(res, 1):
        r = o["rec"]
        if o["ok"]:
            built.append(o)
            print(f"[{i}/{len(todo)}] {r.subject}/{r.run} {r.hours:.2f}h {o['sec']:.1f}s "
                  f"win={o['windows']} pos={o['pos']}", flush=True)
        else:
            failed.append(o)
            print(f"[{i}/{len(todo)}] FAIL {r.subject}/{r.run}: {o['err']}", flush=True)

    hours = sum(o["hours"] for o in built)
    cpu = sum(o["sec"] for o in built)
    wall = time.time() - t_all
    size = sum(f.stat().st_size for f in (config.FEATURES / a.dataset).rglob("*.npz")) / 1e9
    print(f"\nbuilt={len(built)} skipped={len(cached)} failed={len(failed)} "
          f"listing_unreadable={len(seizeit2.skipped)}")
    print(f"EEG hours built={hours:.1f} windows={sum(o['windows'] for o in built)} "
          f"positives={sum(o['pos'] for o in built)}")
    if hours:
        print(f"worker s/EEG-hour={cpu / hours:.2f}  wall s/EEG-hour={wall / hours:.2f}")
    print(f"wall={wall:.0f}s cache={size:.2f} GB")
    for o in failed:
        print("  FAIL", o["rec"].subject, o["rec"].run, o["err"])
    for s in seizeit2.skipped:
        print("  unreadable", *s)


if __name__ == "__main__":
    main()
