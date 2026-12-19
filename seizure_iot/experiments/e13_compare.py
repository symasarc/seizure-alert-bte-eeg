"""E13 (part 2): 5-fold CV over all 125 subjects with the final recipe (6 features + context + LightGBM + 6-of-10 +
caregiver-feedback threshold) on each pre-processing variant from e13_build.py, compared with ours
(0.5-40 Hz, 1 s hop = results/e11_cv_6f_*). No deployment model is saved.
Usage: python experiments/e13_compare.py            (runs the CVs, ~15-30 min each, then prints the table)
       python experiments/e13_compare.py --table    (only the table from existing results)"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from seizure_iot import config

BASES = "ch1_logpow_theta,ch1_rel_theta,ch0_logpow_theta,ch0_logpow_alpha,ch1_logpow_gamma,ch1_rms"
RUNS = [  # name, label, features root (under data/), hop
    ("b1_25", "1-25 Hz (SeizeIT2 paper)", "features_e13/b1_25", 1.0),
    ("b1_20", "1-20 Hz (e-Glass)", "features_e13/b1_20", 1.0),
    ("b05_60", "0.5-60 Hz (ChronoNet)", "features_e13/b05_60", 1.0),
    ("h05", "0.5-40 Hz, hop 0.5 s", "features_e13/h05", 0.5),
]
HERE = Path(__file__).parent


def latest(pattern):
    found = sorted(p for p in config.RESULTS.glob(pattern) if (p / "summary.json").exists())
    return json.load(open(found[-1] / "summary.json")) if found else None


def row(label, s):
    if s is None:
        return f"| {label} | — | — | — | — | — |"
    g, f = s["generic"], s["feedback"]
    return (f"| {label} | {g['sens']:.1%} @ {g['fa_per_h']:.1f} | **{f['sens']:.1%} (±{f['sens_fold_std']:.1%}) @ "
            f"{f['fa_per_h']:.1f}** | {f['incidents_per_h']:.1f} | {f['true_est']:.0%} | "
            f"{f['by_type']['FBTC']['mean']:.0%} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if not a.table:
        for name, _, root, hop in RUNS:
            print(f"=== {name}", flush=True)
            subprocess.run([sys.executable, str(HERE / "e11_cv.py"), "--bases", BASES, "--features-root", root,
                            "--hop", str(hop), "--name", f"e13_{name}", "--no-artifact"], cwd=HERE, check=True)
    lines = ["| Pre-processing | Generic threshold (sens @ FA/h) | + caregiver feedback | Incidents/h | Chance-corrected | Tonic-clonic |",
             "|---|---|---|---|---|---|",
             row("**0.5-40 Hz, hop 1 s (ours)**", latest("e11_cv_6f_2*"))]
    lines += [row(label, latest(f"e11_cv_6f_e13_{name}_*")) for name, label, _, _ in RUNS]
    table = "\n".join(lines)
    print(table)
    (config.RESULTS / "e13_table.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
