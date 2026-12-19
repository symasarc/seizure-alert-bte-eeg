import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "docs" / "figures" / "slides"
MEAS = ROOT / "results" / "measure"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GRAY, LBLUE = "#2C6AC4", "#1B7683", "#8A97AD", "#A9C4EC"
TXT, TXT2, GRID = "#1D2D50", "#5B6B85", "#D6E4F5"
if os.environ.get("SLIDE_PALETTE") == "green":
    OUT = ROOT.parent / "docs" / "figures" / "slides_green"
    OUT.mkdir(parents=True, exist_ok=True)
    BLUE, ORANGE, GRAY, LBLUE = "#1F5E37", "#3E8E5E", "#9A9A9A", "#A8D5BA"
    TXT, TXT2, GRID = "#2E2E2E", "#555555", "#E3EBE0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": TXT,
    "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.axisbelow": True, "legend.frameon": False,
})
SIZE = (10, 5.6)


BIG_SIZE = (8.18, 4.6)


def finish(fig, name, title, source, big=False):
    fig.suptitle(title, x=0.02, ha="left", fontsize=18 if big else 18, fontweight="bold", color=TXT)
    if big:
        name += "_big"
    else:
        fig.text(0.02, 0.015, source, fontsize=10.5, color=TXT2, ha="left", va="bottom")
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def fig_baseline():
    # Values from the final report (validation and 125-patient cross-validation results).
    labels = ["SeizeIT2 SVM\n(paper)", "Ours\n29 val. patients\n+ feedback", "Ours\n125-patient CV\n+ feedback"]
    sens, fa = [71, 74.0, 82.8], [11, 9.2, 9.6]
    cols = [GRAY, BLUE, LBLUE]
    fig, axs = plt.subplots(1, 2, figsize=SIZE)
    for ax, vals, ttl in ((axs[0], sens, "Sensitivity (%)"),
                          (axs[1], fa, "False alarms / hour (lower is better)")):
        ax.bar(range(3), vals, width=0.6, color=cols, edgecolor=[GRAY, BLUE, BLUE], linewidth=1)
        ax.set_title(ttl, fontsize=14, loc="left", color=TXT)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=10.5, color=TXT)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
        for i, v in enumerate(vals):
            if ax is axs[0] and i == 2:
                ax.errorbar(i, v, yerr=5.4, color=TXT, lw=1, capsize=4)
                ax.text(i, v + 6.2, f"{v:.1f} ± 5.4", ha="center", va="bottom", fontsize=13, fontweight="bold")
            else:
                ax.text(i, v + 0.02 * max(vals), f"{v:g}" if v == int(v) else f"{v:.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold")
    axs[0].set_ylim(0, 100)
    axs[1].set_ylim(0, 13)
    fig.subplots_adjust(top=0.84, bottom=0.24, wspace=0.25, left=0.06, right=0.98)
    finish(fig, "fig_baseline", "Higher sensitivity at fewer false alarms than the SVM baseline",
           "SeizeIT2 SVM: published values. Ours: 29 validation patients; 125-patient 5-fold CV (error bar = ± 5.4).")


def fig_closed_loop():
    d = json.load(open(MEAS / "loop.json"))
    runs = sorted([r for r in d["runs"] if r["tag"] == "6f" and r["personalized"]], key=lambda r: r["rate_pre"])
    agg = d["aggregate"]
    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.6, 1], wspace=0.28, left=0.1, right=0.97, bottom=0.17, top=0.78)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for i, r in enumerate(runs):
        ax.plot([r["rate_pre"], r["rate_post"]], [i, i], color=GRAY, lw=1, zorder=1)
        ax.scatter(r["rate_pre"], i, s=34, color=GRAY, zorder=2)
        ax.scatter(r["rate_post"], i, s=34, color=BLUE, zorder=3)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([r["subject"] for r in runs], fontsize=10)
    ax.set_xlabel("Alarms / hour", fontsize=13)
    ax.set_title("Per patient (6-feature model)", fontsize=14, loc="left")
    ax.set_xlim(-1, 40)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GRAY, label="Before personalization"),
                       Line2D([], [], marker="o", ls="", color=BLUE, label="After personalization")],
              loc="lower right", fontsize=11.5)

    for tag, c in (("6f", BLUE), ("39f", ORANGE)):
        a = agg[tag]
        pre, post = a["rate_pre_same_patients"], a["rate_post_hour_weighted"]
        ax2.plot([0, 1], [pre, post], color=c, lw=2, marker="o", ms=6, label="6 features" if tag == "6f" else "39 features")
        dy = 0.3 if tag == "6f" else -0.3
        ax2.text(-0.06, pre + dy, f"{pre:.2f}", ha="right", va="center", fontsize=13, color=c, fontweight="bold")
        ax2.text(1.06, post - dy, f"{post:.2f}", ha="left", va="center", fontsize=13, color=c, fontweight="bold")
    ax2.set_xlim(-0.6, 1.6)
    ax2.set_ylim(5, 10)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Before", "After"], fontsize=13, color=TXT)
    ax2.set_title("Same 20 personalized\npatients (hour-weighted)", fontsize=14, loc="left")
    ax2.grid(axis="y", color=GRID, lw=0.8)
    ax2.tick_params(length=0)
    ax2.legend(loc="lower left", fontsize=11.5)
    chg = {t: f"{100 * (agg[t]['rate_post_hour_weighted'] / agg[t]['rate_pre_same_patients'] - 1):+.0f}".replace("-", "−")
           for t in ("6f", "39f")}
    finish(fig, "fig_closed_loop",
           f"Personalization: {chg['6f']} % alarms/h (6-feature), {chg['39f']} % (39-feature)\non the same 20 patients",
           "20 personalized of 29 validation patients, SeizeIT2; before = first ~2 h per patient.")


def fig_latency(big=False):
    k = 1.25 if big else 1.0
    s = json.load(open(MEAS / "latency.json"))["summary"]
    keys = ["patch_to_gateway", "gateway_processing", "gateway_to_caregiver", "end_to_end"]
    names = ["Patch → gateway", "Gateway processing", "Gateway → caregiver", "End to end"]
    fig = plt.figure(figsize=BIG_SIZE if big else SIZE)
    if big:
        gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.42, left=0.29, right=0.98, bottom=0.17, top=0.8)
    else:
        gs = fig.add_gridspec(1, 2, width_ratios=[2.4, 1], wspace=0.5, left=0.23, right=0.97, bottom=0.2, top=0.84)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fmt = (lambda v: f"{v:.3g}") if big else (lambda v: f"{v:g}")

    def draw(a, ks, labs, col_fn, xmax, multi=False):
        for i, key in enumerate(ks):
            p50, p99 = s[key]["p50"], s[key]["p99"]
            a.barh(i, p50, height=0.5, color=col_fn(key))
            a.plot([p50, p99], [i, i], color=TXT, lw=1)
            a.plot([p99, p99], [i - 0.12, i + 0.12], color=TXT, lw=1)
            a.text(p99 + xmax * 0.02, i, f"p50 {fmt(p50)}\np99 {fmt(p99)}" if multi else f"p50 {fmt(p50)} | p99 {fmt(p99)}", va="center", fontsize=11.5 * k)
        a.set_yticks(range(len(ks)))
        a.set_yticklabels(labs, fontsize=13 * k)
        a.invert_yaxis()
        a.set_xlim(0, xmax)
        a.grid(axis="x", color=GRID, lw=0.8)
        a.tick_params(length=0, labelsize=11 * k)
        a.set_xlabel("Latency (ms)", fontsize=13 * k)

    draw(ax, keys, names, lambda key: BLUE if key == "end_to_end" else LBLUE, 34 if big else 28)
    ax.set_title("Alarm path", fontsize=14 * k, loc="left")
    draw(ax2, ["gateway_to_cloud_ingest"], ["Cloud ingest"], lambda key: BLUE, 560 if big else 480, multi=True)
    ax2.set_title("Cloud upload", fontsize=14 * (1.1 if big else 1), loc="left")
    ax2.set_xticks([0, 250, 500] if big else [0, 200, 400])
    if big:
        ax2.set_yticklabels([])
        ax2.set_ylabel("")
    if not big:
      ax.legend(handles=[Patch(color=BLUE, label="p50 (end to end)"), Patch(color=LBLUE, label="p50 (hop)"),
                       Line2D([], [], color=TXT, lw=1, label="p50 to p99")],
              loc="upper right", fontsize=11 * k, handlelength=1.2)
    e2e = s["end_to_end"]["p50"]
    finish(fig, "fig_latency", f"Alarm reaches the caregiver in about {e2e:.0f} ms (median)",
           "60 alarms (145 cloud uploads), single PC, no Wi-Fi/phone hop; SeizeIT2 replay at 60x.", big)


def fig_disconnect(big=False):
    k = 1.25 if big else 1.0
    d = json.load(open(MEAS / "disconnect.json"))["summary"]
    lab = {"kill": "Patch killed\n(Last Will)", "heartbeat": "Heartbeats stop", "silent_link": "Link silently\ndropped"} if big else         {"kill": "Patch killed (Last Will)", "heartbeat": "Heartbeats stop", "silent_link": "Link silently dropped"}
    fig, ax = plt.subplots(figsize=BIG_SIZE if big else SIZE)
    for i, r in enumerate(d):
        ax.plot([r["min_s"], r["max_s"]], [i, i], color=BLUE, lw=2, solid_capstyle="butt")
        ax.scatter(r["mean_s"], i, s=70, color=BLUE, zorder=3)
        txt = f"mean {r['mean_s']:g} s" + (f" (range {r['min_s']:g}–{r['max_s']:g})" if r["max_s"] > r["min_s"] else "")
        if big and r["max_s"] > r["min_s"]:
            txt = f"mean {r['mean_s']:.1f} s\nrange {r['min_s']:.1f}–{r['max_s']:.1f}"
        ax.text(r["max_s"] + 0.4, i, txt, va="center", fontsize=12 * k, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.axvline(15, color=GRAY, ls="--", lw=1.2)
    ax.text(15.2, -0.55, "heartbeat timeout", color=TXT2, fontsize=12 * k, va="center")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([lab[r["mode"]] for r in d], fontsize=13 * k)
    ax.set_ylim(len(d) - 0.5, -0.8)
    ax.set_xlim(-0.5, 28 if big else 26)
    ax.set_xlabel("Detection time (s)", fontsize=13 * k)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(length=0, labelsize=11 * k)
    if not big:
      ax.legend(handles=[Line2D([], [], marker="o", ls="-", color=BLUE, label="Mean, min–max range"),
                       Line2D([], [], ls="--", color=GRAY, label="Timeout (15 s)")],
              loc="center right" if big else "lower left", fontsize=11.5 * k)
    n = sum(r["trials"] for r in d)
    ok = sum(r["detected"] for r in d)
    fig.subplots_adjust(left=0.27 if big else 0.24, right=0.98 if big else 0.97, bottom=0.2 if big else 0.2, top=0.86 if big else 0.88)
    finish(fig, "fig_disconnect", f"Device loss detected within 15 s in {ok} of {n} trials",
           "10 trials per failure mode, single PC, MQTT broker, synthetic EEG source.", big)


REPORT_OUT = ROOT.parent / "docs" / "figures"


def report_rc():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})


def fig_baseline_report():
    report_rc()
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    labels = ["SeizeIT2\nSVM", "Ours\n29 val.\n+ feedback", "Ours\n125-pt CV\n+ feedback"]
    sens, fa = [71, 74.0, 82.8], [11, 9.2, 9.6]
    cols = [GRAY, BLUE, LBLUE]
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, vals, ttl in ((axs[0], sens, "Sensitivity (%)"), (axs[1], fa, "False alarms / hour")):
        ax.bar(range(3), vals, width=0.6, color=cols, edgecolor=[GRAY, BLUE, BLUE], linewidth=1)
        ax.set_title(ttl, loc="left")
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, color=TXT)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
        for i, v in enumerate(vals):
            if ax is axs[0] and i == 2:
                ax.errorbar(i, v, yerr=5.4, color=TXT, lw=1, capsize=3)
                ax.text(i, v + 6.2, f"{v:.1f} ± 5.4", ha="center", va="bottom", fontsize=9, fontweight="bold")
            else:
                ax.text(i, v + 0.02 * max(vals), f"{v:g}" if v == int(v) else f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axs[0].set_ylim(0, 100)
    axs[1].set_ylim(0, 13)
    fig.tight_layout()
    fig.savefig(REPORT_OUT / "fig_baseline_report.png", dpi=300, facecolor="white")
    plt.close(fig)


def fig_closed_loop_report():
    report_rc()
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    agg = json.load(open(MEAS / "loop.json"))["aggregate"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for tag, c, name in (("6f", BLUE, "6 features"), ("39f", ORANGE, "39 features")):
        pre, post = agg[tag]["rate_pre_same_patients"], agg[tag]["rate_post_hour_weighted"]
        ax.plot([0, 1], [pre, post], color=c, lw=2, marker="o", ms=6, label=name)
        dy = 0.3 if tag == "6f" else -0.3
        ax.text(-0.05, pre + dy, f"{pre:.2f}", ha="right", va="center", fontsize=9, color=c, fontweight="bold")
        ax.text(1.05, post - dy, f"{post:.2f}", ha="left", va="center", fontsize=9, color=c, fontweight="bold")
        chg = f"{100 * (post / pre - 1):+.0f} %".replace("-", "−")
        ax.text(0.5, (pre + post) / 2 + (0.45 if tag == "6f" else -0.45), chg, ha="center", va="center",
                fontsize=9, color=c, fontweight="bold")
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(5, 10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before personalization", "After personalization"], color=TXT)
    ax.set_ylabel("Alarms / hour")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", ncol=2)
    fig.tight_layout()
    fig.savefig(REPORT_OUT / "fig_closed_loop_report.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        fig_baseline_report()
        fig_closed_loop_report()
        sys.exit()
    if "--big" in sys.argv:
        fig_latency(True)
        fig_disconnect(True)
    else:
        fig_baseline()
        fig_closed_loop()
        fig_latency()
        fig_disconnect()
