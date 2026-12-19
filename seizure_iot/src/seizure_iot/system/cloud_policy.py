"""Per-patient threshold from caregiver feedback + shadow summaries (same rule as experiment e6/e11):
after MIN_HISTORY_H of history pick the LOWEST threshold whose past false alarms/hour <= FA_TARGET,
but not above the HIGHEST threshold that still caught every past seizure.
Seizure times are not known exactly in the cloud: a seizure = an incident the caregiver marked 'true'
(alarm times widened by BEFORE_S/AFTER_S) or a 'missed' report (event time +- MISSED_S)."""
import json

import numpy as np

FA_TARGET = 5.0
MIN_HISTORY_H = 2.0
BEFORE_S, AFTER_S, MISSED_S = 120.0, 60.0, 120.0
MIN_CHANGE = 0.01


def seizure_intervals(store, pid):
    out = []
    for r in store.q("""SELECT i.t_dev_start, i.t_dev_last FROM feedback f JOIN incidents i ON i.id = f.incident_id
                        WHERE f.pid = ? AND f.label = 'true'""", (pid,)):
        out.append((r["t_dev_start"] - BEFORE_S, r["t_dev_last"] + AFTER_S))
    for r in store.q("SELECT event_t_dev FROM feedback WHERE pid = ? AND label = 'missed'", (pid,)):
        out.append((r["event_t_dev"] - MISSED_S, r["event_t_dev"] + MISSED_S))
    return out


def choose_threshold(summaries, seizures, fa_target=FA_TARGET, min_hours=MIN_HISTORY_H):
    """summaries: list of dicts (t_start, t_end, thresholds, edges). Returns (threshold or None, details)."""
    if not summaries:
        return None, {"reason": "no history"}
    hours = sum(s["t_end"] - s["t_start"] for s in summaries) / 3600
    if hours < min_hours:
        return None, {"reason": f"history {hours:.2f} h < {min_hours} h"}
    th = np.asarray(summaries[0]["thresholds"])
    fa, caught = np.zeros(len(th)), np.zeros(len(th), int)
    sz = np.asarray(seizures, float).reshape(-1, 2)
    covered = max(s["t_end"] for s in summaries)
    sz = sz[sz[:, 1] <= covered]          # seizures whose hour is not summarized yet are judged later
    for j in range(len(th)):
        e = np.asarray([t for s in summaries for t in s["edges"][j]], float)
        inside = ((e[:, None] >= sz[None, :, 0]) & (e[:, None] <= sz[None, :, 1])) if len(sz) and len(e) \
            else np.zeros((len(e), len(sz)), bool)
        fa[j] = (~inside.any(1)).sum() / hours
        caught[j] = int(inside.any(0).sum())
    ok = np.flatnonzero(fa <= fa_target)
    t_fa = th[ok[0]] if len(ok) else th[-1]
    if len(sz):
        all_caught = np.flatnonzero(caught >= len(sz))
        t = min(t_fa, th[all_caught[-1]] if len(all_caught) else th[0])
    else:
        t = t_fa
    return float(t), {"hours": round(hours, 2), "n_seizures": len(sz), "t_fa": float(t_fa),
                      "fa_at_t": float(fa[list(th).index(t)])}


def update_patient(store, pid, current_default=None):
    """Recompute and store a new config if the threshold changed. Returns (threshold, version or None, details)."""
    if store.locked(pid):
        cur = store.config(pid)
        return (cur["threshold"] if cur else None), None, {"reason": "locked"}
    summ = [json.loads(r["body"]) for r in store.q("SELECT body FROM summaries WHERE pid = ? ORDER BY t_start", (pid,))]
    t, det = choose_threshold(summ, seizure_intervals(store, pid))
    if t is None:
        return None, None, det
    cur = store.config(pid)
    cur_t = cur["threshold"] if cur else current_default
    if cur_t is not None and abs(cur_t - t) < MIN_CHANGE:
        return t, None, det
    v = store.set_config(pid, t, "feedback")
    return t, v, det
