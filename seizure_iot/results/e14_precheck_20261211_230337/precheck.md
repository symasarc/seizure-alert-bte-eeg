# E14 movement pre-check (e11_cv_6f_20261114_162840)

Recordings with movement data: 188 (12 subjects: sub-097, sub-098, sub-099, sub-100, sub-101, sub-102, sub-103, sub-104, sub-105, sub-106, sub-107, sub-125), background 1190 h. Alarm events: 13828 (13794 false, 34 true). Seizures: 55, detected 30.

## EEG-module dynamic acc, RMS over last 30 s (log)

Background percentiles: p50=-7.07, p75=-5.45, p90=-3.51, p95=-3.22

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 13794 | -6.27 | 0.33 | 0.11 |
| true_alarms | 34 | -5.17 | 0.53 | 0.15 |
| seizure_onsets | 55 | -7.02 | 0.27 | 0.02 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 9110/13794 | 29/34 | 25/30 |
| p75 | 4573/13794 | 18/34 | 16/30 |
| p90 | 1576/13794 | 5/34 | 3/30 |
| p95 | 1058/13794 | 3/34 | 1/30 |

## EEG-module gyro RMS over last 30 s (log)

Background percentiles: p50=-6.32, p75=-4.82, p90=-3.96, p95=-3.53

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 10309 | -5.18 | 0.41 | 0.19 |
| true_alarms | 18 | -4.99 | 0.44 | 0.17 |
| seizure_onsets | 28 | -6.48 | 0.29 | 0.11 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 7204/10309 | 14/18 | 12/30 |
| p75 | 4240/10309 | 8/18 | 7/30 |
| p90 | 1974/10309 | 3/18 | 3/30 |
| p95 | 1006/10309 | 1/18 | 1/30 |
