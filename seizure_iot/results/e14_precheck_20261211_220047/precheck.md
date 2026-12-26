# E14 movement pre-check (e11_cv_6f_20261114_162840)

Recordings with movement data: 107 (4 subjects: sub-097, sub-098, sub-099, sub-125), background 315 h. Alarm events: 3728 (3710 false, 18 true). Seizures: 20, detected 16.

## EEG-module dynamic acc, RMS over last 30 s (log)

Background percentiles: p50=-7.20, p75=-5.73, p90=-3.47, p95=-0.95

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 3710 | -6.25 | 0.42 | 0.21 |
| true_alarms | 18 | -4.29 | 0.83 | 0.22 |
| seizure_onsets | 20 | -7.19 | 0.30 | 0.00 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 2280/3710 | 17/18 | 15/16 |
| p75 | 1549/3710 | 15/18 | 13/16 |
| p90 | 762/3710 | 4/18 | 2/16 |
| p95 | 461/3710 | 3/18 | 1/16 |

## EEG-module gyro RMS over last 30 s (log)

Background percentiles: p50=-6.90, p75=-5.82, p90=-4.36, p95=-3.81

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 1817 | -6.59 | 0.33 | 0.10 |
| true_alarms | 8 | -5.30 | 0.62 | 0.12 |
| seizure_onsets | 6 | -6.60 | 0.17 | 0.00 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 1100/3710 | 8/18 | 6/16 |
| p75 | 602/3710 | 5/18 | 5/16 |
| p90 | 181/3710 | 1/18 | 1/16 |
| p95 | 94/3710 | 0/18 | 0/16 |
