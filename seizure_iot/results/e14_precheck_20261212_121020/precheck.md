# E14 movement pre-check (e11_cv_6f_20261114_162840)

Recordings with movement data: 2464 (115 subjects: sub-001, sub-002, sub-003, sub-004, sub-005, sub-006, sub-007, sub-008, sub-009, sub-010, sub-011, sub-012, sub-015, sub-016, sub-017, sub-018, sub-019, sub-020, sub-021, sub-022, sub-023, sub-024, sub-025, sub-026, sub-027, sub-028, sub-029, sub-030, sub-031, sub-032, sub-033, sub-034, sub-035, sub-036, sub-037, sub-038, sub-039, sub-040, sub-041, sub-042, sub-043, sub-044, sub-045, sub-046, sub-047, sub-049, sub-050, sub-051, sub-052, sub-053, sub-054, sub-055, sub-056, sub-057, sub-058, sub-059, sub-060, sub-061, sub-062, sub-063, sub-064, sub-065, sub-066, sub-067, sub-068, sub-069, sub-070, sub-071, sub-072, sub-073, sub-074, sub-075, sub-076, sub-077, sub-078, sub-079, sub-080, sub-083, sub-084, sub-085, sub-086, sub-088, sub-089, sub-092, sub-093, sub-094, sub-095, sub-096, sub-097, sub-098, sub-099, sub-100, sub-101, sub-102, sub-103, sub-104, sub-105, sub-106, sub-107, sub-108, sub-109, sub-110, sub-111, sub-112, sub-113, sub-114, sub-115, sub-116, sub-117, sub-118, sub-119, sub-122, sub-123, sub-124, sub-125), background 10882 h. Alarm events: 115463 (114773 false, 690 true). Seizures: 798, detected 610.

## EEG-module dynamic acc, RMS over last 30 s (log)

Background percentiles: p50=-7.40, p75=-5.78, p90=-4.88, p95=-3.60

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 114773 | -6.18 | 0.42 | 0.17 |
| true_alarms | 690 | -5.82 | 0.48 | 0.22 |
| seizure_onsets | 796 | -7.31 | 0.25 | 0.11 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 88056/114773 | 615/690 | 539/610 |
| p75 | 47736/114773 | 334/690 | 294/610 |
| p90 | 19764/114773 | 150/690 | 130/610 |
| p95 | 7169/114773 | 42/690 | 33/610 |

## EEG-module gyro RMS over last 30 s (log)

Background percentiles: p50=-6.49, p75=-5.04, p90=-4.00, p95=-3.53

| group | n | median | above bg p75 | above bg p90 |
|---|---|---|---|---|
| false_alarms | 105631 | -4.75 | 0.58 | 0.29 |
| true_alarms | 613 | -4.44 | 0.67 | 0.35 |
| seizure_onsets | 702 | -6.18 | 0.29 | 0.13 |

Motion veto (suppress alarm if level > background percentile):

| bg pct | false removed | true events vetoed | seizures lost |
|---|---|---|---|
| p50 | 87262/105631 | 565/613 | 490/610 |
| p75 | 60779/105631 | 412/613 | 346/610 |
| p90 | 30656/105631 | 213/613 | 178/610 |
| p95 | 15784/105631 | 130/613 | 112/610 |
