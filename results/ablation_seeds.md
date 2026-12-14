# A/B ablation across training seeds (test split)

Common setting, chosen on calibration scenes with the baseline: threshold 0.45, 3-of-5.

| Seed | Model | Smoke clips detected | Negative clips with alarm | Steam | Fog | Cloud | Other | False alarm events |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| – | survany (baseline) | 9/9 | 6/15 | 3/3 | 2/3 | 0/4 | 1/5 | 7 |
| 42 | A | 6/9 | 4/15 | 2/3 | 1/3 | 1/4 | 0/5 | 4 |
| 42 | B | 6/9 | 6/15 | 3/3 | 1/3 | 1/4 | 1/5 | 6 |
| 43 | A | 6/9 | 5/15 | 2/3 | 1/3 | 1/4 | 1/5 | 5 |
| 43 | B | 7/9 | 6/15 | 2/3 | 2/3 | 1/4 | 1/5 | 7 |
| 44 | A | 6/9 | 4/15 | 2/3 | 2/3 | 0/4 | 0/5 | 4 |
| 44 | B | 6/9 | 5/15 | 2/3 | 2/3 | 1/4 | 0/5 | 5 |

Each model with its own threshold and rule, chosen on the same calibration scenes by the same criterion:

| Seed | Model (threshold, rule) | Smoke clips detected | Negative clips with alarm | Steam | Fog | Cloud | Other | False alarm events |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 42 | A (0.35, 3/5) | 6/9 | 5/15 | 3/3 | 1/3 | 1/4 | 0/5 | 5 |
| 42 | B (0.25, 3/5) | 8/9 | 6/15 | 3/3 | 1/3 | 1/4 | 1/5 | 6 |
| 43 | A (0.50, 3/5) | 6/9 | 5/15 | 2/3 | 1/3 | 1/4 | 1/5 | 5 |
| 43 | B (0.35, 3/5) | 7/9 | 7/15 | 2/3 | 2/3 | 2/4 | 1/5 | 8 |
| 44 | A (0.40, 1/1) | 7/9 | 7/15 | 3/3 | 2/3 | 2/4 | 0/5 | 7 |
| 44 | B (0.50, 3/5) | 6/9 | 5/15 | 2/3 | 2/3 | 1/4 | 0/5 | 5 |

Verification-time curve at the common threshold (M positive samples in a row at 2 Hz): false alarm events / smoke clips detected.

| Seed | Model | M=1 (0.5 s) | M=3 (1.5 s) | M=5 (2.5 s) | M=8 (4 s) | M=20 (10 s) |
|---|---|---:|---:|---:|---:|---:|
| – | survany (baseline) | 10 / 9 | 7 / 9 | 5 / 8 | 3 / 8 | 2 / 7 |
| 42 | A | 6 / 7 | 4 / 6 | 4 / 6 | 4 / 6 | 2 / 4 |
| 42 | B | 8 / 6 | 5 / 6 | 5 / 5 | 3 / 5 | 3 / 1 |
| 43 | A | 8 / 8 | 5 / 6 | 4 / 6 | 4 / 6 | 3 / 5 |
| 43 | B | 9 / 7 | 6 / 7 | 4 / 6 | 3 / 6 | 0 / 3 |
| 44 | A | 6 / 7 | 4 / 6 | 4 / 6 | 3 / 6 | 0 / 3 |
| 44 | B | 5 / 7 | 5 / 6 | 5 / 6 | 4 / 6 | 3 / 3 |

B minus A per seed at the common setting (negative = B better for alarms, positive = B better for smoke):

| Seed | Negative clips with alarm | False alarm events | Smoke clips detected |
|---|---:|---:|---:|
| 42 | +2 | +2 | +0 |
| 43 | +1 | +2 | +1 |
| 44 | +1 | +1 | +0 |
