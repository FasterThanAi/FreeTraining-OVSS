# Audit finish: scorecard (prereg/predict_audit_finish.md)

## Part A: logit adjustment against the per-class scale (land-cover mIoU, mean of 3 draws)

| cell | G1 | A | B | C | LA1 | LAt (t per draw) | LAp (t) | C − B | C − LAt | LAt − B | LA1 − B | C ahead of LAt | CPU fit B / C / LAt (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dlrsd_SegEarth-OV3 | ✅ | 37.90 | 39.50 | 43.74 | 35.99 | 39.03 (0.0, 0.5, 0.0) | 42.47 (0.25, 0.5, 0.25) | +4.25 | +4.72 | -0.47 | -3.51 | 3/3 | 0.9 / 826 / 11 |
| loveda_ProC-SAM3 | ✅ | 47.03 | 48.35 | 49.78 | 43.32 | 48.99 (0.25, 0.25, 0.25) | 48.81 (0.25, 0.25, 0.25) | +1.43 | +0.79 | +0.64 | -5.03 | 3/3 | 0.2 / 106 / 3 |
| loveda_SegEarth-OV3 | ✅ | 47.68 | 48.79 | 49.89 | 43.16 | 48.74 (0.25, 0.25, 0.25) | 48.87 (0.25, 0.25, 0.0) | +1.10 | +1.15 | -0.05 | -5.63 | 3/3 | 0.2 / 108 / 3 |
| potsdam_ConInfer | ✅ | 53.33 | 55.64 | 57.33 | 51.95 | 55.63 (0.0, 0.0, 0.0) | 55.58 (0.0, 0.75, 0.0) | +1.69 | +1.70 | -0.01 | -3.68 | 3/3 | 0.1 / 82 / 3 |
| potsdam_ProC-SAM3 | ✅ | 66.60 | 66.48 | 72.08 | 65.91 | 66.35 (0.0, 0.25, 0.25) | 68.48 (0.75, 0.5, 0.75) | +5.60 | +5.72 | -0.12 | -0.57 | 3/3 | 0.1 / 79 / 3 |
| potsdam_SegEarth-OV | ✅ | 53.38 | 56.20 | 59.12 | 20.13 | 56.19 (0.0, 0.0, 0.0) | 56.19 (0.0, 0.0, 0.0) | +2.92 | +2.92 | -0.00 | -36.07 | 3/3 | 0.1 / 81 / 3 |
| potsdam_SegEarth-OV3 | ✅ | 65.98 | 66.71 | 72.29 | 66.06 | 66.77 (0.0, 0.0, 0.5) | 69.48 (1.0, 0.75, 1.0) | +5.59 | +5.53 | +0.06 | -0.65 | 3/3 | 0.1 / 80 / 3 |
| uavid_SegEarth-OV3 | ✅ | 57.15 | 58.17 | 64.82 | 48.01 | 58.18 (0.0, 0.0, 0.0) | 64.27 (1.0, 1.0, 1.0) | +6.65 | +6.65 | +0.01 | -10.16 | 3/3 | 0.2 / 111 / 3 |
| vaihingen_SegEarth-OV3 | ✅ | 71.62 | 73.79 | 74.15 | 73.55 | 73.93 (0.25, 0.25, 0.25) | 73.95 (0.25, 0.25, 0.0) | +0.36 | +0.21 | +0.14 | -0.24 | 2/3 | 0.1 / 82 / 3 |

Primary cells with a passing gate: 5 of 5 (loveda, potsdam, vaihingen, uavid, dlrsd).

| | prediction | measured | |
|---|---|---|---|
| LA1 | C − LAt ≥ +0.5, C ahead in every draw, on ≥ 3 of 5 | 4 of 5: loveda, potsdam, uavid, dlrsd | ✅ |
| LA2 | LAt − B < +0.5 on ≥ 4 of 5 | 5 of 5: loveda, potsdam, vaihingen, uavid, dlrsd | ✅ |
| LA3 | (LAt − B)/(C − B) largest on LoveDA | largest: vaihingen (loveda -0.05, potsdam 0.01, vaihingen 0.40, uavid 0.00, dlrsd -0.11) | ⛔ |
| LA4 | LA1 − B < 0 on ≥ 3 of 5 | 5 of 5: loveda, potsdam, vaihingen, uavid, dlrsd | ✅ |

**Branch:** LA1 ✅: logit adjustment is a baseline row; the scale is mostly not prior correction; prices and verdicts unchanged.

## Part B: cost of the context window (SegEarth-OV3)

| dataset | tiles | s/tile a | s/tile c | c / a (paired median) | peak MB a | peak MB c | encoder passes a / c | prompt passes | GPU |
|---|---|---|---|---|---|---|---|---|---|
| potsdam_sam3 | 60 | 0.580 | 0.630 | 1.09 (1.09) | 5548 | 5813 | 1 / 1 | 6 | NVIDIA RTX 2000 Ada Generation NVIDIA RTX 2000 Ada Generation, 70.00 W |
| vaihingen_sam3 | 60 | 0.584 | 0.639 | 1.10 (1.09) | 5568 | 5919 | 1 / 1 | 6 | NVIDIA RTX 2000 Ada Generation NVIDIA RTX 2000 Ada Generation, 70.00 W |
