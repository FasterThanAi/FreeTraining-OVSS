# Joint grounding — kill test

2016 tiles, τ 0.1, catch-all `clutter`, 490,655,997 labelled px scored in every arm (asserted). Primary readout: `head-mean`, α = 1, no labels.

## J1 — does the competition separate the confused pairs better than SAM 3's scores?

| pair | AUC scores | AUC joint attention (primary) |
|---|---|---|
| road / building | 0.977 | 0.416 |
| road / grass | 0.964 | 0.575 |
| road / tree | 0.978 | 0.422 |
| road / car | 0.996 | 0.655 |
| building / grass | 0.987 | 0.693 |
| building / tree | 0.996 | 0.579 |
| building / car | 0.998 | 0.527 |
| grass / tree | 0.872 | 0.561 |
| grass / car | 0.999 | 0.925 |
| tree / car | 0.998 | 0.788 |

## The arms

| arm | mIoU | Δ vs A | excl. catch-all | Δ |
|---|---|---|---|---|
| A | 57.87 | +0.00 | 66.05 | +0.00 |
| A+head-mean | 58.19 | +0.32 | 66.42 | +0.37 |
| A+head-sum | 58.19 | +0.32 | 66.42 | +0.37 |
| A+head-eot | 58.14 | +0.27 | 66.37 | +0.32 |
| A+enc-mean | 58.08 | +0.21 | 66.30 | +0.25 |
| A+enc-sum | 58.08 | +0.21 | 66.30 | +0.25 |
| A+enc-eot | 58.09 | +0.22 | 66.34 | +0.29 |
| A+head-mean SHUFFLED | 56.92 | -0.95 | 64.92 | -1.13 |
| pi only (head-mean) | 6.06 | -51.81 | 6.43 | -59.62 |

⚠️ Only `A+head-mean` (and its C row) is the pre-registered method. The other source/mode rows are printed so nobody has to ask, and are NOT a selection. `SHUFFLED` gives each class another class's readout (the control).

## Per class IoU

| class | A | A+head-mean | A+head-sum | A+head-eot | A+enc-mean | A+enc-sum | A+enc-eot | A+head-mean SHUFFLED | pi only (head-mean) |
|---|---|---|---|---|---|---|---|---|---|
| road | 73.70 | 73.71 | 73.71 | 73.55 | 73.36 | 73.36 | 73.25 | 73.59 | 3.51 |
| building | 84.84 | 84.95 | 84.95 | 84.95 | 84.75 | 84.75 | 84.66 | 84.76 | 9.45 |
| grass | 57.26 | 57.45 | 57.45 | 57.35 | 57.41 | 57.41 | 57.40 | 56.24 | 4.04 |
| tree | 37.62 | 38.47 | 38.47 | 38.57 | 39.24 | 39.24 | 39.53 | 33.67 | 14.56 |
| car | 76.84 | 77.55 | 77.55 | 77.44 | 76.76 | 76.76 | 76.88 | 76.32 | 0.57 |
| clutter | 16.96 | 17.00 | 17.00 | 16.96 | 16.93 | 16.93 | 16.84 | 16.93 | 4.21 |
