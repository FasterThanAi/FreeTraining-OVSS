# Joint grounding — kill test

1816 tiles, τ 0.1, catch-all `clutter`, 441,779,185 labelled px scored in every arm (asserted). Primary readout: `head-mean`, α = 1, no labels.

## J1 — does the competition separate the confused pairs better than SAM 3's scores?

| pair | AUC scores | AUC joint attention (primary) |
|---|---|---|
| road / building | 0.977 | 0.416 |
| road / grass | 0.962 | 0.572 |
| road / tree | 0.979 | 0.423 |
| road / car | 0.996 | 0.653 |
| building / grass | 0.987 | 0.692 |
| building / tree | 0.996 | 0.585 |
| building / car | 0.997 | 0.525 |
| grass / tree | 0.873 | 0.557 |
| grass / car | 0.999 | 0.924 |
| tree / car | 0.998 | 0.791 |

## The arms

| arm | mIoU | Δ vs A | excl. catch-all | Δ |
|---|---|---|---|---|
| A | 57.63 | +0.00 | 65.89 | +0.00 |
| A+head-mean | 57.95 | +0.32 | 66.26 | +0.38 |
| A+head-sum | 57.95 | +0.32 | 66.26 | +0.38 |
| A+head-eot | 57.92 | +0.29 | 66.23 | +0.35 |
| A+enc-mean | 57.87 | +0.24 | 66.18 | +0.29 |
| A+enc-sum | 57.87 | +0.24 | 66.18 | +0.29 |
| A+enc-eot | 57.88 | +0.25 | 66.21 | +0.33 |
| A+head-mean SHUFFLED | 56.66 | -0.96 | 64.73 | -1.15 |
| pi only (head-mean) | 6.10 | -51.52 | 6.47 | -59.41 |
| C | 63.30 | +5.67 | 72.78 | +6.89 |
| C+head-mean | 63.38 | +5.75 | 72.91 | +7.02 |
| C+head-mean SHUFFLED | 62.92 | +5.29 | 72.27 | +6.39 |

- **C+head-mean − C = +0.08** (excl. +0.13)

⚠️ Only `A+head-mean` (and its C row) is the pre-registered method. The other source/mode rows are printed so nobody has to ask, and are NOT a selection. `SHUFFLED` gives each class another class's readout (the control).

## Per class IoU

| class | A | A+head-mean | A+head-sum | A+head-eot | A+enc-mean | A+enc-sum | A+enc-eot | A+head-mean SHUFFLED | pi only (head-mean) | C | C+head-mean | C+head-mean SHUFFLED |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road | 73.21 | 73.23 | 73.23 | 73.12 | 72.95 | 72.95 | 72.84 | 73.08 | 3.47 | 75.13 | 75.12 | 75.05 |
| building | 84.84 | 84.96 | 84.96 | 84.98 | 84.74 | 84.74 | 84.64 | 84.76 | 9.55 | 84.80 | 84.96 | 84.73 |
| grass | 56.94 | 57.13 | 57.13 | 57.10 | 57.23 | 57.23 | 57.22 | 55.89 | 4.00 | 62.05 | 62.16 | 61.67 |
| tree | 37.65 | 38.46 | 38.46 | 38.55 | 39.27 | 39.27 | 39.56 | 33.71 | 14.81 | 59.09 | 59.41 | 57.13 |
| car | 76.79 | 77.54 | 77.54 | 77.41 | 76.70 | 76.70 | 76.81 | 76.23 | 0.54 | 82.82 | 82.89 | 82.79 |
| clutter | 16.34 | 16.38 | 16.38 | 16.34 | 16.31 | 16.31 | 16.22 | 16.31 | 4.26 | 15.90 | 15.73 | 16.12 |
