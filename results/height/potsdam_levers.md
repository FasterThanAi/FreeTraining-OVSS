# Height prior — kill test

14 source images, τ 0.1, catch-all `clutter`, cache stride 1, 441,779,185 labelled px scored in every arm (asserted).

nDSM scale fitted without labels: **0.1050 m/unit** (per image 2_13 0.1055, 2_14 0.1023, 3_13 0.1053, 3_14 0.1045, 4_13 0.1047, 4_14 0.1052, 4_15 0.1049, 5_13 0.0978, 5_14 0.0999, 5_15 0.1062, 6_13 0.1052, 6_14 0.1175, 6_15 0.1056, 7_13 0.0995)

nDSM ground code fitted without labels (commonest of the lowest 30% codes): 2_13 10.0, 2_14 10.0, 3_13 10.0, 3_14 10.0, 4_13 10.0, 4_14 10.0, 4_15 10.0, 5_13 10.0, 5_14 10.0, 5_15 10.0, 6_13 10.0, 6_14 10.0, 6_15 10.0, 7_13 10.0

## G1 — heights per GT class (must be physically sane before anything is read)

| class | px with height | median h (m) | p10 | p90 | frozen prior |
|---|---|---|---|---|---|
| road | 135,988,436 | 0.12 | 0.12 | 0.62 | [0.0, 0.5] |
| building | 110,542,303 | 11.88 | 3.88 | 18.38 | [2.5, 60.0] |
| grass | 91,247,895 | 0.12 | 0.12 | 1.12 | [0.0, 1.0] |
| tree | 76,912,305 | 0.88 | 0.12 | 11.62 | [2.0, 40.0] |
| car | 6,965,612 | 0.12 | 0.12 | 1.38 | [0.8, 2.5] |
| clutter | 18,965,906 | 0.12 | 0.12 | 3.38 | uniform |

## H0 — can height separate the confused pairs better than SAM 3's scores?

| pair | AUC height | AUC scores (log ratio) |
|---|---|---|
| road / building | 0.985 | 0.977 |
| road / grass | 0.538 | 0.962 |
| road / tree | 0.763 | 0.979 |
| road / car | 0.618 | 0.996 |
| building / grass | 0.981 | 0.987 |
| building / tree | 0.868 | 0.996 |
| building / car | 0.990 | 0.997 |
| grass / tree | 0.734 | 0.873 |
| grass / car | 0.575 | 0.999 |
| tree / car | 0.699 | 0.998 |

## The arms (full mIoU and catch-all-excluded)

| arm | mIoU | Δ vs A | excl. catch-all | Δ |
|---|---|---|---|---|
| A | 57.63 | +0.00 | 65.89 | +0.00 |
| A+L | 55.40 | -2.23 | 63.83 | -2.06 |
| A+Lx | 41.59 | -16.04 | 48.53 | -17.35 |
| A+O | 60.41 | +2.78 | 69.43 | +3.54 |
| A+O* | 60.45 | +2.82 | 69.48 | +3.59 |
| A+L β0.5 | 55.91 | -1.71 | 64.18 | -1.71 |
| A+L β2 | 48.79 | -8.84 | 56.19 | -9.70 |
| C | 63.30 | +5.67 | 72.78 | +6.89 |
| C+L | 56.75 | -0.88 | 65.46 | -0.43 |
| C+O | 64.12 | +6.50 | 74.10 | +8.21 |
| C+Lx | 41.44 | -16.19 | 48.42 | -17.46 |

⚠️ `A+O*` peeks at every tile's labels: a ceiling, never a result. `A+O` is fitted on the other folds' source images (labelled). `A+L` uses no labels. β rows are a sensitivity, not a selection.

## Paired bootstrap over source images (2000 draws)

| contrast | Δ mIoU | 95% CI | images improved |
|---|---|---|---|
| A+L − A | -2.23 | [-3.36, -1.11] | 1/14 |
| A+O − A | +2.78 | [+2.25, +3.31] | 14/14 |
| A+O* − A | +2.82 | [+2.29, +3.36] | 14/14 |
| A+Lx − A | -16.04 | [-17.98, -14.00] | 0/14 |
| C+L − C | -6.55 | [-7.48, -5.64] | 0/14 |
| C+O − C | +0.83 | [+0.49, +1.16] | 12/14 |
| C+Lx − C | -21.86 | [-23.55, -20.05] | 0/14 |

## Per class IoU

| class | A | A+L | A+Lx | A+O | A+O* | A+L β0.5 | A+L β2 | C | C+L | C+O | C+Lx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| road | 73.21 | 72.68 | 66.65 | 74.26 | 74.28 | 72.92 | 72.17 | 75.13 | 73.42 | 76.21 | 64.11 |
| building | 84.84 | 87.99 | 32.13 | 89.02 | 89.02 | 88.82 | 87.05 | 84.80 | 86.95 | 88.30 | 31.60 |
| grass | 56.94 | 56.47 | 49.48 | 59.82 | 59.92 | 56.37 | 56.33 | 62.05 | 57.36 | 63.55 | 46.37 |
| tree | 37.65 | 23.88 | 18.82 | 45.29 | 45.40 | 25.61 | 23.37 | 59.09 | 29.16 | 59.73 | 22.61 |
| car | 76.79 | 78.13 | 75.59 | 78.75 | 78.76 | 77.18 | 42.02 | 82.82 | 80.39 | 82.70 | 77.42 |
| clutter | 16.34 | 13.22 | 6.86 | 15.34 | 15.32 | 14.58 | 11.77 | 15.90 | 13.21 | 14.26 | 6.51 |
