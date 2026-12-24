# Height prior — kill test

14 source images, τ 0.1, catch-all `clutter`, cache stride 1, 490,655,997 labelled px scored in every arm (asserted).

nDSM scale fitted without labels: **0.1050 m/unit** (per image 2_13 0.1055, 2_14 0.1023, 3_13 0.1053, 3_14 0.1045, 4_13 0.1047, 4_14 0.1052, 4_15 0.1049, 5_13 0.0978, 5_14 0.0999, 5_15 0.1062, 6_13 0.1052, 6_14 0.1175, 6_15 0.1056, 7_13 0.0995)

nDSM ground code fitted without labels (commonest of the lowest 30% codes): 2_13 10.0, 2_14 10.0, 3_13 10.0, 3_14 10.0, 4_13 10.0, 4_14 10.0, 4_15 10.0, 5_13 10.0, 5_14 10.0, 5_15 10.0, 6_13 10.0, 6_14 10.0, 6_15 10.0, 7_13 10.0

## G1 — heights per GT class (must be physically sane before anything is read)

| class | px with height | median h (m) | p10 | p90 | frozen prior |
|---|---|---|---|---|---|
| road | 152,741,285 | 0.12 | 0.12 | 0.62 | [0.0, 0.5] |
| building | 122,168,322 | 11.62 | 3.88 | 18.38 | [2.5, 60.0] |
| grass | 101,133,345 | 0.12 | 0.12 | 1.12 | [0.0, 1.0] |
| tree | 84,355,354 | 0.88 | 0.12 | 11.62 | [2.0, 40.0] |
| car | 7,782,459 | 0.12 | 0.12 | 1.12 | [0.8, 2.5] |
| clutter | 21,026,593 | 0.12 | 0.12 | 3.38 | uniform |

## H0 — can height separate the confused pairs better than SAM 3's scores?

| pair | AUC height | AUC scores (log ratio) |
|---|---|---|
| road / building | 0.984 | 0.977 |
| road / grass | 0.538 | 0.964 |
| road / tree | 0.762 | 0.978 |
| road / car | 0.617 | 0.996 |
| building / grass | 0.980 | 0.987 |
| building / tree | 0.867 | 0.996 |
| building / car | 0.989 | 0.998 |
| grass / tree | 0.733 | 0.872 |
| grass / car | 0.575 | 0.999 |
| tree / car | 0.699 | 0.998 |

## The arms (full mIoU and catch-all-excluded)

| arm | mIoU | Δ vs A | excl. catch-all | Δ |
|---|---|---|---|---|
| A | 57.87 | +0.00 | 66.05 | +0.00 |
| A+L | 55.49 | -2.38 | 63.86 | -2.19 |
| A+Lx | 41.67 | -16.20 | 48.60 | -17.45 |
| A+O | 60.51 | +2.64 | 69.44 | +3.39 |
| A+O* | 60.55 | +2.68 | 69.50 | +3.45 |
| A+L β0.5 | 56.06 | -1.81 | 64.25 | -1.80 |
| A+L β2 | 48.78 | -9.09 | 56.11 | -9.94 |

⚠️ `A+O*` peeks at every tile's labels: a ceiling, never a result. `A+O` is fitted on the other folds' source images (labelled). `A+L` uses no labels. β rows are a sensitivity, not a selection.

## Paired bootstrap over source images (2000 draws)

| contrast | Δ mIoU | 95% CI | images improved |
|---|---|---|---|
| A+L − A | -2.38 | [-3.43, -1.35] | 1/14 |
| A+O − A | +2.64 | [+2.17, +3.09] | 14/14 |
| A+O* − A | +2.68 | [+2.22, +3.13] | 14/14 |
| A+Lx − A | -16.20 | [-17.92, -14.40] | 0/14 |

## Per class IoU

| class | A | A+L | A+Lx | A+O | A+O* | A+L β0.5 | A+L β2 |
|---|---|---|---|---|---|---|---|
| road | 73.70 | 73.00 | 67.08 | 74.68 | 74.70 | 73.31 | 72.48 |
| building | 84.84 | 87.69 | 31.73 | 88.57 | 88.58 | 88.54 | 86.79 |
| grass | 57.26 | 56.65 | 49.76 | 60.02 | 60.12 | 56.62 | 56.54 |
| tree | 37.62 | 23.78 | 18.82 | 45.13 | 45.23 | 25.48 | 23.27 |
| car | 76.84 | 78.19 | 75.60 | 78.83 | 78.84 | 77.29 | 41.47 |
| clutter | 16.96 | 13.64 | 7.02 | 15.83 | 15.81 | 15.09 | 12.13 |
