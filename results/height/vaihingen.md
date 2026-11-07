## ⛔ G1 FAILED — heights misaligned or mis-scaled; nothing below may be read

- road median 1.38 m, must be below 1 m

# Height prior — kill test

17 source images, τ 0.1, catch-all `clutter`, cache stride 1, 94,897,010 labelled px scored in every arm (asserted).

## G1 — heights per GT class (must be physically sane before anything is read)

| class | px with height | median h (m) | p10 | p90 | frozen prior |
|---|---|---|---|---|---|
| road | 26,303,554 | 1.38 | 0.12 | 6.12 | [0.0, 0.5] |
| building | 24,956,973 | 9.12 | 4.62 | 14.88 | [2.5, 60.0] |
| grass | 20,646,139 | 3.12 | 0.62 | 7.88 | [0.0, 1.0] |
| tree | 21,244,127 | 8.12 | 3.12 | 16.12 | [2.0, 40.0] |
| car | 891,182 | 2.12 | 0.88 | 5.88 | [0.8, 2.5] |
| clutter | 855,035 | 2.38 | 0.62 | 5.62 | uniform |

## H0 — can height separate the confused pairs better than SAM 3's scores?

| pair | AUC height | AUC scores (log ratio) |
|---|---|---|
| road / building | 0.937 | 0.978 |
| road / grass | 0.662 | 0.966 |
| road / tree | 0.902 | 0.989 |
| road / car | 0.629 | 0.986 |
| building / grass | 0.882 | 0.986 |
| building / tree | 0.551 | 0.999 |
| building / car | 0.939 | 0.994 |
| grass / tree | 0.828 | 0.899 |
| grass / car | 0.569 | 0.996 |
| tree / car | 0.890 | 1.000 |

## The arms (full mIoU and catch-all-excluded)

| arm | mIoU | Δ vs A | excl. catch-all | Δ |
|---|---|---|---|---|
| A | 60.75 | +0.00 | 71.62 | +0.00 |
| A+L | 59.36 | -1.39 | 70.29 | -1.33 |
| A+Lx | 50.43 | -10.32 | 60.00 | -11.63 |
| A+O | 61.38 | +0.63 | 72.47 | +0.84 |
| A+O* | 61.56 | +0.82 | 72.67 | +1.05 |
| A+L β0.5 | 60.75 | +0.00 | 71.82 | +0.20 |
| A+L β2 | 55.64 | -5.10 | 66.02 | -5.60 |
| C | 63.01 | +2.26 | 74.43 | +2.80 |
| C+L | 60.79 | +0.04 | 72.53 | +0.91 |
| C+O | 62.98 | +2.23 | 74.54 | +2.91 |
| C+Lx | 48.85 | -11.90 | 58.27 | -13.35 |

⚠️ `A+O*` peeks at every tile's labels: a ceiling, never a result. `A+O` is fitted on the other folds' source images (labelled). `A+L` uses no labels. β rows are a sensitivity, not a selection.

## Paired bootstrap over source images (2000 draws)

| contrast | Δ mIoU | 95% CI | images improved |
|---|---|---|---|
| A+L − A | -1.39 | [-2.89, -0.01] | 6/17 |
| A+O − A | +0.63 | [-0.02, +1.35] | 13/17 |
| A+O* − A | +0.82 | [+0.20, +1.51] | 13/17 |
| A+Lx − A | -10.32 | [-11.98, -8.74] | 0/17 |
| C+L − C | -2.22 | [-3.86, -0.66] | 5/17 |
| C+O − C | -0.03 | [-0.70, +0.85] | 10/17 |
| C+Lx − C | -14.16 | [-16.83, -11.45] | 0/17 |

## Per class IoU

| class | A | A+L | A+Lx | A+O | A+O* | A+L β0.5 | A+L β2 | C | C+L | C+O | C+Lx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| road | 75.99 | 73.14 | 63.93 | 76.05 | 76.12 | 75.56 | 65.25 | 78.85 | 77.06 | 79.43 | 58.81 |
| building | 87.21 | 89.52 | 70.16 | 89.07 | 89.17 | 89.01 | 89.56 | 87.33 | 89.18 | 88.49 | 68.23 |
| grass | 52.09 | 43.80 | 31.09 | 52.39 | 52.91 | 49.85 | 38.47 | 58.11 | 50.86 | 59.23 | 36.26 |
| tree | 74.16 | 74.05 | 64.68 | 74.26 | 74.59 | 74.41 | 73.65 | 74.00 | 73.85 | 73.44 | 64.67 |
| car | 68.67 | 70.96 | 70.13 | 70.56 | 70.56 | 70.28 | 63.19 | 73.85 | 71.71 | 72.09 | 63.41 |
| clutter | 6.37 | 4.69 | 2.60 | 5.93 | 6.03 | 5.40 | 3.75 | 5.90 | 2.06 | 5.18 | 1.73 |
