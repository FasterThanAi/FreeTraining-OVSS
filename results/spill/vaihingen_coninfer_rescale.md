# ConInfer, vaihingen: published resize vs the tile kept at its own scale

207 tiles from 33 source images. Resize factor 0.875. Real-class mIoU; jackknife 95% intervals over source images. prereg/predict_coninfer_rescale.md.

| arm | published resize (448) | tile kept at its scale (rs) |
|---|---|---|
| a: tile alone | 32.24 | 32.24 (identical by G-a) |
| f: flat surround | 24.28 | 18.83 |
| c: real window | 35.76 | 24.53 |

| contrast | published resize | tile kept at its scale |
|---|---|---|
| c − a | +3.52 [+1.78, +5.26] | **-7.70 [-9.95, -5.46]** |
| f − a | -7.96 [-9.55, -6.36] | -13.41 [-14.69, -12.12] |
| c − f | — | +5.70 [+3.82, +7.58] |

rs − 448 on the same arm: c -11.23 [-14.06, -8.40], f -5.45 [-6.86, -4.04]

| class IoU | a | f 448 | f rs | c 448 | c rs |
|---|---|---|---|---|---|
| impervious surface | 28.52 | 0.53 | 3.17 | 31.58 | 28.68 |
| building | 50.62 | 48.48 | 21.25 | 60.26 | 23.79 |
| low vegetation | 13.27 | 12.88 | 11.98 | 16.13 | 9.96 |
| tree | 58.75 | 54.65 | 56.97 | 58.86 | 59.19 |
| car | 10.02 | 4.85 | 0.80 | 11.98 | 1.06 |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | 0.0e+00 | ✅ |
| **G-a** | arm a identical to the recorded run, every tile | 0 tiles differ | ✅ |
| **G-t** | the same tiles in both runs | identical | ✅ |
| **Q1** | c_rs − a > 0 with CI > 0 | -7.70 [-9.95, -5.46] | ⛔ |
| **Q3** | f_rs − f_448 > 0 with CI > 0 | -5.45 [-6.86, -4.04] | ⛔ |
| **Q4** | f_rs − a ≥ −2.0 (point) | -13.41 [-14.69, -12.12] | ⛔ |

## Branch (fixed in advance)

⛔ Q1 fails: on vaihingen ConInfer's recorded context gain owed to the coarser view; the claim narrows. ⛔ Q3 fails: resolution is not ConInfer's flat-surround cost.
