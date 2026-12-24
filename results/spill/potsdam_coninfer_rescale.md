# ConInfer, potsdam: published resize vs the tile kept at its own scale

154 tiles from 14 source images. Resize factor 0.875. Real-class mIoU; jackknife 95% intervals over source images. prereg/predict_coninfer_rescale.md.

| arm | published resize (448) | tile kept at its scale (rs) |
|---|---|---|
| a: tile alone | 46.67 | 46.67 (identical by G-a) |
| f: flat surround | 43.60 | 29.69 |
| c: real window | 51.98 | 41.77 |

| contrast | published resize | tile kept at its scale |
|---|---|---|
| c − a | +5.31 [+2.53, +8.10] | **-4.90 [-8.80, -1.00]** |
| f − a | -3.07 [-6.82, +0.68] | -16.98 [-21.61, -12.34] |
| c − f | — | +12.07 [+9.93, +14.22] |

rs − 448 on the same arm: c -10.22 [-14.31, -6.12], f -13.91 [-17.67, -10.15]

| class IoU | a | f 448 | f rs | c 448 | c rs |
|---|---|---|---|---|---|
| road | 57.38 | 55.16 | 49.19 | 60.48 | 59.09 |
| building | 45.08 | 53.64 | 34.05 | 56.69 | 39.10 |
| low vegetation | 52.55 | 42.97 | 33.13 | 57.32 | 49.71 |
| tree | 38.73 | 39.73 | 23.14 | 51.00 | 34.54 |
| car | 39.62 | 26.52 | 8.96 | 34.42 | 26.39 |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | 0.0e+00 | ✅ |
| **G-a** | arm a identical to the recorded run, every tile | 0 tiles differ | ✅ |
| **G-t** | the same tiles in both runs | identical | ✅ |
| **Q2** | c_rs − a > 0 with CI > 0 | -4.90 [-8.80, -1.00] | ⛔ |

## Branch (fixed in advance)

⛔ Q2 fails: on potsdam ConInfer's recorded context gain owed to the coarser view; the claim narrows.
