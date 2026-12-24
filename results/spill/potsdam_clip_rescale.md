# SegEarth-OV, potsdam: published resize vs the tile kept at its own scale

154 tiles from 14 source images. Resize factor 0.875. Real-class mIoU; jackknife 95% intervals over source images. prereg/predict_clip_rescale.md.

| arm | published resize (448) | tile kept at its scale (rs) |
|---|---|---|
| a: tile alone | 53.31 | 53.31 (identical by G-a) |
| f: flat surround | 52.79 | 51.87 |
| c: real window | 57.84 | 55.07 |

| contrast | published resize | tile kept at its scale |
|---|---|---|
| c − a | +4.53 [+2.67, +6.38] | **+1.76 [+0.98, +2.54]** |
| f − a | -0.51 [-2.59, +1.57] | -1.44 [-2.04, -0.84] |
| c − f | — | +3.20 [+2.45, +3.94] |

rs − 448 on the same arm: c -2.77 [-4.70, -0.84], f -0.93 [-3.02, +1.17]

| class IoU | a | f 448 | f rs | c 448 | c rs |
|---|---|---|---|---|---|
| road | 57.88 | 60.16 | 57.86 | 63.60 | 59.71 |
| building | 55.10 | 63.75 | 53.46 | 68.39 | 56.45 |
| low vegetation | 58.19 | 56.27 | 56.78 | 59.02 | 59.94 |
| tree | 43.73 | 47.56 | 42.30 | 52.45 | 44.95 |
| car | 51.63 | 36.23 | 48.94 | 45.71 | 54.28 |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | 0.0e+00 | ✅ |
| **G-a** | arm a identical to the recorded run, every tile | 0 tiles differ | ✅ |
| **G-t** | the same tiles in both runs | identical | ✅ |
| **R4** | c_rs − a > 0 with CI > 0 | +1.76 [+0.98, +2.54] | ✅ |
| **R5** | IoU car: c_rs > c_448 (point) | 54.28 vs 45.71 | ✅ |

## Branch (fixed in advance)

R4 ✅: the Potsdam gain holds at matched resolution.
