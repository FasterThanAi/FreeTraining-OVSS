# SegEarth-OV, vaihingen: published resize vs the tile kept at its own scale

207 tiles from 33 source images. Resize factor 0.875. Real-class mIoU; jackknife 95% intervals over source images. prereg/predict_clip_rescale.md.

| arm | published resize (448) | tile kept at its scale (rs) |
|---|---|---|
| a: tile alone | 33.03 | 33.03 (identical by G-a) |
| f: flat surround | 28.06 | 32.35 |
| c: real window | 29.46 | 33.64 |

| contrast | published resize | tile kept at its scale |
|---|---|---|
| c − a | -3.57 [-4.33, -2.81] | **+0.61 [+0.22, +1.00]** |
| f − a | -4.96 [-5.54, -4.39] | -0.68 [-1.00, -0.35] |
| c − f | — | +1.29 [+0.79, +1.78] |

rs − 448 on the same arm: c +4.18 [+3.53, +4.83], f +4.29 [+3.67, +4.91]

| class IoU | a | f 448 | f rs | c 448 | c rs |
|---|---|---|---|---|---|
| impervious surface | 19.98 | 7.84 | 17.40 | 14.36 | 19.87 |
| building | 56.00 | 55.14 | 56.65 | 56.98 | 56.96 |
| low vegetation | 20.21 | 13.66 | 19.88 | 11.84 | 20.92 |
| tree | 59.55 | 57.12 | 59.98 | 55.77 | 60.60 |
| car | 9.41 | 6.55 | 7.86 | 8.34 | 9.85 |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | 0.0e+00 | ✅ |
| **G-a** | arm a identical to the recorded run, every tile | 0 tiles differ | ✅ |
| **G-t** | the same tiles in both runs | identical | ✅ |
| **R1** | c_rs − a > 0 with CI > 0 | +0.61 [+0.22, +1.00] | ✅ |
| **R2** | c_rs − c_448 > 0 with CI > 0 | +4.18 [+3.53, +4.83] | ✅ |
| **R3** | f_rs − a ≥ −1.0 (point) | -0.68 [-1.00, -0.35] | ✅ |

## Branch (fixed in advance)

⭐ R1 ✅ R3 ✅: Vaihingen's loss was the window protocol halving SegEarth-OV's resolution, not context. At matched resolution the real neighbourhood helps (VF1 itself stays ⛔ as scored).
