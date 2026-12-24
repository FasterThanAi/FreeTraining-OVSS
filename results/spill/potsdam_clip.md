# Context spillover — SAM 3 against a CLIP pipeline (SegEarth-OV), same tiles and surrounds

154 tiles from 14 source images. Each pipeline uses its published config and vocabulary; class indices match the ground truth.

| class | SAM 3 S_k | CLIP S_k | SAM 3 − CLIP | SAM 3 inner | CLIP inner |
|---|---|---|---|---|---|
| road | +2.15 [-0.54, +4.83] | +0.56 [-0.49, +1.61] | +1.59 [-1.04, +4.21] | +1.77 [-1.39, +4.93] | -0.05 [-1.32, +1.23] |
| building | +3.54 [+1.70, +5.39] | -0.19 [-0.69, +0.32] | +3.73 [+1.86, +5.61] | +3.22 [+1.36, +5.07] | -0.48 [-1.19, +0.24] |
| low vegetation | +7.51 [+5.63, +9.40] | +0.12 [-0.25, +0.48] | +7.40 [+5.53, +9.27] | +6.58 [+4.15, +9.02] | -0.02 [-0.57, +0.52] |
| tree | +0.17 [-0.00, +0.34] | -0.27 [-0.75, +0.21] | +0.44 [+0.07, +0.81] | +0.06 [-0.08, +0.21] | -0.28 [-0.92, +0.37] |
| car | +0.04 [-0.04, +0.13] | -0.18 [-0.51, +0.14] | +0.23 [-0.12, +0.57] | -0.02 [-0.06, +0.03] | -0.24 [-0.76, +0.28] |

| real-class mIoU | tile alone (a) | flat surround (f) | real window (c) | c − f | f − a |
|---|---|---|---|---|---|
| SAM 3 | 68.31 | 66.83 | 72.80 | +5.97 [+3.53, +8.41] | -1.48 [-2.69, -0.28] |
| CLIP | 53.31 | 52.79 | 57.84 | +5.04 [+2.79, +7.29] | -0.51 [-2.59, +1.57] |
| SAM 3 − CLIP | | | | +0.93 [-1.50, +3.35] | |

| | prediction | measured | |
|---|---|---|---|
| **G** | both pipelines: own-rule recombination reproduces the prediction (≤ 0.0001) | SAM 3 0.0e+00, CLIP 0.0e+00 | ✅ |
| **G3** | identical labels on every tile for both pipelines | 0 tiles differ | ✅ |
| **C1** | low vegetation AND building: CLIP S_k < half of SAM 3's, and paired CI of (SAM 3 − CLIP) > 0 | low vegetation +7.51 vs +0.12 [diff CI +5.53, +9.27]; building +3.54 vs -0.19 [+1.86, +5.61] | ✅ |
| **C2** | context content gain (c − f): CLIP < half of SAM 3's, SAM 3 ≥ +2.0, paired CI > 0 | SAM 3 +5.97, CLIP +5.04 [diff CI -1.50, +3.35] | ⛔ |
| **C3** | CLIP spills the other way on average (mean S_k over the 5 classes ≤ 0) | +0.01 | ⛔ |

## Branch (fixed in advance)

⚠️ C1 holds, C2 does not: CLIP also gains from real context but does not spill. The gain is generic; the hazard is SAM 3's.

## Descriptive, NOT pre-registered: where the context gain lands

Inner = the tile's central region, ≥ 128 px from its edge; border = the rest of the tile. Real-class mIoU.

| pipeline, region | a | f | c | c − f | c − a |
|---|---|---|---|---|---|
| SAM 3, inner | 68.66 | 68.53 | 73.58 | +5.05 [+2.48, +7.61] | +4.92 [+2.31, +7.52] |
| SAM 3, border | 68.16 | 66.27 | 72.51 | +6.24 [+3.34, +9.15] | +4.36 [+1.77, +6.94] |
| CLIP, inner | 53.95 | 53.61 | 58.13 | +4.53 [+1.39, +7.66] | +4.19 [+1.89, +6.48] |
| CLIP, border | 53.08 | 52.49 | 57.73 | +5.24 [+3.11, +7.38] | +4.65 [+2.81, +6.49] |

| class | SAM 3 IoU a → c | Δ | CLIP IoU a → c | Δ |
|---|---|---|---|---|
| road | 74.44 → 75.74 | +1.30 | 57.88 → 63.60 | +5.72 |
| building | 83.25 → 88.49 | +5.24 | 55.10 → 68.39 | +13.29 |
| low vegetation | 64.16 → 68.42 | +4.26 | 58.19 → 59.02 | +0.83 |
| tree | 39.58 → 48.07 | +8.49 | 43.73 → 52.45 | +8.72 |
| car | 80.10 → 83.25 | +3.15 | 51.63 → 45.71 | -5.92 |
