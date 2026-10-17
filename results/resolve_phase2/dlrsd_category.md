# Resolvability — dlrsd

2100 tiles · 21 scenes (^([a-z]+)) · methods: ClearCLIP, GEM, MaskCLIP, NACLIP, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 27.94 | 27.94 vs 27.94 ✅ (re-cached) | 0.478 | 4.706 | 97.04 |
| GEM | 28.85 | 28.85 vs 28.85 ✅ (re-cached) | 0.484 | 4.645 | 92.07 |
| MaskCLIP | 21.46 | 21.46 vs 21.46 ✅ (re-cached) | 0.291 | 3.049 | 109.58 |
| NACLIP | 27.72 | 27.72 vs 27.72 ✅ (re-cached) | 0.452 | 4.532 | 100.35 |
| SCLIP | 28.22 | 28.22 vs 28.22 ✅ (re-cached) | 0.475 | 4.808 | 102.31 |
| SegEarth-OV | 30.77 | 30.77 vs 30.77 ✅ (re-cached) | 0.468 | 5.101 | 118.76 |
| SegEarth-OV3 | 37.90 | 37.90 vs 37.90 ✅ | 0.662 | 5.302 | 64.18 |
| vanilla | 23.55 | 23.55 vs 23.55 ✅ (re-cached) | 0.459 | 4.416 | 92.59 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP → SCLIP | 6.76 | [6.23, 7.29] | [2.19, 11.34] | ✅ / ✅ | 6.46 | 876 |
| step | SCLIP → GEM | 0.63 | [0.45, 0.81] | [-0.36, 1.62] | ✅ / ⛔ | 1.40 | 41 |
| step | GEM → ClearCLIP | -0.91 | [-1.06, -0.76] | [-1.72, -0.10] | ✅ / ✅ | 1.14 | 27 |
| step | ClearCLIP → NACLIP | -0.22 | [-0.42, -0.03] | [-1.07, 0.63] | ✅ / ⛔ | 1.20 | 30 |
| step | NACLIP → SegEarth-OV | 3.05 | [2.77, 3.33] | [1.24, 4.85] | ✅ / ✅ | 2.55 | 136 |
| cross | SegEarth-OV → SegEarth-OV3 | 7.13 | [5.88, 8.38] | [0.60, 13.66] | ✅ / ✅ | 9.22 | 1785 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | SegEarth-OV | 7.13 | 0.994 |
| SegEarth-OV | GEM | 1.92 | 1.000 |
| GEM | SCLIP | 0.63 | 0.939 |
| SCLIP | ClearCLIP | 0.28 | 0.916 |
| ClearCLIP | NACLIP | 0.22 | 0.558 |
| NACLIP | vanilla | 4.17 | 1.000 |
| vanilla | MaskCLIP | 2.09 | 0.751 |
