# Resolvability — dlrsd

2100 tiles · 2100 scenes (per tile) · methods: ClearCLIP, GEM, MaskCLIP, NACLIP, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 27.94 | 27.94 vs 27.94 ✅ (re-cached) | 0.478 | 0.478 | 1.00 |
| GEM | 28.85 | 28.85 vs 28.85 ✅ (re-cached) | 0.484 | 0.484 | 1.00 |
| MaskCLIP | 21.46 | 21.46 vs 21.46 ✅ (re-cached) | 0.291 | 0.291 | 1.00 |
| NACLIP | 27.72 | 27.72 vs 27.72 ✅ (re-cached) | 0.452 | 0.452 | 1.00 |
| SCLIP | 28.22 | 28.22 vs 28.22 ✅ (re-cached) | 0.475 | 0.475 | 1.00 |
| SegEarth-OV | 30.77 | 30.77 vs 30.77 ✅ (re-cached) | 0.468 | 0.468 | 1.00 |
| SegEarth-OV3 | 37.90 | 37.90 vs 37.90 ✅ | 0.662 | 0.662 | 1.00 |
| vanilla | 23.55 | 23.55 vs 23.55 ✅ (re-cached) | 0.459 | 0.459 | 1.00 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP → SCLIP | 6.76 | [6.23, 7.29] | [6.23, 7.29] | ✅ / ✅ | 0.76 | 1201 |
| step | SCLIP → GEM | 0.63 | [0.45, 0.81] | [0.45, 0.81] | ✅ / ✅ | 0.25 | 136 |
| step | GEM → ClearCLIP | -0.91 | [-1.06, -0.76] | [-1.06, -0.76] | ✅ / ✅ | 0.21 | 95 |
| step | ClearCLIP → NACLIP | -0.22 | [-0.42, -0.03] | [-0.42, -0.03] | ✅ / ✅ | 0.28 | 162 |
| step | NACLIP → SegEarth-OV | 3.05 | [2.77, 3.33] | [2.77, 3.33] | ✅ / ✅ | 0.40 | 336 |
| cross | SegEarth-OV → SegEarth-OV3 | 7.13 | [5.88, 8.38] | [5.88, 8.38] | ✅ / ✅ | 1.79 | 6694 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | SegEarth-OV | 7.13 | 1.000 |
| SegEarth-OV | GEM | 1.92 | 1.000 |
| GEM | SCLIP | 0.63 | 1.000 |
| SCLIP | ClearCLIP | 0.28 | 1.000 |
| ClearCLIP | NACLIP | 0.22 | 0.987 |
| NACLIP | vanilla | 4.17 | 1.000 |
| vanilla | MaskCLIP | 2.09 | 1.000 |
