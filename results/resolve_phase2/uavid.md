# Resolvability — uavid

70 tiles · 7 scenes (([a-z]+[0-9]+)(?=[-_][0-9]+$)) · methods: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 33.13 | 29.60 vs 29.60 ✅ (re-cached) | 0.790 | 1.869 | 5.60 |
| GEM-pub | 29.92 | 26.28 vs 26.28 ✅ (re-cached) | 0.848 | 2.209 | 6.79 |
| GEM | 34.38 | 31.12 vs 31.12 ✅ (re-cached) | 0.769 | 1.961 | 6.50 |
| MaskCLIP-pub | 23.69 | 22.63 vs 22.63 ✅ (re-cached) | 0.419 | 0.633 | 2.28 |
| MaskCLIP | 30.06 | 28.18 vs 28.18 ✅ (re-cached) | 0.424 | 0.828 | 3.81 |
| NACLIP | 33.79 | 31.01 vs 31.01 ✅ (re-cached) | 0.686 | 1.747 | 6.49 |
| SCLIP-pub | 27.67 | 25.29 vs 25.29 ✅ (re-cached) | 0.829 | 2.178 | 6.90 |
| SCLIP | 34.72 | 31.07 vs 31.07 ✅ (re-cached) | 0.767 | 1.954 | 6.49 |
| SegEarth-OV | 38.39 | 35.41 vs 35.41 ✅ (re-cached) | 0.778 | 1.935 | 6.19 |
| SegEarth-OV3 | 57.15 | 56.87 vs 56.87 ✅ | 1.011 | 2.676 | 7.00 |
| vanilla-pub | 2.82 | 4.43 vs 4.43 ✅ (re-cached) | 0.211 | 0.487 | 5.33 |
| vanilla | 19.44 | 17.30 vs 17.30 ✅ (re-cached) | 1.095 | 1.972 | 3.24 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 3.99 | [2.68, 5.29] | [-0.47, 8.45] | ✅ / ⛔ | 6.11 | 261 |
| step | SCLIP-pub → GEM-pub | 2.25 | [1.24, 3.25] | [-0.77, 5.26] | ✅ / ⛔ | 4.13 | 120 |
| step | GEM-pub → ClearCLIP | 3.22 | [2.35, 4.08] | [0.38, 6.05] | ✅ / ✅ | 3.88 | 105 |
| step | ClearCLIP → NACLIP | 0.65 | [0.16, 1.14] | [-0.64, 1.94] | ✅ / ⛔ | 1.77 | 22 |
| step | NACLIP → SegEarth-OV | 4.60 | [3.97, 5.24] | [2.74, 6.47] | ✅ / ✅ | 2.56 | 46 |
| cross | SegEarth-OV → SegEarth-OV3 | 18.76 | [17.09, 20.43] | [14.76, 22.76] | ✅ / ✅ | 5.48 | 210 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | SegEarth-OV | 18.76 | 1.000 |
| SegEarth-OV | SCLIP | 3.67 | 1.000 |
| SCLIP | GEM | 0.34 | 0.975 |
| GEM | NACLIP | 0.59 | 0.802 |
| NACLIP | ClearCLIP | 0.65 | 0.943 |
| ClearCLIP | MaskCLIP | 3.07 | 0.973 |
| MaskCLIP | GEM-pub | 0.15 | 0.583 |
| GEM-pub | SCLIP-pub | 2.25 | 0.993 |
| SCLIP-pub | MaskCLIP-pub | 3.99 | 0.975 |
| MaskCLIP-pub | vanilla | 4.25 | 0.999 |
| vanilla | vanilla-pub | 16.62 | 1.000 |
