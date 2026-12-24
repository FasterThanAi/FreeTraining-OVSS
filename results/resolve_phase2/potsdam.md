# Resolvability — potsdam

2016 tiles · 14 scenes (^(\d+_\d+)_) · methods: ClearCLIP, ConInfer, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, ProC-SAM3, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 47.76 | 40.88 vs 40.88 ✅ (re-cached) | 0.422 | 1.077 | 6.50 |
| ConInfer | 53.52 | 47.32 vs 47.32 ✅ | 0.472 | 1.409 | 8.92 |
| GEM-pub | 42.67 | 36.52 vs 36.52 ✅ (re-cached) | 0.458 | 1.265 | 7.63 |
| GEM | 47.68 | 40.88 vs 40.88 ✅ (re-cached) | 0.425 | 1.054 | 6.15 |
| MaskCLIP-pub | 36.66 | 31.70 vs 31.70 ✅ (re-cached) | 0.339 | 0.793 | 5.49 |
| MaskCLIP | 40.25 | 34.89 vs 34.89 ✅ (re-cached) | 0.336 | 0.829 | 6.09 |
| NACLIP | 46.75 | 40.50 vs 40.50 ✅ (re-cached) | 0.411 | 0.958 | 5.42 |
| ProC-SAM3 | 66.62 | 58.83 vs 58.83 ✅ | 0.476 | 1.273 | 7.15 |
| SCLIP-pub | 43.19 | 36.64 vs 36.64 ✅ (re-cached) | 0.421 | 1.028 | 5.95 |
| SCLIP | 49.00 | 42.08 vs 42.08 ✅ (re-cached) | 0.415 | 1.007 | 5.90 |
| SegEarth-OV | 53.63 | 47.13 vs 47.13 ✅ | 0.418 | 1.108 | 7.02 |
| SegEarth-OV3 | 66.05 | 57.87 vs 57.87 ✅ | 0.482 | 1.292 | 7.19 |
| vanilla-pub | 16.59 | 14.53 vs 14.53 ✅ (re-cached) | 0.224 | 0.614 | 7.51 |
| vanilla | 38.61 | 32.78 vs 32.78 ✅ (re-cached) | 0.394 | 1.072 | 7.41 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 6.53 | [6.07, 6.98] | [5.24, 7.81] | ✅ / ✅ | 1.80 | 46 |
| step | SCLIP-pub → GEM-pub | -0.52 | [-0.94, -0.11] | [-1.39, 0.35] | ✅ / ⛔ | 1.22 | 21 |
| step | GEM-pub → ClearCLIP | 5.09 | [4.74, 5.43] | [4.22, 5.96] | ✅ / ✅ | 1.22 | 21 |
| step | ClearCLIP → NACLIP | -1.01 | [-1.21, -0.81] | [-1.55, -0.46] | ✅ / ✅ | 0.76 | 8 |
| step | NACLIP → SegEarth-OV | 6.88 | [6.62, 7.15] | [6.28, 7.48] | ✅ / ✅ | 0.85 | 10 |
| step | SegEarth-OV → ConInfer | -0.11 | [-0.79, 0.57] | [-1.96, 1.73] | ⛔ / ⛔ | 2.59 | 94 |
| step | SegEarth-OV3 → ProC-SAM3 | 0.57 | [0.21, 0.92] | [-0.04, 1.17] | ✅ / ⛔ | 0.85 | 10 |
| cross | SegEarth-OV → SegEarth-OV3 | 12.42 | [11.63, 13.22] | [10.46, 14.39] | ✅ / ✅ | 2.76 | 106 |
| cross | ConInfer → SegEarth-OV3 | 12.53 | [11.61, 13.45] | [10.93, 14.14] | ✅ / ✅ | 2.26 | 71 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| ProC-SAM3 | SegEarth-OV3 | 0.57 | 0.985 |
| SegEarth-OV3 | SegEarth-OV | 12.42 | 1.000 |
| SegEarth-OV | ConInfer | 0.11 | 0.524 |
| ConInfer | SCLIP | 4.52 | 1.000 |
| SCLIP | ClearCLIP | 1.24 | 1.000 |
| ClearCLIP | GEM | 0.08 | 0.766 |
| GEM | NACLIP | 0.93 | 1.000 |
| NACLIP | SCLIP-pub | 3.56 | 1.000 |
| SCLIP-pub | GEM-pub | 0.52 | 0.914 |
| GEM-pub | MaskCLIP | 2.42 | 1.000 |
| MaskCLIP | vanilla | 1.64 | 0.984 |
| vanilla | MaskCLIP-pub | 1.95 | 0.985 |
| MaskCLIP-pub | vanilla-pub | 20.08 | 1.000 |
