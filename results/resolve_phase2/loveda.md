# Resolvability — loveda

1669 tiles · 17 scenes (id // 100) · methods: ClearCLIP, ConInfer, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, ProC-SAM3, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 34.17 | 31.51 vs 31.51 ✅ (re-cached) | 0.375 | 0.994 | 7.03 |
| ConInfer | 39.06 | 36.99 vs 36.99 ✅ | 0.466 | 1.629 | 12.22 |
| GEM-pub | 33.87 | 31.63 vs 31.63 ✅ (re-cached) | 0.368 | 0.932 | 6.39 |
| GEM | 34.96 | 32.17 vs 32.17 ✅ (re-cached) | 0.372 | 1.088 | 8.55 |
| MaskCLIP-pub | 26.77 | 27.74 vs 27.74 ✅ (re-cached) | 0.257 | 0.768 | 8.96 |
| MaskCLIP | 28.60 | 28.34 vs 28.34 ✅ (re-cached) | 0.286 | 1.004 | 12.34 |
| NACLIP | 33.76 | 31.36 vs 31.36 ✅ (re-cached) | 0.358 | 0.987 | 7.59 |
| ProC-SAM3 | 47.06 | 46.07 vs 46.07 ✅ | 0.563 | 1.470 | 6.83 |
| SCLIP-pub | 31.62 | 30.40 vs 30.40 ✅ (re-cached) | 0.358 | 0.738 | 4.25 |
| SCLIP | 34.68 | 31.69 vs 31.69 ✅ (re-cached) | 0.371 | 0.995 | 7.20 |
| SegEarth-OV | 38.12 | 36.92 vs 36.92 ✅ (re-cached) | 0.388 | 0.896 | 5.33 |
| SegEarth-OV3 | 47.68 | 47.37 vs 47.37 ✅ | 0.514 | 1.476 | 8.24 |
| vanilla-pub | 9.93 | 12.38 vs 12.38 ✅ (re-cached) | 0.256 | 0.316 | 1.52 |
| vanilla | 27.63 | 25.79 vs 25.79 ✅ (re-cached) | 0.379 | 0.730 | 3.71 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 4.86 | [4.45, 5.27] | [4.40, 5.31] | ✅ / ✅ | 0.64 | 7 |
| step | SCLIP-pub → GEM-pub | 2.24 | [1.84, 2.65] | [1.49, 2.99] | ✅ / ✅ | 1.06 | 19 |
| step | GEM-pub → ClearCLIP | 0.30 | [-0.00, 0.60] | [-0.14, 0.74] | ⛔ / ⛔ | 0.61 | 6 |
| step | ClearCLIP → NACLIP | -0.40 | [-0.61, -0.20] | [-0.66, -0.15] | ✅ / ✅ | 0.37 | 2 |
| step | NACLIP → SegEarth-OV | 4.36 | [4.12, 4.60] | [3.98, 4.74] | ✅ / ✅ | 0.53 | 5 |
| step | SegEarth-OV → ConInfer | 0.94 | [0.15, 1.72] | [-0.84, 2.72] | ✅ / ⛔ | 2.50 | 106 |
| step | SegEarth-OV3 → ProC-SAM3 | -0.63 | [-1.34, 0.08] | [-1.30, 0.05] | ⛔ / ⛔ | 0.95 | 15 |
| cross | SegEarth-OV → SegEarth-OV3 | 9.56 | [8.72, 10.40] | [7.95, 11.18] | ✅ / ✅ | 2.27 | 88 |
| cross | ConInfer → SegEarth-OV3 | 8.62 | [7.56, 9.69] | [7.57, 9.67] | ✅ / ✅ | 1.48 | 37 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | ProC-SAM3 | 0.63 | 0.983 |
| ProC-SAM3 | ConInfer | 8.00 | 1.000 |
| ConInfer | SegEarth-OV | 0.94 | 0.886 |
| SegEarth-OV | GEM | 3.16 | 1.000 |
| GEM | SCLIP | 0.28 | 0.998 |
| SCLIP | ClearCLIP | 0.51 | 1.000 |
| ClearCLIP | GEM-pub | 0.30 | 0.935 |
| GEM-pub | NACLIP | 0.11 | 0.685 |
| NACLIP | SCLIP-pub | 2.14 | 1.000 |
| SCLIP-pub | MaskCLIP | 3.03 | 1.000 |
| MaskCLIP | vanilla | 0.97 | 0.986 |
| vanilla | MaskCLIP-pub | 0.86 | 0.999 |
| MaskCLIP-pub | vanilla-pub | 16.84 | 1.000 |
