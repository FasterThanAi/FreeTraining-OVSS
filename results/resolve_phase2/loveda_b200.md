# Resolvability — loveda

1669 tiles · 9 scenes (id // 200) · methods: ClearCLIP, ConInfer, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, ProC-SAM3, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 34.17 | 31.51 vs 31.51 ✅ (re-cached) | 0.375 | 1.408 | 14.10 |
| ConInfer | 39.06 | 36.99 vs 36.99 ✅ | 0.466 | 2.305 | 24.47 |
| GEM-pub | 33.87 | 31.63 vs 31.63 ✅ (re-cached) | 0.368 | 1.272 | 11.92 |
| GEM | 34.96 | 32.17 vs 32.17 ✅ (re-cached) | 0.372 | 1.536 | 17.03 |
| MaskCLIP-pub | 26.77 | 27.74 vs 27.74 ✅ (re-cached) | 0.257 | 1.070 | 17.37 |
| MaskCLIP | 28.60 | 28.34 vs 28.34 ✅ (re-cached) | 0.286 | 1.382 | 23.40 |
| NACLIP | 33.76 | 31.36 vs 31.36 ✅ (re-cached) | 0.358 | 1.387 | 14.99 |
| ProC-SAM3 | 47.06 | 46.07 vs 46.07 ✅ | 0.563 | 2.059 | 13.39 |
| SCLIP-pub | 31.62 | 30.40 vs 30.40 ✅ (re-cached) | 0.358 | 1.044 | 8.50 |
| SCLIP | 34.68 | 31.69 vs 31.69 ✅ (re-cached) | 0.371 | 1.403 | 14.30 |
| SegEarth-OV | 38.12 | 36.92 vs 36.92 ✅ (re-cached) | 0.388 | 1.251 | 10.39 |
| SegEarth-OV3 | 47.68 | 47.37 vs 47.37 ✅ | 0.514 | 2.081 | 16.38 |
| vanilla-pub | 9.93 | 12.38 vs 12.38 ✅ (re-cached) | 0.256 | 0.439 | 2.94 |
| vanilla | 27.63 | 25.79 vs 25.79 ✅ (re-cached) | 0.379 | 1.002 | 6.98 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 4.86 | [4.45, 5.27] | [4.39, 5.33] | ✅ / ✅ | 0.65 | 4 |
| step | SCLIP-pub → GEM-pub | 2.24 | [1.84, 2.65] | [1.36, 3.13] | ✅ / ✅ | 1.22 | 13 |
| step | GEM-pub → ClearCLIP | 0.30 | [-0.00, 0.60] | [-0.21, 0.80] | ⛔ / ⛔ | 0.70 | 4 |
| step | ClearCLIP → NACLIP | -0.40 | [-0.61, -0.20] | [-0.66, -0.15] | ✅ / ✅ | 0.35 | 1 |
| step | NACLIP → SegEarth-OV | 4.36 | [4.12, 4.60] | [3.85, 4.86] | ✅ / ✅ | 0.70 | 4 |
| step | SegEarth-OV → ConInfer | 0.94 | [0.15, 1.72] | [-1.77, 3.65] | ✅ / ⛔ | 3.75 | 127 |
| step | SegEarth-OV3 → ProC-SAM3 | -0.63 | [-1.34, 0.08] | [-1.34, 0.08] | ⛔ / ⛔ | 0.99 | 9 |
| cross | SegEarth-OV → SegEarth-OV3 | 9.56 | [8.72, 10.40] | [7.35, 11.77] | ✅ / ✅ | 3.07 | 85 |
| cross | ConInfer → SegEarth-OV3 | 8.62 | [7.56, 9.69] | [7.46, 9.78] | ✅ / ✅ | 1.61 | 23 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | ProC-SAM3 | 0.63 | 0.987 |
| ProC-SAM3 | ConInfer | 8.00 | 1.000 |
| ConInfer | SegEarth-OV | 0.94 | 0.807 |
| SegEarth-OV | GEM | 3.16 | 1.000 |
| GEM | SCLIP | 0.28 | 0.995 |
| SCLIP | ClearCLIP | 0.51 | 1.000 |
| ClearCLIP | GEM-pub | 0.30 | 0.946 |
| GEM-pub | NACLIP | 0.11 | 0.691 |
| NACLIP | SCLIP-pub | 2.14 | 1.000 |
| SCLIP-pub | MaskCLIP | 3.03 | 1.000 |
| MaskCLIP | vanilla | 0.97 | 0.994 |
| vanilla | MaskCLIP-pub | 0.86 | 1.000 |
| MaskCLIP-pub | vanilla-pub | 16.84 | 1.000 |
