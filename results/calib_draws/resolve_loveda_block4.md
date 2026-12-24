# Resolvability — loveda

1669 tiles · 175 scenes (map /home/priyanshu/FreeTraining-OVSS/results/loveda_blocks/scene_map_block4.json) · methods: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, ProC-SAM3, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla · ⚠️ absent: ConInfer

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 34.17 | 31.51 vs 31.51 ✅ (re-cached) | 0.375 | 0.757 | 4.08 |
| GEM-pub | 33.87 | 31.63 vs 31.63 ✅ (re-cached) | 0.368 | 0.736 | 3.99 |
| GEM | 34.96 | 32.17 vs 32.17 ✅ (re-cached) | 0.372 | 0.762 | 4.19 |
| MaskCLIP-pub | 26.77 | 27.74 vs 27.74 ✅ (re-cached) | 0.257 | 0.527 | 4.22 |
| MaskCLIP | 28.60 | 28.34 vs 28.34 ✅ (re-cached) | 0.286 | 0.669 | 5.49 |
| NACLIP | 33.76 | 31.36 vs 31.36 ✅ (re-cached) | 0.358 | 0.754 | 4.43 |
| ProC-SAM3 | 47.06 | 46.07 vs 46.07 ✅ | 0.563 | 1.202 | 4.56 |
| SCLIP-pub | 31.62 | 30.40 vs 30.40 ✅ (re-cached) | 0.358 | 0.644 | 3.24 |
| SCLIP | 34.68 | 31.69 vs 31.69 ✅ (re-cached) | 0.371 | 0.748 | 4.06 |
| SegEarth-OV | 38.12 | 36.92 vs 36.92 ✅ (re-cached) | 0.388 | 0.784 | 4.08 |
| SegEarth-OV3 | 47.68 | 47.37 vs 47.37 ✅ | 0.514 | 1.106 | 4.62 |
| vanilla-pub | 9.93 | 12.38 vs 12.38 ✅ (re-cached) | 0.256 | 0.435 | 2.88 |
| vanilla | 27.63 | 25.79 vs 25.79 ✅ (re-cached) | 0.379 | 0.698 | 3.39 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 4.86 | [4.45, 5.27] | [4.17, 5.54] | ✅ / ✅ | 0.98 | 167 |
| step | SCLIP-pub → GEM-pub | 2.24 | [1.84, 2.65] | [1.56, 2.93] | ✅ / ✅ | 0.98 | 168 |
| step | GEM-pub → ClearCLIP | 0.30 | [-0.00, 0.60] | [-0.22, 0.82] | ⛔ / ⛔ | 0.75 | 97 |
| step | ClearCLIP → NACLIP | -0.40 | [-0.61, -0.20] | [-0.77, -0.04] | ✅ / ✅ | 0.52 | 48 |
| step | NACLIP → SegEarth-OV | 4.36 | [4.12, 4.60] | [3.93, 4.78] | ✅ / ✅ | 0.61 | 65 |
| step | SegEarth-OV3 → ProC-SAM3 | -0.63 | [-1.34, 0.08] | [-1.71, 0.46] | ⛔ / ⛔ | 1.55 | 418 |
| cross | SegEarth-OV → SegEarth-OV3 | 9.56 | [8.72, 10.40] | [8.21, 10.92] | ✅ / ✅ | 1.94 | 656 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | ProC-SAM3 | 0.63 | 0.881 |
| ProC-SAM3 | SegEarth-OV | 8.93 | 1.000 |
| SegEarth-OV | GEM | 3.16 | 1.000 |
| GEM | SCLIP | 0.28 | 0.999 |
| SCLIP | ClearCLIP | 0.51 | 1.000 |
| ClearCLIP | GEM-pub | 0.30 | 0.879 |
| GEM-pub | NACLIP | 0.11 | 0.616 |
| NACLIP | SCLIP-pub | 2.14 | 1.000 |
| SCLIP-pub | MaskCLIP | 3.03 | 1.000 |
| MaskCLIP | vanilla | 0.97 | 0.932 |
| vanilla | MaskCLIP-pub | 0.86 | 0.911 |
| MaskCLIP-pub | vanilla-pub | 16.84 | 1.000 |
