# Resolvability — potsdam

2016 tiles · 14 scenes (^(\d+_\d+)_) · methods: ConInfer, ProC-SAM3, SegEarth-OV, SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ConInfer | 53.52 | 47.32 vs 47.32 ✅ | 0.472 | 1.409 | 8.92 |
| ProC-SAM3 | 66.62 | 58.83 vs 58.83 ✅ | 0.476 | 1.273 | 7.15 |
| SegEarth-OV | 53.63 | 47.13 vs 47.13 ✅ | 0.418 | 1.108 | 7.02 |
| SegEarth-OV3 | 66.05 | 57.87 vs 57.87 ✅ | 0.482 | 1.292 | 7.19 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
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
