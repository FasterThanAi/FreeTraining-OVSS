# Resolvability — loveda

1669 tiles · 17 scenes (id // 100) · methods: ConInfer, ProC-SAM3, SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ConInfer | 39.06 | 36.99 vs 36.99 ✅ | 0.466 | 1.629 | 12.22 |
| ProC-SAM3 | 47.06 | 46.07 vs 46.07 ✅ | 0.563 | 1.470 | 6.83 |
| SegEarth-OV3 | 47.68 | 47.37 vs 47.37 ✅ | 0.514 | 1.476 | 8.24 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | SegEarth-OV3 → ProC-SAM3 | -0.63 | [-1.34, 0.08] | [-1.30, 0.05] | ⛔ / ⛔ | 0.95 | 15 |
| cross | ConInfer → SegEarth-OV3 | 8.62 | [7.56, 9.69] | [7.57, 9.67] | ✅ / ✅ | 1.48 | 37 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | ProC-SAM3 | 0.63 | 0.983 |
| ProC-SAM3 | ConInfer | 8.00 | 1.000 |
