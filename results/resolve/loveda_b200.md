# Resolvability — loveda

1669 tiles · 9 scenes (id // 200) · methods: ConInfer, ProC-SAM3, SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ConInfer | 39.06 | 36.99 vs 36.99 ✅ | 0.466 | 2.305 | 24.47 |
| ProC-SAM3 | 47.06 | 46.07 vs 46.07 ✅ | 0.563 | 2.059 | 13.39 |
| SegEarth-OV3 | 47.68 | 47.37 vs 47.37 ✅ | 0.514 | 2.081 | 16.38 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | SegEarth-OV3 → ProC-SAM3 | -0.63 | [-1.34, 0.08] | [-1.34, 0.08] | ⛔ / ⛔ | 0.99 | 9 |
| cross | ConInfer → SegEarth-OV3 | 8.62 | [7.56, 9.69] | [7.46, 9.78] | ✅ / ✅ | 1.61 | 23 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | ProC-SAM3 | 0.63 | 0.987 |
| ProC-SAM3 | ConInfer | 8.00 | 1.000 |
