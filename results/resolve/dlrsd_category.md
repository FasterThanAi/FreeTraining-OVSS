# Resolvability — dlrsd

2100 tiles · 21 scenes (^([a-z]+)) · methods: SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM, MaskCLIP, NACLIP, SCLIP, SegEarth-OV, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| SegEarth-OV3 | 37.90 | 37.90 vs 37.90 ✅ | 0.662 | 5.302 | 64.18 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
