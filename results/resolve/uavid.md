# Resolvability — uavid

70 tiles · 7 scenes (([a-z]+[0-9]+)(?=[-_][0-9]+$)) · methods: SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| SegEarth-OV3 | 57.15 | 56.87 vs 56.87 ✅ | 1.011 | 2.676 | 7.00 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
