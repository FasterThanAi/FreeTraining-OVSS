# Resolvability — vaihingen

398 tiles · 17 scenes ((area\d+)(?=_)) · methods: SegEarth-OV3 · ⚠️ absent: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| SegEarth-OV3 | 71.62 | 60.75 vs 60.75 ✅ | 0.730 | 1.314 | 3.23 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
