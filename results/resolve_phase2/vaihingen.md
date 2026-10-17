# Resolvability — vaihingen

398 tiles · 17 scenes ((area\d+)(?=_)) · methods: ClearCLIP, GEM-pub, GEM, MaskCLIP-pub, MaskCLIP, NACLIP, SCLIP-pub, SCLIP, SegEarth-OV, SegEarth-OV3, vanilla-pub, vanilla

## Per method (land cover, rung A)

| method | mIoU | gate (fair_eval) | SE tile | SE scene | DEFF |
|---|---|---|---|---|---|
| ClearCLIP | 29.76 | 27.29 vs 27.29 ✅ (re-cached) | 0.407 | 0.865 | 4.52 |
| GEM-pub | 26.98 | 24.64 vs 24.64 ✅ (re-cached) | 0.357 | 0.732 | 4.20 |
| GEM | 30.70 | 28.06 vs 28.06 ✅ (re-cached) | 0.402 | 0.867 | 4.65 |
| MaskCLIP-pub | 28.42 | 24.70 vs 24.70 ✅ (re-cached) | 0.333 | 0.703 | 4.47 |
| MaskCLIP | 28.78 | 24.76 vs 24.76 ✅ (re-cached) | 0.308 | 0.680 | 4.88 |
| NACLIP | 31.71 | 28.41 vs 28.41 ✅ (re-cached) | 0.393 | 0.907 | 5.33 |
| SCLIP-pub | 32.03 | 28.36 vs 28.36 ✅ (re-cached) | 0.456 | 0.971 | 4.54 |
| SCLIP | 30.12 | 27.63 vs 27.63 ✅ (re-cached) | 0.413 | 0.921 | 4.97 |
| SegEarth-OV | 32.51 | 29.13 vs 29.13 ✅ (re-cached) | 0.440 | 0.936 | 4.53 |
| SegEarth-OV3 | 71.62 | 60.75 vs 60.75 ✅ | 0.730 | 1.314 | 3.23 |
| vanilla-pub | 12.24 | 10.26 vs 10.26 ✅ (re-cached) | 0.291 | 0.748 | 6.59 |
| vanilla | 23.25 | 22.01 vs 22.01 ✅ (re-cached) | 0.399 | 0.826 | 4.28 |

## Pre-registered steps and backbone gaps (land cover, Δ = newer − older)

| kind | older → newer | Δ | 95% CI, tile unit | 95% CI, scene unit | resolved tile / scene | MDE (scene) | scenes to resolve 1 pt |
|---|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | 3.62 | [3.02, 4.22] | [2.50, 4.73] | ✅ / ✅ | 1.57 | 42 |
| step | SCLIP-pub → GEM-pub | -5.05 | [-5.81, -4.29] | [-6.53, -3.57] | ✅ / ✅ | 2.08 | 74 |
| step | GEM-pub → ClearCLIP | 2.77 | [2.13, 3.42] | [1.75, 3.79] | ✅ / ✅ | 1.44 | 35 |
| step | ClearCLIP → NACLIP | 1.96 | [1.62, 2.29] | [1.25, 2.66] | ✅ / ✅ | 0.99 | 17 |
| step | NACLIP → SegEarth-OV | 0.80 | [0.37, 1.23] | [-0.12, 1.71] | ✅ / ⛔ | 1.29 | 28 |
| cross | SegEarth-OV → SegEarth-OV3 | 39.11 | [37.51, 40.71] | [36.04, 42.18] | ✅ / ✅ | 4.32 | 318 |

## Ranking stability (scene bootstrap, 2000 draws)

| higher | lower | gap | P(order kept) |
|---|---|---|---|
| SegEarth-OV3 | SegEarth-OV | 39.11 | 1.000 |
| SegEarth-OV | SCLIP-pub | 0.48 | 0.746 |
| SCLIP-pub | NACLIP | 0.32 | 0.825 |
| NACLIP | GEM | 1.02 | 1.000 |
| GEM | SCLIP | 0.57 | 1.000 |
| SCLIP | ClearCLIP | 0.36 | 0.991 |
| ClearCLIP | MaskCLIP | 0.98 | 0.970 |
| MaskCLIP | MaskCLIP-pub | 0.36 | 0.895 |
| MaskCLIP-pub | GEM-pub | 1.43 | 0.984 |
| GEM-pub | vanilla | 3.73 | 1.000 |
| vanilla | vanilla-pub | 11.01 | 1.000 |
