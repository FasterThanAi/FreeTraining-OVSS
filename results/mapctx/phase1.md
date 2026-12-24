# Map-context phase 1 — does SAM 3's image feature locate the right view?

`prereg/predict_mapctx_phase1.md`. Land-cover mIoU (full in brackets), change vs c. X = trained on the other dataset (zero target labels); W = same dataset, other half of its source images (target labels). S = phase-0b score features, I = SAM 3 image features, SI = both.

## Gates

- Potsdam: never = c **True**; oracle = Opix **True**; c land 71.10 (phase 0: 71.10, G-land **True**); W-S-lr +0.74 (phase 0b W-agn-lr +0.75, check ±0.40: **True**); 1,155,666 training rows
- Vaihingen: never = c **True**; oracle = Opix **True**; c land 75.08 (phase 0: 75.08, G-land **True**); W-S-lr +1.13 (phase 0b W-agn-lr +1.14, check ±0.40: **True**); 217,803 training rows
- Potsdam features: tile view [256, 72, 72], context view [256, 72, 72], 2016 tiles, windows checked 0, 0.81 s/tile (two encoder passes), peak 4496 MB, NVIDIA RTX 2000 Ada Generation
- Vaihingen features: tile view [256, 72, 72], context view [256, 72, 72], 398 tiles, windows checked 0, 0.82 s/tile (two encoder passes), peak 4496 MB, NVIDIA RTX 2000 Ada Generation

| arm | Potsdam | Vaihingen |
|---|---|---|
| c | 71.10 (62.07), +0.00 | 75.08 (63.39), +0.00 |
| W-S-mlp | 71.97 (63.02), +0.87 | 76.27 (64.92), +1.19 |
| W-S-lr | 71.85 (62.91), +0.74 | 76.21 (64.92), +1.13 |
| W-I-mlp | 70.85 (61.96), -0.25 | 74.51 (62.95), -0.57 |
| W-I-lr | 70.97 (62.12), -0.14 | 75.00 (63.29), -0.08 |
| W-SI-mlp | 72.08 (63.38), +0.97 | 76.29 (64.98), +1.21 |
| W-SI-lr | 71.93 (62.98), +0.82 | 76.29 (64.98), +1.21 |
| X-S-mlp | 71.49 (62.58), +0.39 | 75.93 (64.56), +0.85 |
| X-S-lr | 71.71 (62.78), +0.61 | 76.03 (64.75), +0.95 |
| X-I-mlp | 70.33 (61.48), -0.78 | 74.62 (63.05), -0.46 |
| X-I-lr | 70.96 (61.97), -0.14 | 74.54 (63.02), -0.54 |
| X-SI-mlp | 70.59 (61.89), -0.52 | 75.88 (64.53), +0.80 |
| X-SI-lr | 71.64 (62.72), +0.54 | 76.09 (64.79), +1.02 |
| Opix | 75.68 (67.66), +4.58 | 80.00 (68.25), +4.92 |

## Predictions

| | prediction | measured | |
|---|---|---|---|
| I1 | ⭐ W-SI-mlp ≥ 40% of the Opix room, Potsdam | +0.97 of +4.58 | ⛔ |
| I2 | W-SI-mlp ≥ 40% of the Opix room, Vaihingen | +1.21 of +4.92 | ⛔ |
| I3 | image features add: W-SI-mlp − W-S-mlp ≥ +0.5, both | Potsdam +0.10, Vaihingen +0.02 | ⛔ |
| I4 | ⭐ zero target labels: X-SI-mlp − c ≥ +1.0, both directions | Potsdam -0.52, Vaihingen +0.80 | ⛔ |
| I5 | X-SI-mlp ≥ 50% of W-SI-mlp, both | Potsdam -0.52 / +0.97, Vaihingen +0.80 / +1.21 | ⛔ |
| I6 | no class loses > 2.0 IoU under X-SI-mlp | Potsdam -2.90, Vaihingen -1.16 | ⛔ |

**Branch:** I1 ⛔ → neither scores nor SAM 3 image features locate the right view, even with target labels. Per-pixel view arbitration is closed; the phase-0 room is reported as an unreached ceiling. MapCtx continues only under a new pre-registration of a different mechanism, else the backup direction.

## Per-class IoU change vs c

- W-SI-mlp, Potsdam: road +3.45, building -0.58, grass +0.06, tree +1.67, car +0.27, clutter +2.99
- W-SI-mlp, Vaihingen: road +3.53, building -1.71, grass +3.13, tree -0.08, car +1.17, clutter +3.52
- X-SI-mlp, Potsdam: road +3.23, building -1.04, grass -1.49, tree -2.90, car -0.39, clutter +1.52
- X-SI-mlp, Vaihingen: road +2.83, building -1.16, grass +1.30, tree -0.27, car +1.29, clutter +2.89
