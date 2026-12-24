# Map-context phase 0b — a learned view arbiter across datasets

`prereg/predict_mapctx_phase0b.md`. Land-cover mIoU (full mIoU in brackets); X = trained on the other dataset (zero target labels); W = same dataset, other half of its source images (uses target labels).

## Gates

- Potsdam: never-switch = c: **True**; oracle-switch = Opix: **True**; c land 71.10
- Vaihingen: never-switch = c: **True**; oracle-switch = Opix: **True**; c land 75.08

| arm | Potsdam | Vaihingen |
|---|---|---|
| c | 71.10 (62.07), +0.00 | 75.08 (63.39), +0.00 |
| X-agn-lr | 71.68 (62.75), +0.58 | 76.04 (64.76), +0.96 |
| X-cls-lr | 71.00 (62.20), -0.10 | 75.69 (64.39), +0.61 |
| X-agn-mlp | 71.41 (62.52), +0.31 | 75.82 (64.48), +0.74 |
| X-cls-mlp | 70.98 (62.27), -0.12 | 76.02 (64.60), +0.94 |
| W-agn-lr | 71.86 (62.92), +0.75 | 76.22 (64.91), +1.14 |
| W-cls-lr | 73.27 (64.11), +2.17 | 76.43 (65.07), +1.35 |
| W-agn-mlp | 71.93 (63.01), +0.82 | 76.22 (64.88), +1.14 |
| W-cls-mlp | 73.17 (64.27), +2.07 | 76.00 (64.63), +0.92 |
| Opix | 75.68 (67.66), +4.58 | 80.00 (68.25), +4.92 |

## Predictions

| | prediction | measured | |
|---|---|---|---|
| B1 | X-agn − c ≥ +1.0 both directions | Potsdam +0.58, Vaihingen +0.96 | ⛔ |
| B2 | W-agn ≥ 40% of the Opix room, Potsdam | +0.75 of +4.58 | ⛔ |
| B3 | X-agn ≥ 50% of W-agn, both | Potsdam +0.58 / +0.75, Vaihingen +0.96 / +1.14 | ✅ |
| B4 | X-cls − X-agn ≤ +0.5, both | Potsdam -0.68, Vaihingen -0.35 | ✅ |
| B5 | no class loses > 2.0 IoU under X-agn | Potsdam -0.84, Vaihingen -1.66 | ✅ |

**Branch:** B2 ⛔ → scores do not separate the right view even with labels; phase 1 must bring image features, gated on 40% within-dataset first.

## Per-class IoU change, X-agn-lr − c

- Potsdam: road +3.44, building -0.84, grass -0.05, tree +0.78, car -0.45, clutter +1.20
- Vaihingen: road +3.36, building -1.66, grass +3.69, tree +0.12, car -0.70, clutter +3.43
