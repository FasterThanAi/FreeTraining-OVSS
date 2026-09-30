prototype sets: 17  (full = 344 calibration tiles; curve n = [5, 10, 25, 50, 100] x 3 draws; pseudo = no labels)
pseudo-labels: 154803 of 516000 calibration pixels kept (top 30% per predicted class); purity against the labels, for the record only: 96.9%
grouping: 17 groups from 300 tiles, fold sizes [64, 68, 68, 46, 54], folds are group-disjoint
fold 1: T  A 62.07 B 63.04 C 63.07   full: alone 61.30 (alpha 16)  C' 64.83   pseudo, label-free: 59.64
fold 2: T  A 58.40 B 59.79 C 60.17   full: alone 58.52 (alpha 8)  C' 61.25   pseudo, label-free: 58.31
fold 3: T  A 60.28 B 63.29 C 62.61   full: alone 60.59 (alpha 8)  C' 64.06   pseudo, label-free: 60.35
fold 4: T  A 60.26 B 62.92 C 62.98   full: alone 60.32 (alpha 8)  C' 65.14   pseudo, label-free: 59.84
fold 5: T  A 61.02 B 62.33 C 62.85   full: alone 61.56 (alpha 8)  C' 63.97   pseudo, label-free: 60.21

## Gates

- G1 the full set reproduces the recorded proto_head run: max |Δ| A 0.000, B' 0.000, C' 0.000; alphas [16, 16, 16, 16, 16] vs [16, 16, 16, 16, 16] ✅
- H1 alpha = 0 is the pipeline: asserted in proto_head tests

## A. The head ALONE: published tau, no per-class tau, no scale

| prototypes | alpha (per fold) | Δ full mIoU | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|---|
| full | [16, 8, 8, 8, 8] | +0.05 | 0.50 | 4/5 | ⛔ | +0.17 |
| pseudo | [8, 4, 4, 4, 4] | -0.00 | 0.26 | 4/5 | ⛔ | +0.04 |

## Z. Fully label-free on this dataset: pseudo prototypes, alpha transferred (32), published tau, no levers

| prototypes | Δ full mIoU | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|
| full (labelled prototypes, same alpha) | -0.35 | 0.82 | 1/5 | ⛔ | -0.17 |
| pseudo ⭐ **no label read** | -0.73 | 1.01 | 1/5 | ⛔ | -0.58 |

## T. Tile curve (mean over draws; each draw is a paired 5-fold gain)

| prototype tiles | ⭐ head alone, alpha transferred (labels used = these tiles ONLY) | head alone, alpha fitted | head + lever 1 | head + both levers |
|---|---|---|---|---|
| 5 | -0.64 | +0.16 | +0.95 | — |
| 10 | -0.61 | +0.03 | +0.99 | — |
| 25 | -0.37 | +0.06 | +1.48 | +1.65 |
| 50 | -0.39 | +0.07 | +1.22 | — |
| 100 | -0.41 | +0.02 | +1.08 | — |
| 344 (full) | -0.35 | +0.05 | +1.10 | +1.51 |

pseudo prototypes, alpha fitted, both levers: C' − C +1.10 ± 0.42, 5/5, excluded +0.78

## Predictions (scored from the prereg list, per dataset)

- **A1** head alone (labelled prototypes) clears the gate: **FAILS** (+0.05 ± 0.50, 4/5)
- **A2** head alone gains more than head on top of both levers: **FAILS** (+0.05 vs +1.51)
- **T1** 25 tiles keep ≥ 80% of the full-set gain on top of both levers: **HOLDS** (+1.65 vs +1.51)
- **T2** 5 labelled tiles IN TOTAL (alpha transferred, no levers) keep ≥ 50% of the full-set gain under the same rule: **FAILS** (-0.64 vs -0.35)
- **Z1** fully label-free head alone clears the gate: **FAILS** (-0.73 ± 1.01, 1/5)
- **Z2** pseudo prototypes + both levers keep ≥ 50% of the labelled gain: **HOLDS** (+1.10 vs +1.51)
