prototype sets: 17  (full = 200 calibration tiles; curve n = [5, 10, 25, 50, 100] x 3 draws; pseudo = no labels)
pseudo-labels: 90001 of 300000 calibration pixels kept (top 30% per predicted class); purity against the labels, for the record only: 92.8%
fold 1: T  A 58.10 B 58.48 C 62.58   full: alone 62.60 (alpha 32)  C' 65.59   pseudo, label-free: 60.25
fold 2: T  A 60.98 B 59.27 C 65.35   full: alone 63.50 (alpha 32)  C' 66.73   pseudo, label-free: 61.78
fold 3: T  A 58.14 B 58.71 C 63.27   full: alone 61.52 (alpha 32)  C' 64.99   pseudo, label-free: 59.41
fold 4: T  A 57.48 B 57.10 C 61.15   full: alone 61.07 (alpha 32)  C' 63.52   pseudo, label-free: 58.41
fold 5: T  A 60.16 B 61.25 C 67.61   full: alone 63.21 (alpha 32)  C' 68.47   pseudo, label-free: 60.76

## Gates

- G1 the full set reproduces the recorded proto_head run: max |Δ| A 0.000, B' 0.000, C' 0.000; alphas [32, 32, 32, 32, 32] vs [32, 32, 32, 32, 32] ✅
- H1 alpha = 0 is the pipeline: asserted in proto_head tests

## A. The head ALONE: published tau, no per-class tau, no scale

| prototypes | alpha (per fold) | Δ full mIoU | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|---|
| full | [32, 32, 32, 32, 32] | +3.40 | 0.73 | 5/5 | ✅ | +4.48 |
| pseudo | [16, 16, 32, 16, 16] | +1.10 | 0.60 | 5/5 | ⛔ | +1.49 |

## Z. Fully label-free on this dataset: pseudo prototypes, alpha transferred (16), published tau, no levers

| prototypes | Δ full mIoU | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|
| full (labelled prototypes, same alpha) | +2.80 | 0.50 | 5/5 | ✅ | +3.56 |
| pseudo ⭐ **no label read** | +1.15 | 0.61 | 5/5 | ⛔ | +1.58 |

## T. Tile curve (mean over draws; each draw is a paired 5-fold gain)

| prototype tiles | ⭐ head alone, alpha transferred (labels used = these tiles ONLY) | head alone, alpha fitted | head + lever 1 | head + both levers |
|---|---|---|---|---|
| 5 | +1.74 | +1.67 | +2.30 | — |
| 10 | +2.47 | +2.26 | +3.35 | — |
| 25 | +2.50 | +2.91 | +4.23 | +1.44 |
| 50 | +2.67 | +3.20 | +4.59 | — |
| 100 | +2.85 | +3.41 | +4.73 | — |
| 200 (full) | +2.80 | +3.40 | +4.74 | +1.87 |

pseudo prototypes, alpha fitted, both levers: C' − C +0.27 ± 1.16, 4/5, excluded -0.11

## Predictions (scored from the prereg list, per dataset)

- **A1** head alone (labelled prototypes) clears the gate: **HOLDS** (+3.40 ± 0.73, 5/5)
- **A2** head alone gains more than head on top of both levers: **HOLDS** (+3.40 vs +1.87)
- **T1** 25 tiles keep ≥ 80% of the full-set gain on top of both levers: **FAILS** (+1.44 vs +1.87)
- **T2** 5 labelled tiles IN TOTAL (alpha transferred, no levers) keep ≥ 50% of the full-set gain under the same rule: **HOLDS** (+1.74 vs +2.80)
- **Z1** fully label-free head alone clears the gate: **FAILS** (+1.15 ± 0.61, 5/5)
- **Z2** pseudo prototypes + both levers keep ≥ 50% of the labelled gain: **FAILS** (+0.27 vs +1.87)
