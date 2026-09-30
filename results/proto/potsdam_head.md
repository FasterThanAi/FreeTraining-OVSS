fold 1: alpha  32   T  A 58.10 B 58.48 C 62.58   P  B' 58.98 C' 61.35   pair AUC 0.876 -> 0.844
fold 2: alpha  16   T  A 60.98 B 59.27 C 65.35   P  B' 61.12 C' 67.32   pair AUC 0.909 -> 0.859
fold 3: alpha  16   T  A 58.14 B 58.71 C 63.27   P  B' 60.40 C' 62.65   pair AUC 0.866 -> 0.869
fold 4: alpha  16   T  A 57.48 B 57.10 C 61.15   P  B' 58.00 C' 61.71   pair AUC 0.836 -> 0.824
fold 5: alpha  16   T  A 60.16 B 61.25 C 67.61   P  B' 67.40 C' 73.23   pair AUC 0.893 -> 0.868

## Gates

- H0 T row: A 58.97 B 58.96 C 63.99 (self-exemplar screen: 58.97 / 58.96 / 63.99)
- H1 alpha = 0 is the pipeline bit for bit: ✅ (asserted)
- H2 pair AUC, held-out: text 0.876 -> fused 0.853 ⛔

## Paired gains (same folds, same pixels)

| | mean | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|
| B' − B (head + lever 1) | +2.22 | 2.27 | 5/5 | ⛔ | +2.86 |
| C' − C (head + both levers) | +1.26 | 2.73 | 3/5 | ⛔ | +0.40 |

### per class at C (pooled)

| class | C | C' | Δ |
|---|---|---|---|
| road | 76.73 | 78.00 | +1.27 |
| building | 84.72 | 84.59 | -0.13 |
| grass | 62.74 | 66.11 | +3.37 |
| tree | 62.65 | 64.30 | +1.65 |
| car | 82.23 | 78.69 | -3.54 |
| clutter | 14.70 | 17.24 | +2.54 |

## Predictions (prereg/predict_prototype_head.md)

- **Q1** C' − C ≥ +1.0, gated: **FAILS** (+1.26 ± 2.73, 3/5)
- **Q2** B' − B > C' − C: **HOLDS** (+2.22 vs +1.26)
- **Q3** `tree`+`grass` carry > 50% of the real-class gain: **HOLDS** (80%)
- **Q4** alpha > 0 in 5/5 folds: **HOLDS** (alphas [32, 16, 16, 16, 16])

**CLOSURE FIRES (Q1 fails)**
