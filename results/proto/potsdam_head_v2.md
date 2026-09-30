prototype head, version 2

fold 1: alpha  32   T  A 58.10 B 58.48 C 62.58   P  B' 64.38 C' 65.59   pair AUC 0.876 -> 0.920
fold 2: alpha  32   T  A 60.98 B 59.27 C 65.35   P  B' 63.82 C' 66.73   pair AUC 0.911 -> 0.938
fold 3: alpha  32   T  A 58.14 B 58.71 C 63.27   P  B' 63.11 C' 64.99   pair AUC 0.866 -> 0.902
fold 4: alpha  32   T  A 57.48 B 57.10 C 61.15   P  B' 60.90 C' 63.52   pair AUC 0.840 -> 0.898
fold 5: alpha  32   T  A 60.16 B 61.25 C 67.61   P  B' 66.29 C' 68.47   pair AUC 0.893 -> 0.928

## Gates

- H0 T row: A 58.97 B 58.96 C 63.99 (self-exemplar screen: 58.97 / 58.96 / 63.99)
- H1 alpha = 0 is the pipeline bit for bit: ✅ (asserted)
- H2 pair AUC, held-out: text 0.877 -> fused 0.917 ✅

## Paired gains (same folds, same pixels)

| | mean | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|
| B' − B (head + lever 1) | +4.74 | 0.78 | 5/5 | ✅ | +5.06 |
| C' − C (head + both levers) | +1.87 | 0.84 | 5/5 | ✅ | +1.35 |

### per class at C (pooled)

| class | C | C' | Δ |
|---|---|---|---|
| road | 76.73 | 77.82 | +1.09 |
| building | 84.72 | 84.79 | +0.08 |
| grass | 62.74 | 67.30 | +4.56 |
| tree | 62.65 | 64.93 | +2.28 |
| car | 82.23 | 81.28 | -0.95 |
| clutter | 14.70 | 19.57 | +4.87 |

## Predictions (prereg/predict_prototype_head.md)

- **Q1** C' − C ≥ +1.0, gated: **HOLDS** (+1.87 ± 0.84, 5/5)
- **Q2** B' − B > C' − C: **HOLDS** (+4.74 vs +1.87)
- **Q3** `tree`+`grass` carry > 50% of the real-class gain: **HOLDS** (85%)
- **Q4** alpha > 0 in 5/5 folds: **HOLDS** (alphas [32, 32, 32, 32, 32])

**Q1 HOLDS -- write the Vaihingen addendum, then run it unchanged**
