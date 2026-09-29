grouping: 17 groups from 300 tiles, fold sizes [64, 68, 68, 46, 54], folds are group-disjoint
prototype head, version 2

fold 1: alpha  16   T  A 62.07 B 63.04 C 63.07   P  B' 64.13 C' 64.83   pair AUC 0.918 -> 0.927
fold 2: alpha  16   T  A 58.40 B 59.79 C 60.17   P  B' 60.50 C' 61.25   pair AUC 0.917 -> 0.939
fold 3: alpha  16   T  A 60.28 B 63.29 C 62.61   P  B' 64.30 C' 64.06   pair AUC 0.901 -> 0.929
fold 4: alpha  16   T  A 60.26 B 62.92 C 62.98   P  B' 64.79 C' 65.14   pair AUC 0.852 -> 0.898
fold 5: alpha  16   T  A 61.02 B 62.33 C 62.85   P  B' 63.15 C' 63.97   pair AUC 0.872 -> 0.905

## Gates

- H0 T row: A 60.40 B 62.27 C 62.34 (Potsdam self-exemplar screen: 58.97 / 58.96 / 63.99; other datasets: no reference)
- H1 alpha = 0 is the pipeline bit for bit: ✅ (asserted)
- H2 pair AUC, held-out: text 0.892 -> fused 0.920 ✅

## Paired gains (same folds, same pixels)

| | mean | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|
| B' − B (head + lever 1) | +1.10 | 0.46 | 5/5 | ✅ | +0.75 |
| C' − C (head + both levers) | +1.51 | 0.45 | 5/5 | ✅ | +1.21 |

### per class at C (pooled)

| class | C | C' | Δ |
|---|---|---|---|
| road | 77.80 | 79.10 | +1.30 |
| building | 87.79 | 88.01 | +0.22 |
| grass | 56.52 | 60.04 | +3.52 |
| tree | 73.61 | 74.52 | +0.90 |
| car | 75.42 | 75.04 | -0.38 |
| clutter | 6.86 | 9.99 | +3.13 |

## Predictions (prereg/predict_prototype_head.md)

- **Q1** C' − C ≥ +1.0, gated: **HOLDS** (+1.51 ± 0.45, 5/5)
- **Q2** B' − B > C' − C: **FAILS** (+1.10 vs +1.51)
- **Q3** `tree`+`grass` carry > 50% of the real-class gain: **HOLDS** (74%)
- **Q4** alpha > 0 in 5/5 folds: **HOLDS** (alphas [16, 16, 16, 16, 16])

**Q1 HOLDS -- write the Vaihingen addendum, then run it unchanged**
