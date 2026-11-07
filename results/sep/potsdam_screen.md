# Self-exemplar screen -- /home/priyanshu/outputs/sep_potsdam

300 held-out tiles, classes ['road', 'building', 'grass', 'tree', 'car', 'clutter'], pair tree/grass

## Gates

- G0 pass T reproduces model.predict: max |Δ| 0.00e+00 ✅
- G1 exemplars change the scores: mean |E1 − T| 3.86e-02 on 296 tiles ✅
- G2 tiles with a `tree` or `grass` exemplar: 78% ✅
- mean exemplars per tile: road 1.70, building 1.21, grass 0.85, tree 1.60, car 1.36, clutter 0.01

fold 1: T A 58.10 B 58.48 C 62.58   E1 A 64.38 B 65.03 C 66.06   E2 A 59.82 B 60.56 C 61.25
fold 2: T A 60.98 B 59.27 C 65.35   E1 A 60.35 B 60.88 C 63.92   E2 A 56.22 B 55.54 C 56.28
fold 3: T A 58.14 B 58.71 C 63.27   E1 A 59.89 B 60.56 C 61.69   E2 A 55.94 B 55.51 C 55.73
fold 4: T A 57.48 B 57.10 C 61.15   E1 A 58.64 B 58.28 C 60.84   E2 A 56.56 B 57.22 C 56.56
fold 5: T A 60.16 B 61.25 C 67.61   E1 A 62.20 B 63.65 C 65.46   E2 A 59.52 B 60.74 C 60.44

## Paired gains over T (same folds, same pixels)

| arm | rung | mean | sd | folds + | gate | catch-all-excluded |
|---|---|---|---|---|---|---|
| E1 − T | A | +2.12 | 2.54 | 4/5 | ⛔ | +2.64 |
| E1 − T | B | +2.72 | 2.19 | 5/5 | ⛔ | +2.87 |
| E1 − T | C | -0.40 | 2.27 | 1/5 | ⛔ | -1.41 |
| E2 − T | A | -1.36 | 2.37 | 1/5 | ⛔ | +0.33 |
| E2 − T | B | -1.05 | 2.41 | 2/5 | ⛔ | -0.20 |
| E2 − T | C | -5.94 | 3.04 | 0/5 | ⛔ | -6.60 |

| arm | A | B | C (mean over folds) |
|---|---|---|---|
| T | 58.97 | 58.96 | 63.99 |
| E1 | 61.09 | 61.68 | 63.60 |
| E2 | 57.61 | 57.91 | 58.05 |

### per class at rung C (pooled over held-out folds)

| class | T IoU | E1 IoU | E2 IoU | T recall | E1 recall | E2 recall |
|---|---|---|---|---|---|---|
| road | 76.73 | 75.61 | 67.83 | 88.9 | 88.4 | 79.9 |
| building | 84.72 | 82.96 | 77.81 | 92.5 | 91.1 | 85.6 |
| grass | 62.74 | 62.73 | 50.11 | 76.5 | 77.8 | 57.4 |
| tree | 62.65 | 60.55 | 60.39 | 71.3 | 68.8 | 70.3 |
| car | 82.23 | 80.22 | 80.14 | 93.7 | 90.4 | 90.1 |
| clutter | 14.70 | 19.56 | 12.44 | 27.8 | 34.8 | 47.6 |

pair AUC tree/grass (2189576 px): T 0.874, E1 0.867, E2 0.829

## Predictions (prereg/predict_self_exemplar.md)

- **S1** C(E1) − C(T) ≥ +1.0, gated: **FAILS** (-0.40 ± 2.27)
- **S2** pair AUC +0.03: **FAILS** (-0.007)
- **S3** E2 < E1 at C: **HOLDS** (E2 -5.94, E1 -0.40)
- **S4** A-gain > C-gain: **HOLDS** (A +2.12, C -0.40)
- **S5** `tree` recall at C rises: **FAILS** (71.3 → 68.8)

**CLOSURE (S1 fails): FIRES**
