# Pixel accuracy — loveda

- 1469 held-out tiles (`~/splits/loveda_reorder_heldout.txt`), 1,501,538,022 labelled pixels
- discarded pixels go to index 0 (`background`, scored)
- computed from the cache; mIoU is shown only to check against eval.py

| rung | pixel accuracy (aAcc) | eval.py aAcc | mIoU | eval.py mIoU | gate | discarded |
|---|---|---|---|---|---|---|
| **A** baseline (published τ) | **64.07** |  | 47.64 | 47.65 (-0.01) | ✅ | 42.90% |
| **B** + per-class τ | **62.51** |  | 47.66 | 47.68 (-0.02) | ✅ | 33.47% |
| **C** + per-class scale | **63.70** |  | 49.03 | 49.02 (+0.01) | ✅ | 35.05% |

✅ GATE PASSED — every rung within 0.15 of eval.py (largest gap 0.02), so the accuracy numbers can be trusted.

## Per-class pixel accuracy (% of that class's pixels labelled correctly)

| class | share of pixels | A | B | C | C − A |
|---|---|---|---|---|---|
| water | 11.64% | 55.63 | 64.50 | 70.91 | **+15.28** |
| forest | 7.50% | 45.24 | 52.38 | 59.55 | **+14.32** |
| barren | 4.40% | 53.85 | 61.51 | 62.48 | **+8.63** |
| building | 7.29% | 78.69 | 80.53 | 79.86 | **+1.18** |
| road | 4.65% | 70.69 | 74.30 | 71.65 | **+0.96** |
| agricultural | 28.35% | 62.10 | 65.01 | 61.87 | **-0.24** |
| background | 36.17% | 69.69 | 56.98 | 59.55 | **-10.15** |

⚠️ Per-class accuracy is RECALL: it rises whenever a class is predicted more, even wrongly. Read it beside precision (in the JSON) or IoU, never alone.
