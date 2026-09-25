# Pixel accuracy — uavid

- 70 held-out tiles (`/home/priyanshu/splits/uavid_val_all.txt`), 37,324,800 labelled pixels
- discarded pixels go to index 0 (`background`, scored)
- computed from the cache; mIoU is shown only to check against eval.py

| rung | pixel accuracy (aAcc) | eval.py aAcc | mIoU | eval.py mIoU | gate | discarded |
|---|---|---|---|---|---|---|
| **A** baseline (published τ) | **79.24** | 79.24 (+0.00) | 56.87 | 56.86 (+0.01) | ✅ | 17.64% |
| **B** + per-class τ | **79.48** | 79.52 (-0.04) | 57.92 | 57.92 (-0.00) | ✅ | 15.95% |
| **C** + per-class scale | **84.77** | 84.81 (-0.04) | 63.55 | 63.55 (+0.00) | ✅ | 16.58% |

✅ GATE PASSED — every rung within 0.15 of eval.py (largest gap 0.04), so the accuracy numbers can be trusted.

## Per-class pixel accuracy (% of that class's pixels labelled correctly)

| class | share of pixels | A | B | C | C − A |
|---|---|---|---|---|---|
| tree | 23.54% | 55.69 | 55.91 | 85.54 | **+29.86** |
| human | 0.19% | 18.43 | 26.56 | 35.19 | **+16.76** |
| car | 1.80% | 70.46 | 72.41 | 72.48 | **+2.02** |
| building | 34.00% | 94.36 | 95.90 | 95.86 | **+1.50** |
| background | 16.17% | 74.67 | 71.93 | 72.96 | **-1.71** |
| road | 10.16% | 85.61 | 81.80 | 81.36 | **-4.25** |
| vegetation | 14.15% | 84.68 | 87.79 | 74.98 | **-9.70** |

⚠️ Per-class accuracy is RECALL: it rises whenever a class is predicted more, even wrongly. Read it beside precision (in the JSON) or IoU, never alone.
