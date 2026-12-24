# Map-context phase 0 — Vaihingen

364 tiles, τ 0.1, catch-all `clutter`. Gates: ground truth tile vs context cache disagrees on **0** px; tiles skipped for odd offset: 34.

| arm | uses labels | mIoU | land cover | vs c (land) |
|---|---|---|---|---|
| a | no | 60.61 | 71.59 | -3.49 |
| c | no | 63.39 | 75.08 | +0.00 |
| G | no | 63.36 | 74.94 | -0.13 |
| M | no | 63.43 | 74.51 | -0.57 |
| S | no | 63.43 | 74.51 | -0.57 |
| Opix | **yes (oracle)** | 68.25 | 80.00 | +4.92 |
| Otile | **yes (oracle)** | 64.61 | 76.03 | +0.95 |

## Label-free disagreement signal

- pixels where the two views disagree: **13.30%**
- error rate of c where they disagree: **53.27%**; where they agree: **10.87%** (ratio **4.90×**)
- share of c's errors inside the disagreement: **42.92%**

## Per class IoU

| class | a | c | G | M | S | Opix | Otile |
|---|---|---|---|---|---|---|---|
| road | 75.76 | 77.54 | 77.22 | 80.24 | 80.24 | 83.48 | 80.83 |
| building | 87.13 | 90.29 | 89.65 | 88.17 | 88.17 | 92.11 | 89.93 |
| grass | 51.40 | 58.92 | 56.31 | 60.14 | 60.14 | 66.18 | 61.13 |
| tree | 74.72 | 77.49 | 77.33 | 76.50 | 76.50 | 81.32 | 77.68 |
| car | 68.96 | 71.17 | 74.21 | 67.49 | 67.48 | 76.91 | 70.60 |
| clutter | 5.70 | 4.92 | 5.44 | 8.03 | 8.03 | 9.48 | 7.51 |
