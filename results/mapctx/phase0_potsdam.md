# Map-context phase 0 — Potsdam

2016 tiles, τ 0.1, catch-all `clutter`. Gates: ground truth tile vs context cache disagrees on **0** px; tiles skipped for odd offset: 0.

| arm | uses labels | mIoU | land cover | vs c (land) |
|---|---|---|---|---|
| a | no | 57.87 | 66.05 | -5.05 |
| c | no | 62.07 | 71.10 | +0.00 |
| G | no | 60.89 | 69.51 | -1.59 |
| M | no | 61.26 | 69.93 | -1.18 |
| S | no | 61.27 | 69.93 | -1.18 |
| Opix | **yes (oracle)** | 67.66 | 75.68 | +4.58 |
| Otile | **yes (oracle)** | 64.64 | 72.92 | +1.82 |

## Label-free disagreement signal

- pixels where the two views disagree: **14.18%**
- error rate of c where they disagree: **48.87%**; where they agree: **15.32%** (ratio **3.19×**)
- share of c's errors inside the disagreement: **34.51%**

## Per class IoU

| class | a | c | G | M | S | Opix | Otile |
|---|---|---|---|---|---|---|---|
| road | 73.70 | 73.81 | 75.16 | 77.24 | 77.24 | 81.80 | 78.76 |
| building | 84.84 | 88.91 | 87.69 | 87.46 | 87.46 | 90.85 | 89.54 |
| grass | 57.27 | 63.90 | 60.82 | 62.36 | 62.36 | 68.74 | 65.72 |
| tree | 37.62 | 47.95 | 42.25 | 44.29 | 44.29 | 54.13 | 50.30 |
| car | 76.83 | 80.95 | 81.64 | 78.29 | 78.29 | 82.89 | 80.29 |
| clutter | 16.97 | 16.91 | 17.77 | 17.95 | 17.95 | 27.52 | 23.23 |
