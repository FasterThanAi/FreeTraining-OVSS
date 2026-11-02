# LoveDA id blocks as spatial units — scored (prereg/predict_loveda_blocks.md)

Placed val tiles 1664 of 1669; adjacent pairs 3032; components holding val tiles 11.

Gate: the three draws reproduce their recorded digests: ✅

| | prediction | measured | |
|---|---|---|---|
| ⭐ B1 | adjacent pairs inside one block ≥ 0.70, above the null max | **0.122** (null mean 0.059, max 0.070) | ⛔ |
| B2 | median share of a block in its largest component ≥ 0.80 | **0.600** (min 0.440) | ⛔ |
| ⭐ B3 | border share of evaluation tiles ≤ 0.10, all draws | **0.357**, **0.365**, **0.355** | ⛔ |
| B4 | ≤ ½ of a random 200-tile split (mean 0.370) | 0.97×, 0.99×, 0.96× | ⛔ |
| B5 | calibration and evaluation share a component, all draws | seed 0: [0, 1, 3, 4, 5, 6, 7, 8] (1417 of 1469 eval tiles); seed 1: [0, 1, 2, 3, 4, 5, 6, 7, 8] (1433 of 1469 eval tiles); seed 2: [0, 1, 3, 4, 5, 6, 7, 8, 9, 10] (1449 of 1469 eval tiles) | ✅ |

Per-block share in its largest component: 25: 0.65, 26: 0.62, 27: 0.73, 28: 0.62, 29: 0.62, 30: 0.62, 31: 0.54, 32: 0.65, 33: 0.60, 34: 0.62, 35: 0.47, 36: 0.46, 37: 0.44, 38: 0.50, 39: 0.45, 40: 0.47, 41: 0.51
