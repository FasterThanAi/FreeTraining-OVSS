# GSD as a hidden choice: scored (prereg/predict_gsd.md)

Rung A: each pipeline at its published threshold, all subset tiles, scene-jackknife 95% intervals. Rung C: both levers on 200 calibration tiles, mean of 3 draws (fair_eval.py). Land cover = real-class mIoU.

## Gates

- G-t loveda: ✅ identical tiles, labels and classes at every level and pipeline
- G0 loveda: ✅ SAM 3 k = 1 47.14 vs recorded 47.14
- G-t potsdam: ✅ identical tiles, labels and classes at every level and pipeline
- G0 potsdam: ✅ SAM 3 k = 1 57.99 vs recorded 57.99
- G-t vaihingen: ✅ identical tiles, labels and classes at every level and pipeline
- G0 vaihingen: ✅ SAM 3 k = 1 60.75 vs recorded 60.75

## Predictions

| | measured | |
|---|---|---|
| G1 loveda | gap A +9.33 → +9.52 → +8.76 → +7.76 → +2.81; change -6.52 [-7.89, -5.15]; steps within +0.5: yes | ✅ |
| G1 potsdam | gap A +12.37 → +13.46 → +18.07 → +22.20; change +9.83 [+7.34, +12.31]; steps within +0.5: no | ⛔ |
| G2 loveda | gap A at 4.8 m: +2.81 [+1.19, +4.43] | ⛔ |
| G3 loveda | gap C +5.78 → +6.04 → +5.34 → +5.98 → +5.96 | ⛔ |
| G3 potsdam | gap C +13.90 → +14.93 → +18.92 → +21.47 | ⛔ |
| G1v vaihingen | gap A +39.20 → +39.04 → +38.79; change -0.41 [-2.75, +1.93] | ⛔ |
| G4 loveda | lever 1 (B − A, land cover, mean of draws) +1.28, +1.46, +1.52, +2.87, +6.15 | ✅ |
| G4 potsdam | lever 1 (B − A, land cover, mean of draws) +0.56, +0.71, +1.39, +2.75 | ✅ |

**Branch:** G1 holds on one dataset only → report per dataset; no general GSD claim

## loveda: 835 tiles, 17 scenes

| k | GSD (m) | SAM 3 A | SegEarth-OV A | ConInfer A | gap A (SAM 3 − SegEarth-OV) | gap C | SAM 3 C | SegEarth-OV C |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3 | 47.27 | 37.93 | 38.72 | +9.33 [+7.96, +10.71] | +5.78 | 49.14 | 43.36 |
| 2 | 0.6 | 47.43 | 37.91 | 38.30 | +9.52 [+8.23, +10.81] | +6.04 | 49.70 | 43.65 |
| 4 | 1.2 | 45.83 | 37.07 | 37.05 | +8.76 [+7.10, +10.42] | +5.34 | 48.55 | 43.21 |
| 8 | 2.4 | 39.64 | 31.88 | 29.53 | +7.76 [+5.79, +9.74] | +5.98 | 44.20 | 38.22 |
| 16 | 4.8 | 24.17 | 21.36 | 15.58 | +2.81 [+1.19, +4.43] | +5.96 | 33.26 | 27.30 |

## potsdam: 1008 tiles, 14 scenes

| k | GSD (m) | SAM 3 A | SegEarth-OV A | ConInfer A | gap A (SAM 3 − SegEarth-OV) | gap C | SAM 3 C | SegEarth-OV C |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.05 | 65.74 | 53.37 | 53.61 | +12.37 [+10.16, +14.59] | +13.90 | 72.68 | 58.77 |
| 2 | 0.1 | 65.26 | 51.80 | 52.13 | +13.46 [+11.41, +15.51] | +14.93 | 72.22 | 57.29 |
| 4 | 0.2 | 62.71 | 44.64 | 42.64 | +18.07 [+15.80, +20.34] | +18.92 | 68.98 | 50.06 |
| 8 | 0.4 | 53.25 | 31.05 | 25.27 | +22.20 [+20.12, +24.28] | +21.47 | 60.06 | 38.59 |

## vaihingen: 398 tiles, 17 scenes

| k | GSD (m) | SAM 3 A | SegEarth-OV A | ConInfer A | gap A (SAM 3 − SegEarth-OV) | gap C | SAM 3 C | SegEarth-OV C |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.09 | 71.62 | 32.43 | 35.45 | +39.20 [+36.12, +42.27] | +28.95 | 74.15 | 45.19 |
| 2 | 0.18 | 69.72 | 30.69 | 32.08 | +39.04 [+35.41, +42.66] | +30.38 | 73.25 | 42.86 |
| 4 | 0.36 | 61.41 | 22.63 | 27.50 | +38.79 [+35.44, +42.13] | +33.95 | 68.54 | 34.59 |

