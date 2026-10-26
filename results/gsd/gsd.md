# GSD as a hidden choice: scored (prereg/predict_gsd.md)

Rung A: each pipeline at its published threshold, all subset tiles, scene-jackknife 95% intervals. Rung C: both levers on 200 calibration tiles, mean of 3 draws (fair_eval.py). Land cover = real-class mIoU.

## Gates

- G-t loveda: ✅ identical tiles, labels and classes at every level and pipeline
- G0 loveda: ✅ SAM 3 k = 1 47.14 vs recorded 47.14
- G-t potsdam: ⛔ classes differ at (8, 'ConInfer')
- G-t vaihingen: ⛔ classes differ at (4, 'ConInfer')

## Predictions

| | measured | |
|---|---|---|
| G1 loveda | gap A +9.33 → +9.52 → +8.76 → +7.76 → +2.81; change -6.52 [-7.89, -5.15]; steps within +0.5: yes | ✅ |
| G1 potsdam | a level or pipeline is missing | unscorable |
| G2 loveda | gap A at 4.8 m: +2.81 [+1.19, +4.43] | ⛔ |
| G3 loveda | gap C +5.78 → +6.04 → +5.34 → +5.98 → +5.96 | ⛔ |
| G3 potsdam | rung C missing at a level | unscorable |
| G1v vaihingen | Vaihingen not run or incomplete | unscorable |
| G4 loveda | lever 1 (B − A, land cover, mean of draws) +1.28, +1.46, +1.52, +2.87, +6.15 | ✅ |
| G4 potsdam | lever 1 (B − A, land cover, mean of draws) +0.56, +0.71, +1.39, +2.75 | ✅ |

**Branch:** a gate failed: no prediction is read; fix and re-run with the bars unchanged

## loveda: 835 tiles, 17 scenes

| k | GSD (m) | SAM 3 A | SegEarth-OV A | ConInfer A | gap A (SAM 3 − SegEarth-OV) | gap C | SAM 3 C | SegEarth-OV C |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.3 | 47.27 | 37.93 | 38.72 | +9.33 [+7.96, +10.71] | +5.78 | 49.14 | 43.36 |
| 2 | 0.6 | 47.43 | 37.91 | 38.30 | +9.52 [+8.23, +10.81] | +6.04 | 49.70 | 43.65 |
| 4 | 1.2 | 45.83 | 37.07 | 37.05 | +8.76 [+7.10, +10.42] | +5.34 | 48.55 | 43.21 |
| 8 | 2.4 | 39.64 | 31.88 | 29.53 | +7.76 [+5.79, +9.74] | +5.98 | 44.20 | 38.22 |
| 16 | 4.8 | 24.17 | 21.36 | 15.58 | +2.81 [+1.19, +4.43] | +5.96 | 33.26 | 27.30 |

