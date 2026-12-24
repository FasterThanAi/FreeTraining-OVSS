# Learned zero-target-label calibration: scorecard (prereg/predict_amortcal.md)

49 cells, leave one dataset out, kNN k = 10. Land-cover mIoU, mean of the three recorded draws.

| dataset | cells | curve err kNN / ridge / N0 / N1 | gain over A: kNN / ridge / N0 / N1 / oracle-curve | labelled B − A |
|---|---|---|---|---|
| loveda | 13 | 0.190 / 0.184 / 0.178 / 0.183 | +0.58 / +0.11 / +0.76 / +0.46 / +3.37 | +4.21 |
| potsdam | 14 | 0.202 / 0.232 / 0.204 / 0.230 | +0.81 / +0.64 / -0.06 / +0.01 / +2.44 | +2.49 |
| vaihingen | 7 | 0.181 / 0.188 / 0.192 / 0.186 | +0.30 / +0.09 / -0.47 / -0.23 / +3.59 | +5.03 |
| uavid | 7 | 0.222 / 0.234 / 0.238 / 0.248 | +0.70 / +0.08 / +0.68 / +0.58 / +2.88 | +3.16 |
| dlrsd | 8 | 0.203 / 0.460 / 0.190 / 0.185 | +0.89 / +0.03 / +0.85 / +0.45 / +2.46 | +2.50 |

| | prediction | measured | |
|---|---|---|---|
| P1 | curve error ≤ 0.05 on ≥ 3 of 5 held-out datasets | 0 of 5 | ⛔ |
| P2 | gain over A > 0 on ≥ 2/3 of cells AND median gain ≥ 0.5 × median (B − A) | 41 of 49; median +0.64 vs +1.60 | ⛔ |
| P3 | kNN curve error < N0 and < N1 on ≥ 4 of 5 | 3 of 5 | ⛔ |
| P4 | trained on CLIP cells only: gain > 0 on ≥ 4 of the 7 SAM 3-family cells | 3 of 7 (dlrsd/SegEarth-OV3 +0.29, loveda/ProC-SAM3 +1.20, loveda/SegEarth-OV3 -0.14, potsdam/ProC-SAM3 -1.56, potsdam/SegEarth-OV3 -3.30, uavid/SegEarth-OV3 +0.66, vaihingen/SegEarth-OV3 -1.76) | ⛔ |
| P5 | cells with gain < −1.0 ≤ 10% | 1 of 49 | ✅ |

**Branch:** P1 ⛔ P2 ⛔: zero-target-label learned calibration is CLOSED with a measured bound. No second model is tried.

| dataset | method | A | B | kNN | ridge | N0 | oracle-curve | kNN err |
|---|---|---|---|---|---|---|---|---|
| dlrsd | ClearCLIP | 27.92 | 30.79 | 28.94 | 27.92 | 28.91 | 30.58 | 0.215 |
| dlrsd | GEM | 28.83 | 31.68 | 29.69 | 28.83 | 29.70 | 31.47 | 0.212 |
| dlrsd | MaskCLIP | 21.44 | 23.43 | 22.23 | 21.44 | 22.27 | 23.04 | 0.141 |
| dlrsd | NACLIP | 27.71 | 30.38 | 28.85 | 27.72 | 28.69 | 30.09 | 0.193 |
| dlrsd | SCLIP | 28.20 | 30.91 | 29.32 | 28.20 | 29.22 | 30.80 | 0.216 |
| dlrsd | SegEarth-OV | 30.75 | 33.28 | 31.93 | 30.75 | 32.19 | 33.31 | 0.192 |
| dlrsd | SegEarth-OV3 | 37.90 | 39.50 | 38.04 | 38.08 | 38.06 | 40.84 | 0.217 |
| dlrsd | vanilla | 23.54 | 26.31 | 24.38 | 23.59 | 24.08 | 25.86 | 0.237 |
| loveda | ClearCLIP | 34.20 | 39.52 | 34.53 | 33.99 | 34.56 | 38.41 | 0.175 |
| loveda | GEM-pub | 33.91 | 38.93 | 33.51 | 33.62 | 33.78 | 37.53 | 0.192 |
| loveda | GEM | 34.97 | 39.34 | 35.88 | 34.49 | 34.82 | 38.29 | 0.176 |
| loveda | MaskCLIP-pub | 26.76 | 32.67 | 29.31 | 29.28 | 29.63 | 31.47 | 0.184 |
| loveda | MaskCLIP | 28.55 | 33.15 | 28.95 | 28.96 | 28.96 | 31.76 | 0.265 |
| loveda | NACLIP | 33.77 | 38.65 | 34.55 | 32.86 | 33.55 | 37.32 | 0.185 |
| loveda | ProC-SAM3 | 47.03 | 48.35 | 48.20 | 47.76 | 48.21 | 48.60 | 0.099 |
| loveda | SCLIP-pub | 31.70 | 36.49 | 32.28 | 32.17 | 32.24 | 35.47 | 0.211 |
| loveda | SCLIP | 34.71 | 39.40 | 34.78 | 33.95 | 34.45 | 38.20 | 0.190 |
| loveda | SegEarth-OV | 38.17 | 42.70 | 38.08 | 38.41 | 37.92 | 41.65 | 0.184 |
| loveda | SegEarth-OV3 | 47.68 | 48.79 | 43.64 | 42.05 | 47.72 | 48.78 | 0.210 |
| loveda | vanilla-pub | 9.95 | 14.25 | 14.23 | 14.23 | 14.23 | 14.22 | 0.229 |
| loveda | vanilla | 27.71 | 31.63 | 28.70 | 28.73 | 28.99 | 31.18 | 0.172 |
| potsdam | ClearCLIP | 47.52 | 50.46 | 48.72 | 49.03 | 48.24 | 50.38 | 0.192 |
| potsdam | ConInfer | 53.33 | 55.64 | 53.34 | 53.38 | 53.06 | 55.68 | 0.133 |
| potsdam | GEM-pub | 42.46 | 47.57 | 44.27 | 44.86 | 43.40 | 47.10 | 0.196 |
| potsdam | GEM | 47.47 | 50.41 | 48.72 | 49.26 | 48.02 | 50.17 | 0.192 |
| potsdam | MaskCLIP-pub | 36.65 | 41.65 | 37.06 | 36.61 | 36.75 | 41.44 | 0.265 |
| potsdam | MaskCLIP | 40.20 | 44.56 | 41.95 | 40.56 | 41.11 | 44.36 | 0.182 |
| potsdam | NACLIP | 46.60 | 49.81 | 48.46 | 48.63 | 47.51 | 49.71 | 0.204 |
| potsdam | ProC-SAM3 | 66.60 | 66.48 | 66.22 | 65.36 | 63.55 | 67.00 | 0.226 |
| potsdam | SCLIP-pub | 43.06 | 44.78 | 43.70 | 43.97 | 43.67 | 44.59 | 0.244 |
| potsdam | SCLIP | 48.81 | 51.04 | 49.63 | 50.14 | 49.59 | 50.98 | 0.182 |
| potsdam | SegEarth-OV | 53.38 | 56.20 | 54.52 | 55.51 | 54.34 | 56.14 | 0.259 |
| potsdam | SegEarth-OV3 | 65.98 | 66.71 | 66.77 | 63.86 | 61.64 | 67.22 | 0.217 |
| potsdam | vanilla-pub | 16.54 | 16.60 | 16.54 | 16.54 | 16.54 | 16.55 | 0.191 |
| potsdam | vanilla | 38.31 | 39.93 | 38.31 | 38.22 | 38.59 | 39.75 | 0.151 |
| uavid | ClearCLIP | 33.13 | 36.34 | 34.26 | 32.99 | 33.07 | 35.93 | 0.227 |
| uavid | GEM-pub | 29.92 | 33.52 | 30.00 | 29.94 | 29.97 | 32.72 | 0.239 |
| uavid | MaskCLIP-pub | 23.69 | 29.90 | 26.93 | 26.94 | 27.23 | 29.63 | 0.244 |
| uavid | NACLIP | 33.79 | 36.47 | 34.28 | 33.78 | 34.25 | 36.37 | 0.215 |
| uavid | SCLIP-pub | 27.67 | 30.88 | 28.29 | 28.43 | 28.43 | 30.67 | 0.273 |
| uavid | SegEarth-OV | 38.39 | 40.55 | 38.38 | 38.54 | 38.55 | 40.36 | 0.217 |
| uavid | SegEarth-OV3 | 57.15 | 58.17 | 56.52 | 53.67 | 56.99 | 58.25 | 0.141 |
| vaihingen | ClearCLIP | 29.76 | 35.20 | 30.01 | 29.93 | 29.93 | 33.45 | 0.118 |
| vaihingen | GEM-pub | 26.98 | 33.02 | 26.97 | 26.92 | 26.91 | 30.63 | 0.253 |
| vaihingen | MaskCLIP-pub | 28.42 | 33.92 | 28.42 | 28.37 | 28.05 | 31.74 | 0.170 |
| vaihingen | NACLIP | 31.71 | 37.08 | 31.95 | 31.82 | 31.87 | 35.72 | 0.122 |
| vaihingen | SCLIP-pub | 32.03 | 36.38 | 32.06 | 31.93 | 32.14 | 35.31 | 0.187 |
| vaihingen | SegEarth-OV | 32.51 | 38.87 | 32.76 | 32.63 | 32.83 | 37.08 | 0.190 |
| vaihingen | SegEarth-OV3 | 71.62 | 73.79 | 72.99 | 72.06 | 67.99 | 74.23 | 0.228 |
