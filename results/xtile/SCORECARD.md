# Cross-tile attention for SAM 3: scorecard (prereg/predict_xtile_attn.md)

| dataset | tiles | groups | gates | a | k | k12 | kf | ke | c | (f) |
|---|---|---|---|---|---|---|---|---|---|---|
| loveda | 1236 | 102 | ✅ | 47.80 / 47.76 | 48.95 / 48.44 | 48.58 / 48.28 | 49.21 / 49.18 | 49.89 / 47.86 | 48.47 / 45.50 | 46.28 / 44.77 |
| potsdam | 2016 | 14 | ✅ | 66.05 / 57.87 | 67.57 / 59.21 | 67.55 / 59.19 | 66.22 / 58.10 | 66.91 / 58.60 | 71.11 / 62.07 |  |
| vaihingen | 398 | 17 | ✅ | 71.62 / 60.75 | 72.91 / 61.85 | 72.43 / 61.51 | 70.73 / 60.24 | 73.29 / 62.05 | 75.13 / 63.54 |  |

*(real-class mIoU / full mIoU)*

| | prediction | measured | |
|---|---|---|---|
| K1 | LoveDA k − a > 0, CI > 0 (real-class) | +1.15 [+0.45, +1.84] | ✅ |
| K2 | k − kf > 0, CI > 0, on ≥ 2 of 3 | 2 of 3: loveda -0.26 [-1.09, +0.57]; potsdam +1.35 [+0.54, +2.17]; vaihingen +2.18 [+1.39, +2.97] | ✅ |
| K3 | k − ke > 0, CI > 0, on ≥ 2 of 3 | 0 of 3: loveda -0.94 [-2.42, +0.54]; potsdam +0.66 [-1.25, +2.58]; vaihingen -0.37 [-1.10, +0.35] | ⛔ |
| K4 | Potsdam AND Vaihingen k − a > 0, CI > 0 | Potsdam +1.52 [+1.08, +1.96]; Vaihingen +1.29 [+0.39, +2.19] | ✅ |
| K5 | LoveDA k − c > 0, CI > 0 (beats the 2048 window at native scale) | +0.48 [-0.75, +1.71] | ⛔ |
| K6 | LoveDA full mIoU: k − a > c − a | +0.68 vs -2.26 | ✅ |

**Branch:** K1 ✅ K2 ✅: at native scale, attention to the neighbours' tokens gives LoveDA the context gain the window lost to resolution. Next: the spillover hazard under its own pre-registration.
