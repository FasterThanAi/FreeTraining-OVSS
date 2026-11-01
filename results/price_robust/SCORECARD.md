# Price robustness — scorecard (prereg/predict_price_robustness.md)

Datasets: loveda, potsdam, vaihingen, uavid, dlrsd; items: P-ctx, U-word, V-ctx. Intervals: 95% scene bootstrap of the evaluation tiles, given the three recorded calibration draws.

## Steps

| dataset | older → newer | step | LEV | 95% | bracket | gap @200 [95%] | px / cal tile |
|---|---|---|---|---|---|---|---|
| loveda | MaskCLIP-pub → SCLIP-pub (step) | +4.95 | **8** | [6, 14] | 5–10 | +3.82 [+3.53, +4.10] | 1.03 M |
| loveda | SCLIP-pub → GEM-pub (step) | +2.21 | **4** | [4, 5] | 0–5 | +2.44 [+2.27, +2.62] | 1.03 M |
| loveda | GEM-pub → ClearCLIP (step) | +0.29 | **<1** | [<1, <1] | 0–5 | +0.59 [+0.44, +0.73] | 1.03 M |
| loveda | ClearCLIP → NACLIP (step) | -0.43 | **0** | [0, 0] | 0–0 | -0.86 [-0.98, -0.76] | 1.03 M |
| loveda | NACLIP → SegEarth-OV (step) | +4.40 | **17** | [13, 23] | 10–25 | +4.05 [+3.93, +4.19] | 1.03 M |
| loveda | SegEarth-OV → ConInfer (step) | +0.94 | **2** | [<1, 4] | 0–5 | -1.71 [-2.59, -0.85] | 1.03 M |
| loveda | SegEarth-OV3 → ProC-SAM3 (step) | -0.65 | **0** | [0, 0] | 0–0 | -0.44 [-0.75, -0.16] | 1.03 M |
| loveda | SegEarth-OV → SegEarth-OV3 (control) | +9.51 | **>200** | [>200, >200] | 200–>200 | +6.09 [+5.37, +6.64] | 1.03 M |
| potsdam | MaskCLIP-pub → SCLIP-pub (step) | +6.41 | **>200** | [>200, >200] | 200–>200 | +3.13 [+2.44, +3.84] | 0.24 M |
| potsdam | SCLIP-pub → GEM-pub (step) | -0.60 | **0** | [0, 0] | 0–0 | +2.79 [+2.49, +3.08] | 0.24 M |
| potsdam | GEM-pub → ClearCLIP (step) | +5.06 | **116** | [36, >200] | 100–200 | +2.89 [+2.68, +3.08] | 0.24 M |
| potsdam | ClearCLIP → NACLIP (step) | -0.92 | **0** | [0, 0] | 0–0 | -0.66 [-0.88, -0.40] | 0.24 M |
| potsdam | NACLIP → SegEarth-OV (step) | +6.78 | **>200** | [>200, >200] | 200–>200 | +6.39 [+6.12, +6.69] | 0.24 M |
| potsdam | SegEarth-OV → ConInfer (step) | -0.05 | **0** | [0, 6] | 0–0 | -0.56 [-1.40, +0.32] | 0.24 M |
| potsdam | SegEarth-OV3 → ProC-SAM3 (step) | +0.62 | **111** | [48, >200] | 100–200 | -0.23 [-0.62, +0.12] | 0.24 M |
| potsdam | SegEarth-OV → SegEarth-OV3 (control) | +12.60 | **>200** | [>200, >200] | 200–>200 | +10.51 [+9.67, +11.36] | 0.24 M |
| vaihingen | MaskCLIP-pub → SCLIP-pub (step) | +3.62 | **4** | [3, 4] | 0–5 | +2.46 [+1.88, +2.98] | 0.24 M |
| vaihingen | SCLIP-pub → GEM-pub (step) | -5.05 | **0** | [0, 0] | 0–0 | -3.36 [-3.93, -2.70] | 0.24 M |
| vaihingen | GEM-pub → ClearCLIP (step) | +2.77 | **3** | [2, 3] | 0–5 | +2.18 [+1.64, +2.57] | 0.24 M |
| vaihingen | ClearCLIP → NACLIP (step) | +1.96 | **2** | [2, 3] | 0–5 | +1.88 [+1.61, +2.21] | 0.24 M |
| vaihingen | NACLIP → SegEarth-OV (step) | +0.80 | **<1** | [<1, 2] | 0–5 | +1.79 [+1.32, +2.22] | 0.24 M |
| vaihingen | SegEarth-OV → SegEarth-OV3 (control) | +39.11 | **>200** | [>200, >200] | 200–>200 | +34.93 [+33.50, +36.46] | 0.24 M |
| uavid | MaskCLIP-pub → SCLIP-pub (step) | +3.99 | **3** | [2, 5] | 0–5 | +0.98 [-0.65, +1.93] | 8.49 M |
| uavid | SCLIP-pub → GEM-pub (step) | +2.25 | **5** | [3, >200] | 0–5 | +2.64 [+1.56, +3.63] | 8.49 M |
| uavid | GEM-pub → ClearCLIP (step) | +3.22 | **7** | [4, >200] | 5–10 | +2.81 [+2.01, +3.65] | 8.49 M |
| uavid | ClearCLIP → NACLIP (step) | +0.65 | **1** | [<1, 3] | 0–5 | +0.14 [-0.13, +0.88] | 8.49 M |
| uavid | NACLIP → SegEarth-OV (step) | +4.60 | **>200** | [>200, >200] | 200–>200 | +4.08 [+3.36, +4.61] | 8.49 M |
| uavid | SegEarth-OV → SegEarth-OV3 (control) | +18.76 | **>200** | [>200, >200] | 200–>200 | +17.62 [+16.45, +19.83] | 8.49 M |
| dlrsd | MaskCLIP → SCLIP (step) | +6.75 | **>200** | [>200, >200] | 200–>200 | +7.48 [+7.22, +7.75] | 0.07 M |
| dlrsd | SCLIP → GEM (step) | +0.63 | **41** | [39, 43] | 25–50 | +0.76 [+0.64, +0.88] | 0.07 M |
| dlrsd | GEM → ClearCLIP (step) | -0.91 | **0** | [0, 0] | 0–0 | -0.89 [-1.01, -0.79] | 0.07 M |
| dlrsd | ClearCLIP → NACLIP (step) | -0.21 | **0** | [0, 0] | 0–0 | -0.41 [-0.53, -0.27] | 0.07 M |
| dlrsd | NACLIP → SegEarth-OV (step) | +3.04 | **>200** | [>200, >200] | 200–>200 | +2.91 [+2.72, +3.08] | 0.07 M |
| dlrsd | SegEarth-OV → SegEarth-OV3 (control) | +7.15 | **>200** | [>200, >200] | 200–>200 | +6.21 [+5.52, +6.97] | 0.07 M |

## Free choices

| item | dataset | gain | price | 95% | bracket | gain 95% |
|---|---|---|---|---|---|---|
| P-ctx | potsdam | +5.04 | **>200** | [>200, >200] | 200–>200 | [+4.62, +5.47] |
| U-word | uavid | +4.30 | **>200** | [>200, >200] | 200–>200 | [+2.49, +5.90] |
| V-ctx | vaihingen | +3.51 | **>200** | [>200, >200] | 200–>200 | [+2.62, +4.31] |

## Does the published threshold fire? (share of evaluation pixels it sends to the catch-all)

| dataset | ClearCLIP | ConInfer | GEM | GEM-pub | MaskCLIP | MaskCLIP-pub | NACLIP | ProC-SAM3 | SCLIP | SCLIP-pub | SegEarth-OV | SegEarth-OV3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loveda | 14.18% | 23.07% | — | 17.26% | — | 45.07% | 16.75% | 0.47% | — | 25.43% | 31.01% | 38.92% |
| potsdam | 0.00% | 0.00% | — | 0.00% | — | 0.00% | 0.00% | 4.77% | — | 0.00% | 0.00% | 5.75% |
| vaihingen | 0.00% | — | — | 0.00% | — | 0.00% | 0.00% | — | — | 0.00% | 0.00% | 7.83% |
| uavid | 9.68% | — | — | 2.32% | — | 34.27% | 10.22% | — | — | 16.97% | 7.52% | 16.46% |
| dlrsd | 0.00% | — | 0.00% | — | 0.06% | — | 0.01% | — | 0.00% | — | 0.03% | 6.26% |

## Units

| dataset | labelled px per calibration tile | ground area per tile |
|---|---|---|
| loveda | 1.029 M | 9.260 ha |
| potsdam | 0.241 M | 0.060 ha |
| vaihingen | 0.237 M | 0.192 ha |
| uavid | 8.488 M | — (oblique) |
| dlrsd | 0.066 M | 0.590 ha |

Median price of the steps ≤ 200 in labelled pixels: **6.19 M px** (in tiles: 3.8).

## Predictions

| | prediction | measured | |
|---|---|---|---|
| B1 ⭐ | 97.5th pct of the pooled median LEV (21 positive steps, inf counted as > 200) ≤ 50 | point 7.2, 97.5th 15 (median of the ≤ 200 steps: 3.8) | ✅ |
| B2 | median upper grid bracket of steps ≤ 200 is ≤ 25 | 5 | ✅ |
| B3 ⭐ | newer ahead at n = 200 (interval > 0) on ≥ half of positive steps | 17 of 21 | ✅ |
| B4 | every free choice: 2.5th pct price > 200 | P-ctx ✅, U-word ✅, V-ctx ✅ | ✅ |
| B5 | Vaihingen/Potsdam CLIP-family thresholds fire on < 1% | max 0.00% | ✅ |

**Branches:** B1 and B3 hold: headline unchanged; every price printed with its interval and the equal-budget gap; B5 holds: mark the Vaihingen/Potsdam CLIP prices (published threshold inert).
