# Prices with calibration-draw uncertainty; LoveDA with spatial units — scorecard
(prereg/predict_calibration_draws.md)

Arm N datasets: loveda, potsdam, vaihingen, uavid, dlrsd; draws per dataset: loveda 10 (3 recorded), potsdam 10 (3 recorded), vaihingen 10 (3 recorded), uavid 10 (3 recorded), dlrsd 10 (3 recorded)

## Arm N — 10 draws, nested bootstrap

| dataset | older → newer | step | LEV | conditional 95% | nested 95% | gap @200 nested 95% |
|---|---|---|---|---|---|---|
| loveda | MaskCLIP-pub → SCLIP-pub | +4.91 | **9** | [7, 10] | [6, 14] | +3.89 [+3.60, +4.13] |
| loveda | SCLIP-pub → GEM-pub | +2.26 | **5** | [4, 5] | [4, 6] | +2.48 [+2.27, +2.69] |
| loveda | GEM-pub → ClearCLIP | +0.29 | **<1** | [<1, <1] | [<1, <1] | +0.54 [+0.39, +0.70] |
| loveda | NACLIP → SegEarth-OV | +4.37 | **18** | [15, 24] | [11, 30] | +4.03 [+3.90, +4.19] |
| loveda | SegEarth-OV → ConInfer | +3.67 | **14** | [9, 30] | [7, 111] | +1.54 [+0.99, +2.13] |
| potsdam | MaskCLIP-pub → SCLIP-pub | +6.54 | **>200** | [>200, >200] | [>200, >200] | +3.06 [+2.61, +3.53] |
| potsdam | GEM-pub → ClearCLIP | +5.12 | **111** | [42, >200] | [35, >200] | +2.94 [+2.77, +3.11] |
| potsdam | NACLIP → SegEarth-OV | +6.78 | **>200** | [>200, >200] | [>200, >200] | +6.36 [+6.13, +6.59] |
| potsdam | SegEarth-OV → ConInfer | +2.76 | **56** | [14, >200] | [9, >200] | +2.22 [+1.44, +3.05] |
| potsdam | SegEarth-OV3 → ProC-SAM3 | +0.60 | **62** | [42, 105] | [34, 165] | -0.25 [-0.57, +0.06] |
| vaihingen | MaskCLIP-pub → SCLIP-pub | +3.62 | **4** | [3, 4] | [3, 4] | +2.48 [+2.03, +2.77] |
| vaihingen | GEM-pub → ClearCLIP | +2.77 | **3** | [2, 3] | [2, 3] | +2.18 [+1.79, +2.47] |
| vaihingen | ClearCLIP → NACLIP | +1.96 | **2** | [2, 2] | [2, 2] | +1.88 [+1.67, +2.12] |
| vaihingen | NACLIP → SegEarth-OV | +0.80 | **<1** | [<1, 1] | [<1, 1] | +1.80 [+1.45, +2.15] |
| uavid | MaskCLIP-pub → SCLIP-pub | +3.99 | **3** | [2, 4] | [2, 4] | +0.98 [-0.31, +1.83] |
| uavid | SCLIP-pub → GEM-pub | +2.25 | **5** | [3, 16] | [3, >200] | +2.64 [+1.82, +3.32] |
| uavid | GEM-pub → ClearCLIP | +3.22 | **7** | [5, >200] | [4, >200] | +2.81 [+2.10, +3.35] |
| uavid | ClearCLIP → NACLIP | +0.65 | **2** | [1, 3] | [<1, 3] | +0.14 [-0.05, +0.73] |
| uavid | NACLIP → SegEarth-OV | +4.60 | **>200** | [>200, >200] | [>200, >200] | +4.08 [+3.59, +4.42] |
| dlrsd | MaskCLIP → SCLIP | +6.75 | **>200** | [>200, >200] | [>200, >200] | +7.45 [+7.21, +7.71] |
| dlrsd | SCLIP → GEM | +0.63 | **42** | [41, 43] | [40, 45] | +0.72 [+0.61, +0.83] |
| dlrsd | NACLIP → SegEarth-OV | +3.05 | **>200** | [>200, >200] | [>200, >200] | +3.01 [+2.88, +3.16] |

## loveda_sblock (10 new draws, evaluation tiles per draw 1465, 1465, 1454, 1468, 1467, 1459, 1466, 1469, 1461, 1462)

| older → newer | step | LEV | nested 95% | arm N LEV |
|---|---|---|---|---|
| MaskCLIP-pub → SCLIP-pub | +4.79 | **8** | [6, 10] | 9 |
| SCLIP-pub → GEM-pub | +2.27 | **5** | [4, 6] | 5 |
| GEM-pub → ClearCLIP | +0.27 | **<1** | [<1, <1] | <1 |
| NACLIP → SegEarth-OV | +4.38 | **20** | [13, 65] | 18 |
| SegEarth-OV → ConInfer | +3.62 | **13** | [7, 49] | 14 |

## loveda_scomp (10 new draws, evaluation tiles per draw 1315, 1048, 1353, 1027, 1047, 1016, 1384, 1354, 1349, 1330)

| older → newer | step | LEV | nested 95% | arm N LEV |
|---|---|---|---|---|
| MaskCLIP-pub → SCLIP-pub | +4.88 | **>200** | [11, >200] | 9 |
| SCLIP-pub → GEM-pub | +2.47 | **15** | [4, >200] | 5 |
| GEM-pub → ClearCLIP | +0.29 | **<1** | [<1, 4] | <1 |
| NACLIP → SegEarth-OV | +4.33 | **>200** | [76, >200] | 18 |
| SegEarth-OV → ConInfer | +3.79 | **>200** | [14, >200] | 14 |

## Predictions

| | prediction | measured | |
|---|---|---|---|
| N1 ⭐ | pooled median over all positive steps: point ≤ 15 and nested 97.5th ≤ 50 | point 12, nested 97.5th 22 (22 steps; median of the ≤ 200: 5) | ✅ |
| N2 | steps ≤ 200 tiles | 17 of 22 (bar 15) | ✅ |
| N3 | median width ratio nested / conditional ≥ 1.2 | 1.51 over 13 finite intervals | ✅ |
| N4 | newer ahead at n = 200, nested interval > 0 | 19 of 22 (bar 15) | ✅ |
| S1 ⭐ | loveda_sblock: LoveDA positive steps ≤ 200 ≥ 4 and median ≤ 2 × arm N | 5 of 5, median 8 (arm N 9) | ✅ |
| S2 | loveda_scomp: LoveDA positive steps ≤ 200 ≥ 3 | 2 of 5, median 8 (arm N 9) | ⛔ |
| S3 | LoveDA DEFF of SegEarth-OV3 over spatial 4×4 blocks ≥ 2 | 4.62 (id blocks 8.24; 175 blocks) | ✅ |
| S4 | LoveDA steps tile- but not scene-significant: |spatial − id-block| ≤ 2 | 0 spatial vs 1 id-block | ✅ |
| P1 (A1) | LoveDA pair verdicts unchanged under spatial units | see pairs_loveda/SCORECARD.md: 4 of 4 | ✅ |

**Branches:** N1 ✅ → nested intervals replace the conditional ones; headline wording stands; S1 ✅ → LoveDA prices stand; the split is described as tile-random with S-block as the spatial check; S3/S4 → LoveDA DEFF and resolvability numbers are replaced by the spatial-block ones.
