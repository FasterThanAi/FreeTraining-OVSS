# Arm N at 2000 resamples — convergence (prereg/predict_calibration_draws.md A3)

2000 resamples per cell (row 0 the identity). 200+ printed as 201.

| step | LEV 400 / 2000 | 95% at 400 | 95% at 2000 | inside MC range (lo/hi) |
|---|---|---|---|---|
| loveda MaskCLIP-pub → SCLIP-pub | 9 / 9 | [6, 14] | [6, 15] | ✅/✅ |
| loveda SCLIP-pub → GEM-pub | 5 / 5 | [4, 6] | [4, 6] | ✅/✅ |
| loveda GEM-pub → ClearCLIP | 1 / 1 | [0, 1] | [0, 1] | ✅/✅ |
| loveda NACLIP → SegEarth-OV | 18 / 18 | [11, 30] | [11, 32] | ✅/✅ |
| loveda SegEarth-OV → ConInfer | 14 / 14 | [7, 111] | [7, 54] | ✅/✅ |
| potsdam MaskCLIP-pub → SCLIP-pub | 201 / 201 | [201, 201] | [201, 201] | ✅/✅ |
| potsdam GEM-pub → ClearCLIP | 111 / 111 | [35, 201] | [33, 201] | ✅/✅ |
| potsdam NACLIP → SegEarth-OV | 201 / 201 | [201, 201] | [201, 201] | ✅/✅ |
| potsdam SegEarth-OV → ConInfer | 56 / 56 | [9, 201] | [9, 201] | ✅/✅ |
| potsdam SegEarth-OV3 → ProC-SAM3 | 62 / 62 | [34, 165] | [32, 141] | ✅/⛔ |
| vaihingen MaskCLIP-pub → SCLIP-pub | 4 / 4 | [3, 4] | [3, 4] | ✅/✅ |
| vaihingen GEM-pub → ClearCLIP | 3 / 3 | [2, 3] | [2, 3] | ✅/✅ |
| vaihingen ClearCLIP → NACLIP | 2 / 2 | [2, 2] | [2, 2] | ✅/✅ |
| vaihingen NACLIP → SegEarth-OV | 1 / 1 | [0, 1] | [0, 1] | ✅/✅ |
| uavid MaskCLIP-pub → SCLIP-pub | 3 / 3 | [2, 4] | [2, 4] | ✅/✅ |
| uavid SCLIP-pub → GEM-pub | 5 / 5 | [3, 201] | [3, 99] | ✅/✅ |
| uavid GEM-pub → ClearCLIP | 7 / 7 | [4, 201] | [4, 201] | ⛔/✅ |
| uavid ClearCLIP → NACLIP | 2 / 2 | [1, 3] | [1, 3] | ✅/✅ |
| uavid NACLIP → SegEarth-OV | 201 / 201 | [201, 201] | [201, 201] | ✅/✅ |
| dlrsd MaskCLIP → SCLIP | 201 / 201 | [201, 201] | [201, 201] | ✅/✅ |
| dlrsd SCLIP → GEM | 42 / 42 | [40, 45] | [40, 45] | ✅/✅ |
| dlrsd NACLIP → SegEarth-OV | 201 / 201 | [201, 201] | [201, 201] | ✅/✅ |

| | prediction | measured | |
|---|---|---|---|
| B1 | every point price identical to arm N at 400 | 22 of 22 | ✅ |
| B2 | endpoints inside the 400-resample Monte Carlo range | 42 of 44 | ✅ |
| B3 | pooled-median 97.5th ≤ 50 and 19 of 22 ahead | 24; 19 of 22 | ✅ |

**Branch: B1–B3 ✅ → intervals stay at 400; the 2000-resample check is reported beside them.**
