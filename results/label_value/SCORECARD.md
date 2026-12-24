# The label value of a published step — scorecard (prereg/predict_label_value.md)

LEV = labelled calibration tiles (lever 1) the older method needs to reach the newer one's published land-cover mIoU on the same evaluation tiles. Mean curve over 3 fair-eval draws × 20 subsamples.

## loveda

| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |
|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | +4.95 | +5.92 | **8** | 8, 5, 9 |
| step | SCLIP-pub → GEM-pub | +2.21 | +4.79 | **4** | 5, 3, 5 |
| step | GEM-pub → ClearCLIP | +0.29 | +5.02 | **<1** | <1, <1, <1 |
| step | ClearCLIP → NACLIP | -0.43 | +5.32 | **0** | 0, 0, 0 |
| step | NACLIP → SegEarth-OV | +4.40 | +4.88 | **17** | 18, 15, 17 |
| step | SegEarth-OV → ConInfer | +0.94 | +4.53 | **2** | 3, 2, 2 |
| step | SegEarth-OV3 → ProC-SAM3 | -0.65 | +1.10 | **0** | 0, 0, 0 |
| control | SegEarth-OV → SegEarth-OV3 | +9.51 | +4.53 | **>200** | >200, >200, >200 |
| lineage | MaskCLIP-pub → SegEarth-OV | +11.41 | +5.92 | **>200** | >200, >200, >200 |

## potsdam

| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |
|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | +6.41 | +5.00 | **>200** | >200, >200, >200 |
| step | SCLIP-pub → GEM-pub | -0.60 | +1.72 | **0** | 0, 0, 0 |
| step | GEM-pub → ClearCLIP | +5.06 | +5.11 | **116** | >200, 69, 98 |
| step | ClearCLIP → NACLIP | -0.92 | +2.94 | **0** | 0, 0, 0 |
| step | NACLIP → SegEarth-OV | +6.78 | +3.21 | **>200** | >200, >200, >200 |
| step | SegEarth-OV → ConInfer | -0.05 | +2.82 | **0** | 0, 7, 0 |
| step | SegEarth-OV3 → ProC-SAM3 | +0.62 | +0.73 | **111** | 139, 200, 38 |
| control | SegEarth-OV → SegEarth-OV3 | +12.60 | +2.82 | **>200** | >200, >200, >200 |
| lineage | MaskCLIP-pub → SegEarth-OV | +16.74 | +5.00 | **>200** | >200, >200, >200 |

## dlrsd

| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |
|---|---|---|---|---|---|
| step | MaskCLIP → SCLIP | +6.75 | +1.99 | **>200** | >200, >200, >200 |
| step | SCLIP → GEM | +0.63 | +2.72 | **41** | 44, 41, 39 |
| step | GEM → ClearCLIP | -0.91 | +2.85 | **0** | 0, 0, 0 |
| step | ClearCLIP → NACLIP | -0.21 | +2.87 | **0** | 0, 0, 0 |
| step | NACLIP → SegEarth-OV | +3.04 | +2.67 | **>200** | >200, >200, >200 |
| control | SegEarth-OV → SegEarth-OV3 | +7.15 | +2.53 | **>200** | >200, >200, >200 |
| lineage | MaskCLIP → SegEarth-OV | +9.31 | +1.99 | **>200** | >200, >200, >200 |

## vaihingen

| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |
|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | +3.62 | +5.51 | **4** | 4, 4, 4 |
| step | SCLIP-pub → GEM-pub | -5.05 | +4.35 | **0** | 0, 0, 0 |
| step | GEM-pub → ClearCLIP | +2.77 | +6.04 | **3** | 3, 3, 3 |
| step | ClearCLIP → NACLIP | +1.96 | +5.44 | **2** | 2, 2, 2 |
| step | NACLIP → SegEarth-OV | +0.80 | +5.36 | **<1** | <1, <1, <1 |
| control | SegEarth-OV → SegEarth-OV3 | +39.11 | +6.35 | **>200** | >200, >200, >200 |
| lineage | MaskCLIP-pub → SegEarth-OV | +4.10 | +5.51 | **4** | 4, 4, 4 |

## uavid

| kind | older → newer | step at A | lever 1 @200 (older) | LEV | per draw |
|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | +3.99 | +6.21 | **3** | 3, 3, 3 |
| step | SCLIP-pub → GEM-pub | +2.25 | +3.21 | **5** | 4, 6, 4 |
| step | GEM-pub → ClearCLIP | +3.22 | +3.60 | **7** | 8, 8, 5 |
| step | ClearCLIP → NACLIP | +0.65 | +3.20 | **1** | 1, 2, 1 |
| step | NACLIP → SegEarth-OV | +4.60 | +2.69 | **>200** | >200, >200, >200 |
| control | SegEarth-OV → SegEarth-OV3 | +18.76 | +2.16 | **>200** | >200, >200, >200 |
| lineage | MaskCLIP-pub → SegEarth-OV | +14.70 | +6.21 | **>200** | >200, >200, >200 |

## Predictions

| | prediction | measured | |
|---|---|---|---|
| L1 ⭐ | ≥ half of positive steps have LEV ≤ 200 | 8 of 12 | ✅ |
| L2 | median LEV of those ≤ 50 | 12 | ✅ |
| L3 | backbone gap LEV > 200 on all 3 | 3 of 3 | ✅ |
| L4 | lineage MaskCLIP → SegEarth-OV LEV > 200 on all 3 | 3 of 3 | ✅ |

**Branch:** L1, L2, L3 hold → half of the published steps are worth fewer labelled tiles than the fair-eval budget.

## v2 predictions — Vaihingen and UAVid (prereg/predict_label_value_v2.md)

| | prediction | measured | |
|---|---|---|---|
| L5 | ≥ half of positive V+U steps have LEV ≤ 200 | 8 of 9 | ✅ |
| L6 ⭐ | median LEV of those ≤ 50 | 3 | ✅ |
| L7 | backbone gap > 200 on both | 2 of 2 | ✅ |
| L8 ⭐ | pooled over 5 datasets: ≥ half ≤ 200 AND median ≤ 50 | 16 of 21, median 4 | ✅ |
