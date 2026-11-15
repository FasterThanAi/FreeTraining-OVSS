# Classes never labelled at 25 tiles — scorecard (generated)

Pre-registration: `prereg/predict_revision_gpu2.md` (part V). Differences against the reference (scales and thresholds on the labelled classes, no network), IoU, mean of three draws, 95% scene intervals.

| | prediction | measured | |
|---|---|---|---|
| V1 ⭐ | 25 tiles, third unit: keep − ref ≥ −1.0 on unlabelled classes, ≥ 4 of 5 | love +1.67 [+0.94, +2.44]; pots -0.58 [-0.95, -0.24]; vaih -0.22 [-0.41, -0.08]; uavi -8.21 [-9.84, -6.07]; dlrs -0.14 [-1.18, +1.15] | ✅ |
| V2 | third unit: keep − ref on labelled ≥ +1.0, interval > 0, ≥ 4 of 5 | love +5.03 [+3.81, +6.23]; pots +7.38 [+6.31, +8.49]; vaih +6.01 [+5.08, +6.92]; uavi -12.26 [-14.36, -10.32]; dlrs -3.70 [-5.22, -2.36] | ⛔ |
| V3 | third unit: land-cover keep − ref > 0, interval > 0, ≥ 4 of 5 | love +3.91 [+3.06, +4.72]; pots +4.20 [+3.52, +4.91]; vaih +3.52 [+2.93, +4.08]; uavi -10.91 [-12.75, -8.97]; dlrs -2.44 [-3.54, -1.39] | ⛔ |
| V4 ⭐ | near-synonym unit: the labelled partner loses ≥ 5 IoU under keep, ≥ 3 of 5 | love barren +13.57 [+9.79, +17.24]; pots tree +2.39 [+1.47, +3.31]; vaih grass +3.13 [+2.23, +3.91]; uavi tree -35.72 [-41.50, -30.02]; dlrs mobile home +0.00 [+0.00, +0.00] | ⛔ |
| V5 ⭐ | near-synonym unit, gate: gate − ref ≥ −1.0 on the partner and on the held class, ≥ 4 of 5 | love +13.02 [+9.28, +16.80] / -1.19 [-1.93, -0.54]; pots +3.07 [+2.32, +3.94] / +0.27 [-0.02, +0.53]; vaih +3.21 [+2.56, +3.78] / +0.01 [+0.01, +0.01]; uavi -0.26 [-1.00, +0.46] / +0.17 [+0.08, +0.29]; dlrs +0.00 [+0.00, +0.00] / +0.03 [-0.03, +0.13] | ✅ |
| V6 | third unit: gate land-cover ≥ keep − 0.5, ≥ 4 of 5 | love -0.61; pots +0.35; vaih +0.11; uavi +10.76; dlrs +1.88 | ✅ |

## Unit third

| dataset | unlabelled | rule | unlabelled | labelled | land-cover | partner |
|---|---|---|---|---|---|---|
| loveda | road, forest | U_keep | +1.67 [+0.94, +2.44] | +5.03 [+3.81, +6.23] | +3.91 [+3.06, +4.72] |  |
| loveda | road, forest | U_naive | -24.27 [-26.01, -22.32] | +5.36 [+4.00, +6.77] | -4.52 [-5.57, -3.34] |  |
| loveda | road, forest | U_gate | -0.14 [-0.25, -0.05] | +5.02 [+3.82, +6.20] | +3.30 [+2.50, +4.09] |  |
| potsdam | building, car | U_keep | -0.58 [-0.95, -0.24] | +7.38 [+6.31, +8.49] | +4.20 [+3.52, +4.91] |  |
| potsdam | building, car | U_naive | -24.07 [-26.28, -21.33] | +3.99 [+2.60, +5.41] | -7.24 [-8.51, -5.72] |  |
| potsdam | building, car | U_gate | +0.14 [+0.08, +0.24] | +7.49 [+6.39, +8.62] | +4.55 [+3.87, +5.23] |  |
| vaihingen | building, car | U_keep | -0.22 [-0.41, -0.08] | +6.01 [+5.08, +6.92] | +3.52 [+2.93, +4.08] |  |
| vaihingen | building, car | U_naive | -35.83 [-38.55, -32.58] | +2.35 [+1.14, +3.59] | -12.92 [-14.52, -11.16] |  |
| vaihingen | building, car | U_gate | +0.01 [-0.16, +0.13] | +6.03 [+5.12, +6.92] | +3.62 [+3.05, +4.18] |  |
| uavid | road, vegetation | U_keep | -8.21 [-9.84, -6.07] | -12.26 [-14.36, -10.32] | -10.91 [-12.75, -8.97] |  |
| uavid | road, vegetation | U_naive | -17.28 [-20.72, -15.30] | +5.95 [+3.12, +8.28] | -1.79 [-4.45, -0.14] |  |
| uavid | road, vegetation | U_gate | +0.01 [+0.00, +0.02] | -0.23 [-0.61, +0.20] | -0.15 [-0.40, +0.13] |  |
| dlrsd | bare soil, chaparral, field, pavement, ship, water | U_keep | -0.14 [-1.18, +1.15] | -3.70 [-5.22, -2.36] | -2.44 [-3.54, -1.39] |  |
| dlrsd | bare soil, chaparral, field, pavement, ship, water | U_naive | -2.99 [-4.94, -0.84] | +3.98 [+2.39, +5.56] | +1.52 [+0.07, +2.97] |  |
| dlrsd | bare soil, chaparral, field, pavement, ship, water | U_gate | -0.09 [-0.47, +0.28] | -0.82 [-2.11, +0.34] | -0.56 [-1.41, +0.19] |  |

## Unit syn

| dataset | unlabelled | rule | unlabelled | labelled | land-cover | partner |
|---|---|---|---|---|---|---|
| loveda | agricultural | U_keep | -0.44 [-1.38, +0.64] | +5.57 [+4.19, +6.92] | +4.57 [+3.39, +5.75] | +13.57 [+9.79, +17.24] |
| loveda | agricultural | U_naive | -46.32 [-50.12, -42.13] | +6.69 [+5.43, +7.92] | -2.15 [-3.37, -0.85] |  |
| loveda | agricultural | U_gate | -1.19 [-1.93, -0.54] | +6.43 [+5.09, +7.66] | +5.16 [+4.01, +6.24] | +13.02 [+9.28, +16.80] |
| potsdam | grass | U_keep | +0.80 [-0.38, +1.89] | +1.80 [+1.17, +2.40] | +1.60 [+0.98, +2.19] | +2.39 [+1.47, +3.31] |
| potsdam | grass | U_naive | -5.14 [-7.08, -3.11] | +2.92 [+1.98, +3.78] | +1.31 [+0.31, +2.26] |  |
| potsdam | grass | U_gate | +0.27 [-0.02, +0.53] | +1.92 [+1.34, +2.48] | +1.59 [+1.12, +2.04] | +3.07 [+2.32, +3.94] |
| vaihingen | tree | U_keep | +0.83 [+0.39, +1.43] | +2.36 [+1.99, +2.81] | +2.06 [+1.72, +2.45] | +3.13 [+2.23, +3.91] |
| vaihingen | tree | U_naive | -13.41 [-15.60, -11.33] | +1.88 [+1.48, +2.36] | -1.17 [-1.83, -0.48] |  |
| vaihingen | tree | U_gate | +0.01 [+0.01, +0.01] | +2.41 [+2.07, +2.80] | +1.93 [+1.66, +2.24] | +3.21 [+2.56, +3.78] |
| uavid | vegetation | U_keep | -11.66 [-14.53, -8.16] | -5.82 [-7.36, -4.60] | -6.80 [-8.43, -5.27] | -35.72 [-41.50, -30.02] |
| uavid | vegetation | U_naive | -25.69 [-32.49, -20.40] | +7.40 [+5.67, +8.77] | +1.88 [-0.47, +3.64] |  |
| uavid | vegetation | U_gate | +0.17 [+0.08, +0.29] | +1.28 [+0.42, +1.64] | +1.09 [+0.37, +1.40] | -0.26 [-1.00, +0.46] |
| dlrsd | buildings | U_keep | -0.94 [-1.63, -0.22] | +1.82 [+1.17, +2.53] | +1.66 [+1.04, +2.34] | +0.00 [+0.00, +0.00] |
| dlrsd | buildings | U_naive | +0.14 [-0.91, +1.19] | +1.79 [+1.10, +2.50] | +1.69 [+1.04, +2.37] |  |
| dlrsd | buildings | U_gate | +0.03 [-0.03, +0.13] | +1.79 [+1.13, +2.51] | +1.69 [+1.07, +2.37] | +0.00 [+0.00, +0.00] |
