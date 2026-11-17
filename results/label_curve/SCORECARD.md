# Revision GPU runs — scorecard (generated)

Pre-registration: `prereg/predict_revision_gpu.md`. Land-cover mIoU, mean of three draws, 95% scene intervals. "—": not scored yet.

| | prediction | measured | |
|---|---|---|---|
| L1 ⭐ (50) | FS − P_C interval > 0 on ≥ 4 of 5 at 50 | love n/a; pots n/a; vaih n/a; uavi n/a; dlrs n/a | — |
| L1 ⭐ (100) | FS − P_C interval > 0 on ≥ 4 of 5 at 100 | love n/a; pots n/a; vaih n/a; uavi n/a; dlrs n/a | — |
| L2 | FS − P_C interval > 0 on ≥ 4 of 5 at 15 | love n/a; pots n/a; vaih n/a; uavi n/a; dlrs n/a | — |
| L3 | FS within 2.0 of max(tuned, network) at 10/15/50/100, ≥ 4 of 5 each | n10 5 of 5 | — |
| L4 ⭐ | FD − FS interval > 0 at 200 on ≥ 3 of 5 | love n/a; pots n/a; vaih n/a; uavi n/a; dlrs n/a | — |
| L5 | FD − FS ≥ −0.5 at 25 on ≥ 4 of 5 | love n/a; pots n/a; vaih n/a; uavi n/a; dlrs n/a | — |
| L6 | FS(n) − FS(previous) ≥ −0.5 at every step, ≥ 4 of 5 | not all budgets scored | — |
| X1 ⭐ | regions, 25: FS − P_C ≥ +1.0, interval > 0 | -1.80 [-2.72, -0.85] | ⛔ |
| X2 | regions: FS − P_A interval > 0 at 25 and 200 | -3.41 [-4.53, -2.30]; -1.58 [-2.91, -0.25] | ⛔ |
| X3 | regions, 25: FS − P_A below the random-split value | -3.41 [-4.53, -2.30] vs +4.73 | ✅ |
| D1 ⭐ | 10 draws, 25 tiles: two-level interval of FS − P_C > 0 on ≥ 4 of 5 | love +4.41 [+2.44, +6.39]; pots +4.98 [+4.06, +5.90]; vaih +4.73 [+4.09, +5.39]; uavi +1.96 [+1.42, +2.29]; dlrs +3.18 [+1.26, +5.22] | ✅ |
| D2 | FS > P_C on ≥ 45 of 50 dataset-draws | 48 of 50 | ✅ |
| D3 | the 10-draw mean lies inside the 3-draw scene interval on ≥ 4 of 5 | 5 of 5 | ✅ |
| T3 | textual inversion, ten support tiles | not run | — |
| T4 ⭐ | textual inversion, ten support tiles | not run | — |
| T5 | textual inversion, ten support tiles | not run | — |
| T1 | TI gain, mean of 3 support draws, within 1.0 of the recorded draw, ≥ 2 of 3 | love +0.72; pots +0.05; vaih -0.13 | ✅ |
| T2 | (FS − P_A) − (H_A − Z_A), 3 support draws, interval > 0, ≥ 2 of 3 | love +5.59 [+4.44, +6.59]; pots +2.27 [+1.48, +3.13]; vaih +1.54 [+0.87, +2.25] | ✅ |

## Label curve (gain over zero labels)

| dataset | n | tuned | network alone | fused | full-pool fused | fused − tuned | fused − network | full-pool − fused | alpha per draw |
|---|---|---|---|---|---|---|---|---|---|
| loveda | 5 | -3.09 [-4.11, -1.98] | -8.01 [-9.62, -6.30] | -3.19 [-4.18, -2.17] | n/a | -0.10 [-0.41, +0.22] | +4.82 [+3.25, +6.38] | n/a | [None, None, None] |
| loveda | 10 | -3.80 [-4.84, -2.75] | -1.27 [-2.88, +0.41] | -2.52 [-3.48, -1.53] | -2.41 [-3.36, -1.43] | +1.28 [+0.84, +1.76] | -1.25 [-2.86, +0.20] | +0.11 [+0.04, +0.19] | [0.0, 0.25, 0.0] |
| loveda | 15 | -1.12 [-2.00, -0.12] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| loveda | 25 | -0.79 [-1.81, +0.23] | +5.56 [+4.06, +7.07] | +4.73 [+3.65, +5.88] | n/a | +5.53 [+4.41, +6.60] | -0.83 [-1.93, +0.23] | n/a | [None, None, None] |
| loveda | 50 | +1.02 [+0.21, +1.87] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| loveda | 100 | +1.21 [+0.33, +2.15] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| loveda | 200 | +1.51 [+0.64, +2.46] | +12.93 [+11.40, +14.36] | +13.60 [+12.22, +14.96] | n/a | +12.09 [+10.85, +13.25] | +0.67 [-0.06, +1.36] | n/a | [None, None, None] |
| potsdam | 5 | +4.02 [+3.15, +4.77] | -7.90 [-9.77, -5.92] | +4.77 [+3.91, +5.55] | n/a | +0.76 [+0.54, +1.01] | +12.67 [+10.84, +14.22] | n/a | [None, None, None] |
| potsdam | 10 | +5.49 [+4.74, +6.27] | -2.29 [-4.07, -0.38] | +6.32 [+5.55, +7.14] | +6.42 [+5.68, +7.19] | +0.83 [+0.56, +1.13] | +8.62 [+7.02, +10.22] | +0.09 [-0.05, +0.24] | [0.0, 0.25, 0.0] |
| potsdam | 15 | +5.63 [+4.89, +6.34] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| potsdam | 25 | +5.14 [+4.33, +5.91] | +5.69 [+4.08, +7.28] | +10.56 [+9.48, +11.64] | n/a | +5.42 [+4.43, +6.33] | +4.87 [+3.91, +5.93] | n/a | [None, None, None] |
| potsdam | 50 | +5.32 [+4.57, +6.01] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| potsdam | 100 | +6.55 [+5.86, +7.14] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| potsdam | 200 | +5.98 [+5.20, +6.69] | +12.90 [+11.40, +14.46] | +14.57 [+13.28, +16.02] | n/a | +8.59 [+7.48, +9.69] | +1.67 [+1.03, +2.32] | n/a | [None, None, None] |
| vaihingen | 5 | +0.90 [+0.02, +1.76] | -7.66 [-9.19, -6.04] | +2.87 [+1.75, +3.96] | n/a | +1.97 [+1.41, +2.53] | +10.53 [+9.20, +11.73] | n/a | [None, None, None] |
| vaihingen | 10 | +1.10 [+0.23, +1.98] | -1.34 [-2.75, +0.11] | +5.00 [+3.99, +5.92] | +5.36 [+4.29, +6.38] | +3.90 [+3.23, +4.61] | +6.34 [+5.20, +7.40] | +0.36 [+0.08, +0.69] | [0.5, 0.25, 0.5] |
| vaihingen | 15 | +1.54 [+0.69, +2.44] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| vaihingen | 25 | +1.93 [+1.16, +2.78] | +2.54 [+1.26, +3.90] | +6.38 [+5.47, +7.30] | n/a | +4.46 [+3.87, +5.00] | +3.85 [+2.77, +4.83] | n/a | [None, None, None] |
| vaihingen | 50 | +1.79 [+1.05, +2.55] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| vaihingen | 100 | +2.14 [+1.42, +2.92] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| vaihingen | 200 | +2.46 [+1.74, +3.19] | +8.25 [+7.00, +9.62] | +9.81 [+8.76, +10.94] | n/a | +7.36 [+6.46, +8.39] | +1.56 [+0.83, +2.28] | n/a | [None, None, None] |
| uavid | 5 | +6.46 [+4.37, +8.90] | -4.68 [-7.66, -2.14] | +6.25 [+4.05, +8.53] | n/a | -0.21 [-0.66, +0.09] | +10.93 [+9.35, +13.51] | n/a | [None, None, None] |
| uavid | 10 | +7.16 [+5.13, +9.37] | +0.04 [-3.30, +2.43] | +7.88 [+5.76, +10.09] | +7.94 [+5.76, +10.19] | +0.72 [+0.27, +1.04] | +7.84 [+6.70, +10.45] | +0.06 [-0.01, +0.15] | [0.0, 0.5, 0.5] |
| uavid | 15 | +7.45 [+5.42, +9.71] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| uavid | 25 | +7.51 [+5.39, +9.73] | +5.27 [+1.57, +7.77] | +9.47 [+7.15, +11.69] | n/a | +1.96 [+1.12, +2.47] | +4.20 [+3.36, +6.35] | n/a | [None, None, None] |
| uavid | 50 | +7.68 [+5.60, +9.91] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| uavid | 100 | +7.70 [+5.69, +9.91] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| uavid | 200 | +7.67 [+5.65, +9.87] | +9.25 [+5.93, +11.61] | +11.85 [+9.42, +14.06] | n/a | +4.17 [+3.02, +4.94] | +2.59 [+1.98, +3.89] | n/a | [None, None, None] |
| dlrsd | 5 | -5.99 [-7.68, -4.30] | -23.62 [-25.92, -21.74] | -5.50 [-6.91, -4.10] | n/a | +0.49 [-0.50, +1.40] | +18.12 [+16.53, +19.95] | n/a | [None, None, None] |
| dlrsd | 10 | -1.33 [-2.94, +0.18] | -15.47 [-17.70, -13.55] | -2.60 [-4.14, -1.18] | -2.60 [-4.14, -1.18] | -1.28 [-1.87, -0.59] | +12.86 [+11.08, +14.69] | +0.00 [+0.00, +0.00] | [0.0, 0.0, 0.0] |
| dlrsd | 15 | -0.73 [-2.36, +0.94] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| dlrsd | 25 | +0.30 [-1.21, +1.82] | +5.41 [+3.00, +7.40] | +3.65 [+1.98, +5.23] | n/a | +3.36 [+2.09, +4.62] | -1.76 [-3.58, +0.12] | n/a | [None, None, None] |
| dlrsd | 50 | +3.79 [+2.19, +5.29] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| dlrsd | 100 | +4.96 [+3.46, +6.47] | n/a | n/a | n/a | n/a | n/a | n/a | [None, None, None] |
| dlrsd | 200 | +5.91 [+4.15, +7.61] | +34.20 [+31.94, +36.04] | +31.37 [+29.23, +33.25] | n/a | +25.47 [+23.26, +27.47] | -2.83 [-4.31, -1.39] | n/a | [None, None, None] |

## Reproduction of Stage C (G-rep, per draw: fused now / recorded; network alone now / recorded)


## LoveDA regions (labels from one region, evaluation on the others; regions [1, 7, 0])

| cell | estimate |
|---|---|
| tuned at 25 | -1.61 [-2.72, -0.41] |
| network alone at 25 | -20.32 [-21.94, -18.75] |
| fused at 25 | -3.41 [-4.53, -2.30] |
| full-pool fused at 25 | -2.39 [-3.50, -1.32] |
| fused - tuned at 25 | -1.80 [-2.72, -0.85] |
| fused - network at 25 | +16.91 [+15.50, +18.30] |
| tuned at 200 | -0.49 [-1.46, +0.69] |
| network alone at 200 | -12.53 [-14.51, -10.59] |
| fused at 200 | -1.58 [-2.91, -0.25] |
| full-pool fused at 200 | -4.02 [-5.56, -2.57] |
| fused - tuned at 200 | -1.09 [-2.56, +0.20] |
| fused - network at 200 | +10.95 [+9.73, +12.30] |

## Textual inversion, three support draws at 25 tiles

| dataset | seed 0 (recorded) | seed 1 | seed 2 | mean | fused gain − TI gain |
|---|---|---|---|---|---|
| loveda | -1.58 [-2.82, -0.22] | -1.44 [-2.61, -0.22] | +0.44 [-0.79, +1.70] | -0.86 [-1.79, +0.19] | +5.59 [+4.44, +6.59] |
| potsdam | +8.24 [+6.70, +9.71] | +8.41 [+6.87, +9.79] | +8.23 [+6.77, +9.62] | +8.29 [+6.85, +9.62] | +2.27 [+1.48, +3.13] |
| vaihingen | +4.97 [+4.02, +5.94] | +4.82 [+3.56, +5.93] | +4.74 [+3.69, +5.69] | +4.84 [+3.80, +5.77] | +1.54 [+0.87, +2.25] |

## Ten annotation draws at 25 tiles (fused − tuned)

| dataset | mean of 10 | scene interval | two-level interval | sd over draws | per draw |
|---|---|---|---|---|---|
| loveda | +4.41 | [+3.84, +4.92] | [+2.44, +6.39] | 3.31 | +0.3 +6.3 +10.0 +5.0 +0.6 +3.9 +5.1 +0.4 +8.2 +4.4 |
| potsdam | +4.98 | [+4.47, +5.48] | [+4.06, +5.90] | 1.26 | +6.2 +4.3 +5.8 +6.2 +4.6 +2.9 +3.6 +4.5 +5.0 +6.8 |
| vaihingen | +4.73 | [+4.37, +5.11] | [+4.09, +5.39] | 0.88 | +5.6 +2.9 +4.9 +4.6 +5.1 +5.9 +5.3 +4.8 +4.2 +4.0 |
| uavid | +1.96 | [+1.52, +2.19] | [+1.42, +2.29] | 0.47 | +2.0 +1.9 +2.0 +2.2 +2.0 +2.5 +2.3 +2.2 +0.8 +1.8 |
| dlrsd | +3.18 | [+2.52, +3.76] | [+1.26, +5.22] | 3.11 | +4.2 +1.7 +4.1 +3.9 +8.6 -0.6 -0.2 +0.8 +7.6 +1.7 |

## Cost per budget (minutes per network a / b / f, peak MB, s per tile for three networks)

- loveda n10: 20.9 / 21.0 / 21.0 min; peak 7315 MB; 0.62 s/tile
- potsdam n10: 12.8 / 12.8 / 12.8 min; peak 7309 MB; 0.14 s/tile
- vaihingen n10: 12.8 / 12.8 / 12.8 min; peak 7309 MB; 0.14 s/tile
- uavid n10: 12.8 / 12.8 / 12.8 min; peak 7315 MB; 0.45 s/tile
- dlrsd n10: 3.3 / 3.3 / 3.3 min; peak 2146 MB; 0.05 s/tile
