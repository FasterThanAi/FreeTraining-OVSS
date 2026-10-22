# LoveDA: context for SAM 3 from a reassembled layout

1236 tiles in 4 components, jackknife over 102 spatial blocks of 4×4 tiles. Run 1: window 2048 (eligible 2048); run 2: /home/priyanshu/outputs/ctx_loveda_1536.

## Gates

| gate | |
|---|---|
| layout file matches the run, every tile placed | ✅ |
| run complete (1236 of 1236) | ✅ |
| G own decision rule | 0.0e+00 ✅ |
| G-t run 2 on the same tiles and labels | ✅ |
| G run 2 | ✅ |
| G0 arm a vs recorded cache (real-class mIoU, ±0.5) | 47.80 vs 47.80 on 1236 tiles ✅ |

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| L1 | content gain c − f > 0, CI > 0 (window 2048) | +2.19 [+0.94, +3.44] | ✅ |
| L2 | deployed window beats the tile alone: c − a > 0, CI > 0 (window 2048) | +0.67 [-0.76, +2.09] | ⛔ |
| L3 | the 1536 window beats the tile alone: c2 − a > 0, CI > 0 | +0.93 [-0.16, +2.02] | ⛔ |
| L4 | the flat 2048 surround costs: f − a < 0, CI < 0 | -1.52 [-2.34, -0.71] | ✅ |
| L5 | c − f > 0 in all but at most one of the 4 components (and ≥ 3) | c0 +1.98; c1 +0.44; c5 +3.10; c7 +2.65 | ✅ |

**Branch:** ⚠️ L1 holds, L2 and L3 fail: on LoveDA the neighbourhood carries information but a window that contains it costs more resolution than it returns. Report as content gain only, not as a protocol gain.

## Real-class mIoU (catch-all excluded) and full mIoU

| arm | real-class | full |
|---|---|---|
| a | 47.80 | 47.76 |
| f | 46.28 | 44.77 |
| c | 48.47 | 45.50 |
| f2 | 47.01 | 46.47 |
| c2 | 48.73 | 46.78 |

| difference | real-class [95% CI] | full [95% CI] | inner region (≥ 128 px from the tile edge) |
|---|---|---|---|
| c-a | +0.67 [-0.76, +2.09] | -2.26 [-3.98, -0.54] | +0.32 [-1.13, +1.76] |
| c-f | +2.19 [+0.94, +3.44] | +0.72 [-0.63, +2.08] | +1.90 [+0.62, +3.18] |
| f-a | -1.52 [-2.34, -0.71] | -2.99 [-3.89, -2.09] | -1.59 [-2.48, -0.69] |
| c2-a | +0.93 [-0.16, +2.02] | -0.98 [-2.25, +0.29] | +0.51 [-0.63, +1.66] |
| c2-f2 | +1.72 [+0.60, +2.84] | +0.31 [-0.95, +1.56] | +1.38 [+0.16, +2.61] |
| f2-a | -0.79 [-1.56, -0.01] | -1.29 [-2.02, -0.56] | -0.87 [-1.71, -0.03] |
| c2-c | +0.26 [-0.54, +1.07] | +1.28 [+0.45, +2.11] | +0.20 [-0.62, +1.02] |

## Per component (point estimates, real-class)

| component | tiles | c-a | c-f | f-a | c2-a | c2-f2 | f2-a | c2-c |
|---|---|---|---|---|---|---|---|---|
| c0 | 238 | -0.11 | +1.98 | -2.10 | +0.64 | +1.57 | -0.93 | +0.75 |
| c1 | 525 | +1.83 | +0.44 | +1.39 | +3.32 | +2.65 | +0.67 | +1.50 |
| c5 | 221 | +2.63 | +3.10 | -0.47 | +2.18 | +2.96 | -0.77 | -0.44 |
| c7 | 252 | +0.56 | +2.65 | -2.10 | +0.70 | +1.84 | -1.14 | +0.14 |

## Cluster-unit sensitivity (B×B blocks; 0 = whole component)

| B | clusters | c-a | c-f | f-a | c2-a | c2-f2 | f2-a | c2-c |
|---|---|---|---|---|---|---|---|---|
| 2 | 332 | +0.67 [-0.44, +1.77] | +2.19 [+1.11, +3.27] | -1.52 [-2.20, -0.85] | +0.93 [+0.09, +1.77] | +1.72 [+0.85, +2.59] | -0.79 [-1.41, -0.16] | +0.26 [-0.46, +0.99] |
| 4 | 102 | +0.67 [-0.76, +2.09] | +2.19 [+0.94, +3.44] | -1.52 [-2.34, -0.71] | +0.93 [-0.16, +2.02] | +1.72 [+0.60, +2.84] | -0.79 [-1.56, -0.01] | +0.26 [-0.54, +1.07] |
| 8 | 30 | +0.67 [-1.47, +2.80] | +2.19 [+0.45, +3.93] | -1.52 [-2.70, -0.35] | +0.93 [-0.59, +2.45] | +1.72 [+0.42, +3.02] | -0.79 [-1.60, +0.02] | +0.26 [-0.77, +1.30] |
| 0 | 4 | +0.67 [-3.03, +4.36] | +2.19 [-1.18, +5.56] | -1.52 [-4.29, +1.24] | +0.93 [-1.04, +2.90] | +1.72 [-1.00, +4.43] | -0.79 [-2.50, +0.92] | +0.26 [-1.77, +2.30] |

## Rural / urban (descriptive, NOT pre-registered as a prediction)

| domain | tiles | c-a | c-f | f-a | c2-a | c2-f2 | f2-a | c2-c |
|---|---|---|---|---|---|---|---|---|
| rural | 763 | -0.67 | +0.48 | -1.15 | +0.52 | +0.88 | -0.36 | +1.19 |
| urban | 473 | +1.62 | +2.98 | -1.36 | +1.40 | +2.40 | -1.00 | -0.22 |

## Per-class IoU

| class | a | f | c | f2 | c2 |
|---|---|---|---|---|---|
| background *(catch-all)* | 47.52 | 35.75 | 27.68 | 43.22 | 35.05 |
| building | 63.37 | 63.11 | 61.17 | 63.99 | 63.75 |
| road | 53.38 | 53.30 | 57.68 | 53.48 | 56.66 |
| water | 52.28 | 52.01 | 57.10 | 52.19 | 57.34 |
| barren | 35.78 | 35.24 | 41.35 | 36.55 | 39.24 |
| forest | 33.47 | 31.31 | 30.33 | 30.61 | 30.81 |
| agricultural | 48.51 | 42.69 | 43.18 | 45.27 | 44.59 |
