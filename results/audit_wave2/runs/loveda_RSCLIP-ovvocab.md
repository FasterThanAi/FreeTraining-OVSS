# Equal-calibration report: RSCLIP-ovvocab on loveda

1669 evaluation tiles, 17 scenes; published threshold τ = 0.3; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 17 scenes). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 38.42 ± 0.08 | 37.15 ± 0.04 |
| B | + one τ per class (lever 1) | 42.79 ± 0.17 | 41.31 ± 0.36 |
| C | + one scale per class before the argmax (lever 2) | 44.59 ± 0.19 | 42.49 ± 0.60 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **4.37 ± 0.09**; lever 2 (C − B): **1.80 ± 0.09**; total **6.17 ± 0.11** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 36.1% of labelled pixels and 1/7 = 14.3% of full mIoU. At rung A its IoU is 29.45; full mIoU 37.08 against land cover 38.35 (-1.27). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 26.25% | 22.63% | 12.19% | 66.0% | 8.57% |
| C | 26.25% | 17.55% | 17.11% | 71.5% | 8.41% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 38.35; jackknife SE with tiles as the unit 0.39, with scenes as the unit 0.89, design effect **5.20**; 95% scene-unit interval [36.46, 40.23] (17 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.69 | 29.56 | 32.44 | 29.94 |
| `building` | 0.3 | 0.270 | 0.52 | 43.96 | 46.14 | 46.13 |
| `road` | 0.3 | 0.490 | 0.83 | 44.73 | 50.53 | 50.51 |
| `water` | 0.3 | 0.135 | 3.03 ⚠️ on the grid edge | 42.40 | 49.58 | 56.99 |
| `barren` | 0.3 | 0.245 | 1.07 | 15.38 | 16.55 | 19.06 |
| `forest` | 0.3 | 0.560 | 1.07 | 31.11 | 39.01 | 39.01 |
| `agricultural` | 0.3 | 0.200 | 1.07 | 52.92 | 54.92 | 55.82 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | scenes: 17, DEFF 5.20 |
| ground sampling distance | state it |

