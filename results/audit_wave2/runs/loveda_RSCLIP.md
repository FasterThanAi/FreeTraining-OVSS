# Equal-calibration report: RSCLIP on loveda

1669 evaluation tiles, 17 scenes; published threshold τ = 0.3; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 17 scenes). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 39.11 ± 0.05 | 38.06 ± 0.01 |
| B | + one τ per class (lever 1) | 43.26 ± 0.18 | 41.58 ± 0.36 |
| C | + one scale per class before the argmax (lever 2) | 43.58 ± 0.19 | 41.81 ± 0.58 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **4.15 ± 0.13**; lever 2 (C − B): **0.32 ± 0.03**; total **4.47 ± 0.14** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 36.1% of labelled pixels and 1/7 = 14.3% of full mIoU. At rung A its IoU is 31.62; full mIoU 38.01 against land cover 39.08 (-1.07). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 28.13% | 20.61% | 14.68% | 66.6% | 7.15% |
| C | 28.13% | 19.40% | 16.08% | 69.0% | 7.36% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 39.08; jackknife SE with tiles as the unit 0.38, with scenes as the unit 0.94, design effect **6.03**; 95% scene-unit interval [37.09, 41.06] (17 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.85 | 31.73 | 31.49 | 31.13 |
| `building` | 0.3 | 0.265 | 0.50 | 43.42 | 46.24 | 46.84 |
| `road` | 0.3 | 0.455 | 0.95 | 46.87 | 50.87 | 50.59 |
| `water` | 0.3 | 0.180 | 1.80 ⚠️ on the grid edge | 46.24 | 51.46 | 52.20 |
| `barren` | 0.3 | 0.220 | 1.05 | 13.54 | 16.71 | 17.02 |
| `forest` | 0.3 | 0.530 | 1.04 | 32.38 | 39.07 | 39.06 |
| `agricultural` | 0.3 | 0.185 | 1.14 | 52.23 | 55.20 | 55.80 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | scenes: 17, DEFF 6.03 |
| ground sampling distance | state it |

