# Equal-calibration report: ConInfer-b8 on loveda

1669 evaluation tiles, 17 scenes; published threshold τ = 0.8; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 17 scenes). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 39.11 ± 0.31 | 37.05 ± 0.23 |
| B | + one τ per class (lever 1) | 40.99 ± 0.42 | 39.34 ± 0.21 |
| C | + one scale per class before the argmax (lever 2) | 41.09 ± 0.42 | 39.18 ± 0.38 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **1.89 ± 0.12**; lever 2 (C − B): **0.10 ± 0.09**; total **1.98 ± 0.16** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 36.1% of labelled pixels and 1/7 = 14.3% of full mIoU. At rung A its IoU is 24.60; full mIoU 36.99 against land cover 39.06 (-2.06). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 20.57% | 19.71% | 8.99% | 63.4% | 8.14% |
| C | 20.57% | 17.74% | 10.92% | 65.5% | 8.09% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 39.06; jackknife SE with tiles as the unit 0.47, with scenes as the unit 1.63, design effect **12.22**; 95% scene-unit interval [35.61, 42.51] (17 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.50 | 24.69 | 29.43 | 27.75 |
| `building` | 0.8 | 0.875 | 0.50 ⚠️ on the grid edge | 48.06 | 48.40 | 48.39 |
| `road` | 0.8 | 0.925 | 0.50 ⚠️ on the grid edge | 35.88 | 38.33 | 38.29 |
| `water` | 0.8 | 0.270 | 5.88 ⚠️ on the grid edge | 54.12 | 58.22 | 58.68 |
| `barren` | 0.8 | 0.355 | 1.21 | 18.47 | 19.16 | 19.22 |
| `forest` | 0.8 | 0.950 | 0.58 ⚠️ on the grid edge | 29.38 | 31.50 | 31.50 |
| `agricultural` | 0.8 | 0.415 | 0.84 ⚠️ on the grid edge | 48.74 | 50.34 | 50.44 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | 8 |
| statistical unit | scenes: 17, DEFF 12.22 |
| ground sampling distance | state it |

⚠️ Lever 2 lowered land cover on draw(s) [1]: report rung B as well as C.
