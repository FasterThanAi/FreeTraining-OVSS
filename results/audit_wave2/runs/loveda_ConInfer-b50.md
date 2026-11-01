# Equal-calibration report: ConInfer-b50 on loveda

1669 evaluation tiles, 17 scenes; published threshold τ = 0.8; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 17 scenes). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 41.74 ± 0.28 | 39.78 ± 0.22 |
| B | + one τ per class (lever 1) | 44.31 ± 0.29 | 42.82 ± 0.28 |
| C | + one scale per class before the argmax (lever 2) | 44.60 ± 0.22 | 42.99 ± 0.34 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.57 ± 0.04**; lever 2 (C − B): **0.29 ± 0.07**; total **2.86 ± 0.06** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 36.1% of labelled pixels and 1/7 = 14.3% of full mIoU. At rung A its IoU is 27.93; full mIoU 39.79 against land cover 41.77 (-1.98). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 22.42% | 21.84% | 9.01% | 66.7% | 8.42% |
| C | 22.42% | 20.30% | 10.10% | 70.6% | 7.99% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 41.77; jackknife SE with tiles as the unit 0.44, with scenes as the unit 1.65, design effect **14.07**; 95% scene-unit interval [38.26, 45.27] (17 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.51 | 28.05 | 33.91 | 33.34 |
| `building` | 0.8 | 0.890 | 0.51 ⚠️ on the grid edge | 51.92 | 52.29 | 52.28 |
| `road` | 0.8 | 0.910 | 0.51 ⚠️ on the grid edge | 38.65 | 42.06 | 42.04 |
| `water` | 0.8 | 0.280 | 6.73 ⚠️ on the grid edge | 55.89 | 61.47 | 62.30 |
| `barren` | 0.8 | 0.430 | 0.73 | 20.48 | 21.53 | 21.96 |
| `forest` | 0.8 | 0.950 | 2.84 ⚠️ on the grid edge | 30.56 | 34.16 | 34.07 |
| `agricultural` | 0.8 | 0.525 | 0.60 ⚠️ on the grid edge | 52.94 | 54.35 | 54.94 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | 50 |
| statistical unit | scenes: 17, DEFF 14.07 |
| ground sampling distance | state it |

