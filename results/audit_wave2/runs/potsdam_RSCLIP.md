# Equal-calibration report: RSCLIP on potsdam

2016 evaluation tiles, 14 scenes; published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 14 scenes). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 53.92 ± 0.22 | 47.21 ± 0.08 |
| B | + one τ per class (lever 1) | 56.29 ± 0.23 | 49.01 ± 0.11 |
| C | + one scale per class before the argmax (lever 2) | 59.22 ± 0.33 | 51.32 ± 0.29 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.37 ± 0.07**; lever 2 (C − B): **2.94 ± 0.11**; total **5.30 ± 0.12** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 4.3% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 13.34; full mIoU 47.39 against land cover 54.20 (-6.81). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 2.26% | 10.76% | 0.00% | — | 8.50% |
| C | 2.26% | 4.89% | 0.95% | 71.0% | 3.57% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 54.20; jackknife SE with tiles as the unit 0.42, with scenes as the unit 1.10, design effect **6.89**; 95% scene-unit interval [51.82, 56.58] (14 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.310 | 0.81 | 61.38 | 64.36 | 65.64 |
| `building` | 0.1 | 0.195 | 1.73 | 57.95 | 57.92 | 65.79 |
| `low_vegetation` | 0.1 | 0.145 | 1.44 | 52.56 | 52.55 | 51.55 |
| `tree` | 0.1 | 0.185 | 2.08 ⚠️ on the grid edge | 43.66 | 43.66 | 50.25 |
| `car` | 0.1 | 0.580 | 0.48 ⚠️ on the grid edge | 54.06 | 62.95 | 62.88 |
| `clutter` (catch-all) | — | — | 0.51 | 13.67 | 12.62 | 11.78 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | scenes: 14, DEFF 6.89 |
| ground sampling distance | state it |

