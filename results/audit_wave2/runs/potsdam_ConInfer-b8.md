# Equal-calibration report: ConInfer-b8 on potsdam

2016 evaluation tiles, 14 scenes; published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 14 scenes). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 53.33 ± 0.44 | 47.23 ± 0.57 |
| B | + one τ per class (lever 1) | 55.64 ± 0.12 | 49.00 ± 0.27 |
| C | + one scale per class before the argmax (lever 2) | 57.33 ± 0.20 | 50.64 ± 0.35 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.30 ± 0.33**; lever 2 (C − B): **1.69 ± 0.16**; total **4.00 ± 0.33** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 4.3% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 16.35; full mIoU 47.32 against land cover 53.52 (-6.20). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 9.07% | 10.35% | 0.00% | — | 1.28% |
| C | 9.07% | 7.92% | 2.22% | 71.5% | 1.06% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 53.52; jackknife SE with tiles as the unit 0.47, with scenes as the unit 1.41, design effect **8.92**; 95% scene-unit interval [50.47, 56.56] (14 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.210 | 0.88 | 66.50 | 66.50 | 67.19 |
| `building` | 0.1 | 0.285 | 3.83 ⚠️ on the grid edge | 58.69 | 58.66 | 63.28 |
| `low_vegetation` | 0.1 | 0.250 | 0.44 ⚠️ on the grid edge | 51.77 | 51.78 | 51.90 |
| `tree` | 0.1 | 0.255 | 3.83 ⚠️ on the grid edge | 40.17 | 40.15 | 43.22 |
| `car` | 0.1 | 0.885 | 0.43 ⚠️ on the grid edge | 49.53 | 61.09 | 61.06 |
| `clutter` (catch-all) | — | — | 0.43 | 16.70 | 15.80 | 17.20 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | 8 |
| statistical unit | scenes: 14, DEFF 8.92 |
| ground sampling distance | state it |

