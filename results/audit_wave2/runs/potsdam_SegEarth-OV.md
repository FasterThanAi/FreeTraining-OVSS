# Equal-calibration report: SegEarth-OV on potsdam

2016 evaluation tiles, 14 scenes; published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 14 scenes). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 53.38 ± 0.16 | 46.99 ± 0.05 |
| B | + one τ per class (lever 1) | 56.20 ± 0.11 | 49.00 ± 0.01 |
| C | + one scale per class before the argmax (lever 2) | 59.12 ± 0.32 | 51.19 ± 0.36 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.82 ± 0.08**; lever 2 (C − B): **2.92 ± 0.24**; total **5.74 ± 0.17** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 4.3% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 14.66; full mIoU 47.13 against land cover 53.63 (-6.49). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 3.10% | 11.05% | 0.00% | — | 7.96% |
| C | 3.10% | 4.51% | 1.52% | 66.4% | 2.92% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 53.63; jackknife SE with tiles as the unit 0.42, with scenes as the unit 1.11, design effect **7.02**; 95% scene-unit interval [51.23, 56.02] (14 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.300 | 0.82 | 61.82 | 64.44 | 65.67 |
| `building` | 0.1 | 0.195 | 1.87 | 58.15 | 58.12 | 65.34 |
| `low_vegetation` | 0.1 | 0.150 | 1.41 | 52.59 | 52.59 | 51.96 |
| `tree` | 0.1 | 0.170 | 2.04 ⚠️ on the grid edge | 43.01 | 43.01 | 49.79 |
| `car` | 0.1 | 0.635 | 0.44 ⚠️ on the grid edge | 51.33 | 62.83 | 62.82 |
| `clutter` (catch-all) | — | — | 0.44 | 15.02 | 13.00 | 11.58 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | scenes: 14, DEFF 7.02 |
| ground sampling distance | state it |

