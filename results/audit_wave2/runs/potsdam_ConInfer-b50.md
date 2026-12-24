# Equal-calibration report: ConInfer-b50 on potsdam

2016 evaluation tiles, 14 scenes; published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 14 scenes). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 56.08 ± 0.44 | 50.38 ± 0.61 |
| B | + one τ per class (lever 1) | 58.38 ± 0.31 | 51.87 ± 0.55 |
| C | + one scale per class before the argmax (lever 2) | 60.71 ± 0.37 | 54.36 ± 0.40 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.30 ± 0.15**; lever 2 (C − B): **2.34 ± 0.06**; total **4.63 ± 0.11** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 4.3% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 21.25; full mIoU 50.52 against land cover 56.37 (-5.85). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 7.23% | 9.53% | 0.00% | — | 2.30% |
| C | 7.23% | 6.03% | 2.34% | 70.3% | 1.14% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 56.37; jackknife SE with tiles as the unit 0.44, with scenes as the unit 1.46, design effect **10.96**; 95% scene-unit interval [53.22, 59.52] (14 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.165 | 1.32 | 67.99 | 67.97 | 68.85 |
| `building` | 0.1 | 0.230 | 3.29 ⚠️ on the grid edge | 62.87 | 62.87 | 67.66 |
| `low_vegetation` | 0.1 | 0.290 | 0.41 ⚠️ on the grid edge | 55.08 | 54.84 | 55.60 |
| `tree` | 0.1 | 0.205 | 3.29 ⚠️ on the grid edge | 42.23 | 42.23 | 47.49 |
| `car` | 0.1 | 0.870 | 0.41 ⚠️ on the grid edge | 52.23 | 63.98 | 63.98 |
| `clutter` (catch-all) | — | — | 0.41 | 21.89 | 19.34 | 22.58 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | 50 |
| statistical unit | scenes: 14, DEFF 10.96 |
| ground sampling distance | state it |

