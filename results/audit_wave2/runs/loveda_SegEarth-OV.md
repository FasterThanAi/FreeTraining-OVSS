# Equal-calibration report: SegEarth-OV on loveda

1669 evaluation tiles, 17 scenes; published threshold τ = 0.3; 3 calibration draws of 200 labelled tiles (scene-disjoint, calibration from 2 of 17 scenes). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 38.17 ± 0.08 | 36.98 ± 0.04 |
| B | + one τ per class (lever 1) | 42.70 ± 0.23 | 41.18 ± 0.47 |
| C | + one scale per class before the argmax (lever 2) | 44.47 ± 0.23 | 42.47 ± 0.50 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **4.53 ± 0.15**; lever 2 (C − B): **1.77 ± 0.10**; total **6.30 ± 0.16** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 36.1% of labelled pixels and 1/7 = 14.3% of full mIoU. At rung A its IoU is 29.71; full mIoU 36.92 against land cover 38.12 (-1.20). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 27.17% | 22.64% | 13.04% | 66.5% | 8.51% |
| C | 27.17% | 18.23% | 17.28% | 73.1% | 8.34% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 38.12; jackknife SE with tiles as the unit 0.39, with scenes as the unit 0.90, design effect **5.33**; 95% scene-unit interval [36.22, 40.02] (17 scenes).

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.74 | 29.81 | 32.08 | 30.45 |
| `building` | 0.3 | 0.260 | 0.49 | 42.26 | 45.60 | 45.26 |
| `road` | 0.3 | 0.505 | 0.82 ⚠️ on the grid edge | 43.95 | 50.31 | 50.26 |
| `water` | 0.3 | 0.125 | 3.10 ⚠️ on the grid edge | 43.52 | 49.91 | 57.11 |
| `barren` | 0.3 | 0.245 | 0.99 | 16.02 | 16.69 | 19.31 |
| `forest` | 0.3 | 0.570 | 0.85 | 31.19 | 38.91 | 38.92 |
| `agricultural` | 0.3 | 0.190 | 1.18 | 52.07 | 54.77 | 55.95 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | scenes: 17, DEFF 5.33 |
| ground sampling distance | state it |

