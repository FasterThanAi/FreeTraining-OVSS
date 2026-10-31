# Equal-calibration report: SegEarth-OV on vaihingen

398 evaluation tiles, 398 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (separate calibration set). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 32.51 ± 0.00 | 29.13 ± 0.00 |
| B | + one τ per class (lever 1) | 38.86 ± 0.03 | 32.81 ± 0.02 |
| C | + one scale per class before the argmax (lever 2) | 45.19 ± 0.06 | 38.41 ± 0.20 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **6.35 ± 0.03**; lever 2 (C − B): **6.33 ± 0.09**; total **12.68 ± 0.06** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 0.9% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 12.22; full mIoU 29.13 against land cover 32.51 (-3.38). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 2.29% | 20.90% | 0.00% | — | 18.61% |
| C | 2.29% | 3.43% | 1.93% | 37.3% | 3.07% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 32.51; jackknife SE with tiles as the unit 0.44, with scenes as the unit 0.44, design effect **1.00**; 95% scene-unit interval [31.65, 33.38] (398 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.170 | 2.11 | 18.57 | 18.57 | 43.79 |
| `building` | 0.1 | 0.350 | 0.88 | 54.60 | 55.35 | 52.95 |
| `low_vegetation` | 0.1 | 0.180 | 2.53 ⚠️ on the grid edge | 25.10 | 25.10 | 35.57 |
| `tree` | 0.1 | 0.355 | 1.22 | 56.21 | 56.87 | 55.21 |
| `car` | 0.1 | 0.835 | 0.40 ⚠️ on the grid edge | 8.08 | 38.44 | 38.45 |
| `clutter` (catch-all) | — | — | 0.41 | 12.22 | 2.52 | 4.51 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | not given (pass `--vocab FILE`) |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | tiles (no scene id given), DEFF 1.00 |
| ground sampling distance | state it |

