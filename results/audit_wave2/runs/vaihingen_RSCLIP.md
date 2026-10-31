# Equal-calibration report: RSCLIP on vaihingen

398 evaluation tiles, 398 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (separate calibration set). Land cover = mean IoU over the real classes (catch-all `clutter` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 31.94 ± 0.00 | 28.88 ± 0.00 |
| B | + one τ per class (lever 1) | 38.32 ± 0.02 | 32.34 ± 0.03 |
| C | + one scale per class before the argmax (lever 2) | 44.55 ± 0.06 | 37.78 ± 0.25 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **6.38 ± 0.02**; lever 2 (C − B): **6.23 ± 0.05**; total **12.61 ± 0.06** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`clutter` is 0.9% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 13.57; full mIoU 28.88 against land cover 31.94 (-3.06). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 1.89% | 21.86% | 0.00% | — | 19.97% |
| C | 1.89% | 3.83% | 1.60% | 36.4% | 3.53% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 31.94; jackknife SE with tiles as the unit 0.45, with scenes as the unit 0.45, design effect **1.00**; 95% scene-unit interval [31.06, 32.82] (398 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `impervious_surface` | 0.1 | 0.175 | 2.08 | 17.96 | 17.96 | 42.31 |
| `building` | 0.1 | 0.340 | 1.00 | 54.50 | 55.21 | 52.96 |
| `low_vegetation` | 0.1 | 0.170 | 2.50 ⚠️ on the grid edge | 24.06 | 24.06 | 35.05 |
| `tree` | 0.1 | 0.395 | 1.00 | 54.52 | 56.04 | 54.09 |
| `car` | 0.1 | 0.810 | 0.40 ⚠️ on the grid edge | 8.65 | 38.34 | 38.33 |
| `clutter` (catch-all) | — | — | 0.48 | 13.57 | 2.44 | 3.96 |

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

