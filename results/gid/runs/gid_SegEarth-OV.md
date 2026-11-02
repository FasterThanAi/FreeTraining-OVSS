# Equal-calibration report: SegEarth-OV on gid

1680 evaluation tiles, 1680 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (separate calibration set). Land cover = mean IoU over the real classes (catch-all `unlabeled` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 49.87 ± 0.00 | 42.48 ± 0.00 |
| B | + one τ per class (lever 1) | 53.45 ± 0.23 | 50.19 ± 0.19 |
| C | + one scale per class before the argmax (lever 2) | 54.22 ± 0.33 | 50.75 ± 0.35 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **3.58 ± 0.23**; lever 2 (C − B): **0.77 ± 0.17**; total **4.34 ± 0.33** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`unlabeled` is 32.8% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 5.50; full mIoU 42.48 against land cover 49.87 (-7.40). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 4.04% | 15.61% | 0.00% | — | 11.57% |
| C | 4.04% | 14.46% | 0.44% | 99.2% | 10.85% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 49.87; jackknife SE with tiles as the unit 0.54, with scenes as the unit 0.54, design effect **1.00**; 95% scene-unit interval [48.82, 50.92] (1680 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `unlabeled` (catch-all) | — | — | 0.39 | 5.50 | 33.89 | 33.45 |
| `built-up` | 0.1 | 0.455 | 1.01 | 45.30 | 57.35 | 57.35 |
| `farmland` | 0.1 | 0.290 | 1.29 | 59.28 | 60.39 | 60.65 |
| `forest` | 0.1 | 0.375 | 1.39 | 59.40 | 63.42 | 63.53 |
| `meadow` | 0.1 | 0.355 | 1.84 | 21.69 | 23.52 | 25.19 |
| `water` | 0.1 | 0.345 | 0.74 | 63.68 | 62.57 | 64.36 |

A class on the scale grid edge wanted to move further; its gain is a lower bound. Fitted thresholds are calibrations of this method's score distributions on this data: they do not transfer to another pipeline, sensor or region.

## 6. What a paper should state beside this number

| choice | value |
|---|---|
| labelled tiles used to set the published τ | state it; this report spends 200 per draw |
| vocabulary (prompt list) | `cls_gid.txt`, 6 lines, sha1 0dc688549ca5 |
| crop / context protocol | state it (tile alone, or a window around it, and at what scale) |
| batch (for methods fitting statistics over their input) | state it |
| statistical unit | tiles (no scene id given), DEFF 1.00 |
| ground sampling distance | about 4 m |

