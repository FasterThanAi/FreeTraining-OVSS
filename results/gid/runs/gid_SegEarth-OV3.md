# Equal-calibration report: SegEarth-OV3 on gid

1680 evaluation tiles, 1680 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (separate calibration set). Land cover = mean IoU over the real classes (catch-all `background` excluded).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 34.75 ± 0.00 | 32.81 ± 0.00 |
| B | + one τ per class (lever 1) | 41.45 ± 0.92 | 38.63 ± 1.60 |
| C | + one scale per class before the argmax (lever 2) | 48.40 ± 0.55 | 43.71 ± 0.93 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **6.69 ± 0.92**; lever 2 (C − B): **6.95 ± 1.13**; total **13.65 ± 0.55** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 2. The catch-all

`background` is 32.8% of labelled pixels and 1/6 = 16.7% of full mIoU. At rung A its IoU is 23.07; full mIoU 32.81 against land cover 34.75 (-1.95). Report both.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 26.86% | 18.54% | 13.20% | 88.4% | 4.88% |
| C | 26.86% | 11.37% | 19.06% | 92.1% | 3.56% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 34.75; jackknife SE with tiles as the unit 0.59, with scenes as the unit 0.59, design effect **1.00**; 95% scene-unit interval [33.60, 35.90] (1680 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `background` (catch-all) | — | — | 0.40 | 23.07 | 24.55 | 20.25 |
| `built-up` | 0.1 | 0.005 | 2.50 ⚠️ on the grid edge | 7.88 | 44.32 | 59.58 |
| `farmland` | 0.1 | 0.130 | 0.54 | 44.76 | 44.63 | 46.15 |
| `forest` | 0.1 | 0.070 | 2.47 ⚠️ on the grid edge | 54.80 | 53.38 | 58.13 |
| `meadow` | 0.1 | 0.145 | 1.00 | 1.95 | 1.77 | 12.31 |
| `water` | 0.1 | 0.595 | 0.69 | 64.37 | 63.14 | 65.82 |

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

