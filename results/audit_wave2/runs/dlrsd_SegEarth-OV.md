# Equal-calibration report: SegEarth-OV on dlrsd

2100 evaluation tiles, 2100 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (stratified, 21 strata). Land cover = mean IoU over the real classes (no catch-all: discards are unscored).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 30.75 ± 0.10 | 30.75 ± 0.10 |
| B | + one τ per class (lever 1) | 33.28 ± 0.19 | 33.28 ± 0.19 |
| C | + one scale per class before the argmax (lever 2) | 35.58 ± 0.07 | 35.58 ± 0.07 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.53 ± 0.11**; lever 2 (C − B): **2.30 ± 0.13**; total **4.83 ± 0.03** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 0.03% | 16.09% | 0.00% | 36.7% | 16.06% |
| C | 0.03% | 6.73% | 0.01% | 18.6% | 6.71% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 30.77; jackknife SE with tiles as the unit 0.47, with scenes as the unit 0.47, design effect **1.00**; 95% scene-unit interval [29.85, 31.69] (2100 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `airplane` | 0.1 | 0.610 | 0.39 ⚠️ on the grid edge | 37.07 | 54.10 | 54.11 |
| `bare soil` | 0.1 | 0.105 | 2.05 | 19.40 | 19.40 | 31.43 |
| `buildings` | 0.1 | 0.085 | 1.58 | 34.63 | 34.64 | 43.20 |
| `cars` | 0.1 | 0.570 | 0.39 ⚠️ on the grid edge | 42.40 | 56.91 | 56.95 |
| `chaparral` | 0.1 | 0.170 | 1.90 | 0.00 | 0.00 | 0.00 |
| `court` | 0.1 | 0.190 | 1.14 | 42.16 | 46.56 | 47.95 |
| `dock` | 0.1 | 0.255 | 0.41 ⚠️ on the grid edge | 6.26 | 6.05 | 4.61 |
| `field` | 0.1 | 0.110 | 1.32 | 20.76 | 20.69 | 23.35 |
| `grass` | 0.1 | 0.270 | 1.14 | 44.32 | 45.09 | 43.34 |
| `mobile home` | 0.1 | 0.330 | 0.84 | 23.13 | 22.99 | 22.09 |
| `pavement` | 0.1 | 0.180 | 0.82 | 59.21 | 59.25 | 63.16 |
| `sand` | 0.1 | 0.120 | 0.98 | 33.23 | 32.91 | 33.48 |
| `sea` | 0.1 | 0.205 | 0.96 | 51.95 | 52.67 | 47.01 |
| `ship` | 0.1 | 0.145 | 1.24 | 20.50 | 21.13 | 28.13 |
| `tanks` | 0.1 | 0.090 | 1.71 | 13.28 | 13.27 | 13.46 |
| `trees` | 0.1 | 0.355 | 0.95 | 55.62 | 61.59 | 61.40 |
| `water` | 0.1 | 0.170 | 1.14 | 18.86 | 18.61 | 31.25 |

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

