# Equal-calibration report: RSCLIP on dlrsd

2100 evaluation tiles, 2100 tiles as units (no scene grouping given); published threshold τ = 0.1; 3 calibration draws of 200 labelled tiles (stratified, 21 strata). Land cover = mean IoU over the real classes (no catch-all: discards are unscored).

## 1. The published number and the same budget spent per class

| rung | decision | land cover | full mIoU |
|---|---|---|---|
| A | published: argmax, one global τ | 31.01 ± 0.09 | 31.01 ± 0.09 |
| B | + one τ per class (lever 1) | 33.53 ± 0.16 | 33.53 ± 0.16 |
| C | + one scale per class before the argmax (lever 2) | 35.83 ± 0.19 | 35.83 ± 0.19 |

Scored on each draw's evaluation tiles; mean ± sd over draws.

Lever 1 (B − A): **2.52 ± 0.07**; lever 2 (C − B): **2.30 ± 0.04**; total **4.82 ± 0.11** land cover, mean ± sd over draws. Both levers use only the calibration tiles, the same kind of labels the published τ was tuned on. No weights are trained.

## 3. What the levers do to the discarded pixels

| rung | real-class px discarded at A | now discarded | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|
| B | 0.03% | 16.92% | 0.00% | 33.6% | 16.90% |
| C | 0.03% | 6.16% | 0.01% | 17.3% | 6.14% |

## 4. The statistical unit

Rung A land cover over all evaluation tiles: 31.05; jackknife SE with tiles as the unit 0.47, with scenes as the unit 0.47, design effect **1.00**; 95% scene-unit interval [30.12, 31.97] (2100 scenes).
⚠️ No scene grouping was given (`--scene-re` / `--scene-block`), so tiles are treated as independent and the design effect is 1 by construction. Tiles cut from the same scene are not independent; give the scene id if the tile names carry one.

## 5. Fitted parameters (median over draws)

| class | published τ | fitted τ (B) | scale w (C) | IoU A | IoU B | IoU C |
|---|---|---|---|---|---|---|
| `airplane` | 0.1 | 0.605 | 0.40 ⚠️ on the grid edge | 37.63 | 54.34 | 54.26 |
| `bare soil` | 0.1 | 0.110 | 1.78 | 19.92 | 19.92 | 31.23 |
| `buildings` | 0.1 | 0.085 | 1.58 | 35.25 | 35.26 | 43.48 |
| `cars` | 0.1 | 0.580 | 0.40 ⚠️ on the grid edge | 41.70 | 56.97 | 56.86 |
| `chaparral` | 0.1 | 0.120 | 2.07 | 0.00 | 0.00 | 0.00 |
| `court` | 0.1 | 0.185 | 1.19 | 43.20 | 46.37 | 48.10 |
| `dock` | 0.1 | 0.275 | 0.44 | 7.25 | 7.02 | 5.69 |
| `field` | 0.1 | 0.110 | 1.23 | 20.30 | 20.20 | 23.04 |
| `grass` | 0.1 | 0.265 | 1.19 | 44.53 | 45.34 | 43.60 |
| `mobile home` | 0.1 | 0.330 | 0.83 | 23.00 | 22.99 | 22.15 |
| `pavement` | 0.1 | 0.180 | 0.83 | 59.14 | 58.90 | 63.15 |
| `sand` | 0.1 | 0.120 | 1.03 | 33.75 | 33.55 | 34.13 |
| `sea` | 0.1 | 0.195 | 1.03 | 52.85 | 53.93 | 48.38 |
| `ship` | 0.1 | 0.145 | 1.30 | 20.32 | 20.64 | 29.90 |
| `tanks` | 0.1 | 0.095 | 1.72 | 14.47 | 14.44 | 14.34 |
| `trees` | 0.1 | 0.385 | 0.82 | 55.28 | 61.71 | 61.27 |
| `water` | 0.1 | 0.130 | 1.10 | 18.56 | 18.38 | 29.52 |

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

