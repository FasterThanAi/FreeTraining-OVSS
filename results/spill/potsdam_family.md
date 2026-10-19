# Context gain and spillover across four pipelines, same tiles and surrounds

154 Potsdam tiles from 14 source images. Real-class mIoU; spillover in pp; jackknife 95% intervals over source images.

| pipeline | a | f | c | c − a | c − f |
|---|---|---|---|---|---|
| SAM 3 | 68.31 | 66.83 | 72.80 | **+4.49 [+2.10, +6.88]** | +5.97 [+3.53, +8.41] |
| SegEarth-OV | 53.31 | 52.79 | 57.84 | **+4.53 [+2.67, +6.38]** | +5.04 [+2.79, +7.29] |
| ConInfer | 46.67 | 43.60 | 51.98 | **+5.31 [+2.53, +8.10]** | +8.38 [+4.99, +11.77] |
| ProC-SAM3 | 68.82 | 67.02 | 71.57 | **+2.75 [+0.30, +5.21]** | +4.55 [+2.49, +6.61] |

| S_k (pp) | SAM 3 | SegEarth-OV | ConInfer | ProC-SAM3 |
|---|---|---|---|---|
| road | +2.15 [-0.54, +4.83] | +0.56 [-0.49, +1.61] | -6.43 [-8.71, -4.16] | +0.61 [-0.64, +1.87] |
| building | +3.54 [+1.70, +5.39] | -0.19 [-0.69, +0.32] | -4.83 [-7.19, -2.47] | +4.21 [+2.29, +6.13] |
| grass | +7.51 [+5.63, +9.40] | +0.12 [-0.25, +0.48] | -7.01 [-9.85, -4.16] | +8.45 [+6.37, +10.53] |
| tree | +0.17 [-0.00, +0.34] | -0.27 [-0.75, +0.21] | -10.83 [-14.47, -7.19] | +0.13 [-0.03, +0.28] |
| car | +0.04 [-0.04, +0.13] | -0.18 [-0.51, +0.14] | -1.34 [-2.36, -0.33] | +0.05 [+0.01, +0.08] |

## Batch dependence — descriptive, NOT scored (amendment A1)

| pipeline | a (tile alone) | ab (tile in its recorded batch) | ab − a |
|---|---|---|---|
| ConInfer | 46.67 | 52.85 | +6.18 [+3.05, +9.31] |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | SAM 3 0.0e+00, SegEarth-OV 0.0e+00, ConInfer 0.0e+00, ProC-SAM3 0.0e+00 | ✅ |
| **G3** | identical labels across pipelines | SAM 3 0, SegEarth-OV 0, ConInfer 0, ProC-SAM3 0 | ✅ |
| **G0** | arm a reproduces each new pipeline's recorded cache (|Δ| ≤ 0.5) | SAM 3 68.31 vs cache 68.31 (Δ +0.00); SegEarth-OV no cache; ConInfer 52.85 (in its batch, A1) vs cache 52.81 (Δ +0.04); ProC-SAM3 68.82 vs cache 68.86 (Δ -0.04) | ✅ |
| **F1** | context gain c − a > 0 with CI > 0 in all four pipelines | SAM 3 +4.49 [+2.10, +6.88]; SegEarth-OV +4.53 [+2.67, +6.38]; ConInfer +5.31 [+2.53, +8.10]; ProC-SAM3 +2.75 [+0.30, +5.21] | ✅ |
| **F2** | max − min of the four c − a ≤ 3.0 | 2.56 | ✅ |
| **F3** | ProC-SAM3: grass AND building spill (S_k ≥ +0.25 pp, CI > 0) | grass +8.45 [+6.37, +10.53]; building +4.21 [+2.29, +6.13] | ✅ |
| **F4** | ConInfer: grass spills (S_k ≥ +0.25 pp, CI > 0) | -7.01 [-9.85, -4.16] | ⛔ |

## Branch (fixed in advance)

⭐ F1 holds: tile-isolated evaluation understates all four pipelines (two backbone families). ⭐ F3 holds: the hazard replicates in a second SAM 3 pipeline. F4 fails: consistent with local evidence not spilling; not evidence on its own.
