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

## What a surround does besides false positives — descriptive, NOT scored

Rich (H) minus poor (L) surround in class k. S_k inner: the spill in the tile's central 256². Δ recall: of the tile's own k pixels. Δ mIoU: real-class mIoU of the whole tile. Absent: tiles with no k, change in the share of the tile labelled k (pp).

f − a (flat surround vs tile alone): SAM 3 -1.48 [-2.69, -0.28]; SegEarth-OV -0.51 [-2.59, +1.57]; ConInfer -3.07 [-6.82, +0.68]; ProC-SAM3 -1.80 [-3.61, +0.02]

| pipeline | class | S_k inner | Δ recall of k | Δ real mIoU | absent tiles: Δ k-share |
|---|---|---|---|---|---|
| SAM 3 | road | +1.77 [-1.39, +4.93] | +10.55 [+2.64, +18.47] | +2.82 [+0.65, +4.99] | +7.74 (8 tiles) |
| SAM 3 | building | +3.22 [+1.36, +5.07] | +4.11 [+0.36, +7.85] | +0.76 [-2.06, +3.58] | +2.12 (32 tiles) |
| SAM 3 | grass | +6.58 [+4.15, +9.02] | +10.21 [+4.87, +15.54] | -3.46 [-6.61, -0.31] | +5.30 (14 tiles) |
| SAM 3 | tree | +0.06 [-0.08, +0.21] | -1.11 [-6.34, +4.11] | +0.44 [-2.07, +2.96] | +0.03 (28 tiles) |
| SAM 3 | car | -0.02 [-0.06, +0.03] | +0.32 [+0.06, +0.59] | -1.31 [-3.74, +1.11] | +0.01 (72 tiles) |
| SegEarth-OV | road | -0.05 [-1.32, +1.23] | +0.68 [-0.01, +1.36] | +0.69 [-0.56, +1.95] | +0.29 (8 tiles) |
| SegEarth-OV | building | -0.48 [-1.19, +0.24] | -0.86 [-2.58, +0.85] | +1.23 [-0.00, +2.46] | -0.16 (32 tiles) |
| SegEarth-OV | grass | -0.02 [-0.57, +0.52] | -0.21 [-1.59, +1.18] | -1.38 [-3.09, +0.33] | -0.01 (14 tiles) |
| SegEarth-OV | tree | -0.28 [-0.92, +0.37] | -1.32 [-5.54, +2.90] | -0.09 [-1.47, +1.28] | +0.31 (28 tiles) |
| SegEarth-OV | car | -0.24 [-0.76, +0.28] | -0.75 [-2.59, +1.10] | +0.49 [-0.71, +1.68] | +0.02 (72 tiles) |
| ConInfer | road | -7.81 [-10.99, -4.63] | -3.49 [-11.97, +4.99] | +8.19 [+5.43, +10.96] | -22.71 (8 tiles) |
| ConInfer | building | -7.21 [-10.05, -4.36] | -16.22 [-22.50, -9.93] | +0.75 [-2.60, +4.09] | -1.94 (32 tiles) |
| ConInfer | grass | -6.90 [-10.08, -3.73] | -41.08 [-53.71, -28.45] | -8.59 [-12.08, -5.10] | +0.21 (14 tiles) |
| ConInfer | tree | -12.05 [-15.45, -8.65] | -38.27 [-45.45, -31.08] | -6.76 [-9.80, -3.72] | -0.06 (28 tiles) |
| ConInfer | car | -2.52 [-4.25, -0.79] | +0.43 [-4.77, +5.62] | +4.94 [+1.81, +8.08] | -1.31 (72 tiles) |
| ProC-SAM3 | road | -0.13 [-2.13, +1.88] | +9.04 [+2.23, +15.85] | +3.78 [+1.45, +6.11] | +0.24 (8 tiles) |
| ProC-SAM3 | building | +3.53 [+1.21, +5.85] | +3.51 [+1.31, +5.70] | -0.66 [-2.45, +1.12] | +3.83 (32 tiles) |
| ProC-SAM3 | grass | +8.54 [+5.51, +11.58] | +14.55 [+9.27, +19.82] | -3.01 [-6.31, +0.29] | +5.07 (14 tiles) |
| ProC-SAM3 | tree | +0.05 [-0.07, +0.17] | -2.87 [-11.00, +5.26] | -1.72 [-4.99, +1.54] | +0.01 (28 tiles) |
| ProC-SAM3 | car | -0.02 [-0.05, +0.01] | +0.36 [-0.15, +0.87] | -1.34 [-3.79, +1.11] | +0.04 (72 tiles) |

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
