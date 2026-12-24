# Context gain and spillover across four pipelines, same tiles and surrounds

207 Vaihingen tiles from 33 source images. Real-class mIoU; spillover in pp; jackknife 95% intervals over source images.

| pipeline | a | f | c | c − a | c − f |
|---|---|---|---|---|---|
| SAM 3 | 70.90 | 70.63 | 73.93 | **+3.03 [+1.75, +4.31]** | +3.30 [+1.99, +4.62] |
| SegEarth-OV | 33.03 | 28.06 | 29.46 | **-3.57 [-4.33, -2.81]** | +1.39 [+0.76, +2.03] |
| ConInfer | 32.24 | 24.28 | 35.76 | **+3.52 [+1.78, +5.26]** | +11.48 [+9.50, +13.47] |
| ProC-SAM3 | 75.19 | 72.69 | 76.75 | **+1.56 [+0.58, +2.54]** | +4.07 [+2.59, +5.55] |

| S_k (pp) | SAM 3 | SegEarth-OV | ConInfer | ProC-SAM3 |
|---|---|---|---|---|
| road | -0.02 [-0.14, +0.11] | +0.29 [-0.00, +0.58] | -0.84 [-1.71, +0.03] | +0.46 [+0.26, +0.66] |
| building | +1.49 [+0.95, +2.02] | -1.37 [-2.11, -0.62] | -2.29 [-4.38, -0.21] | +1.00 [+0.71, +1.30] |
| grass | +1.03 [+0.74, +1.32] | +0.47 [+0.22, +0.71] | -1.78 [-3.02, -0.55] | +0.42 [-0.17, +1.00] |
| tree | -0.06 [-0.79, +0.67] | +0.34 [-0.52, +1.21] | -13.86 [-16.19, -11.53] | +0.27 [-0.27, +0.80] |
| car | +0.05 [+0.02, +0.09] | +0.21 [-0.09, +0.50] | -1.16 [-1.83, -0.50] | +0.04 [-0.03, +0.10] |

## What a surround does besides false positives — descriptive, NOT scored

Rich (H) minus poor (L) surround in class k. S_k inner: the spill in the tile's central 256². Δ recall: of the tile's own k pixels. Δ mIoU: real-class mIoU of the whole tile. Absent: tiles with no k, change in the share of the tile labelled k (pp).

f − a (flat surround vs tile alone): SAM 3 -0.27 [-1.54, +1.00]; SegEarth-OV -4.96 [-5.54, -4.39]; ConInfer -7.96 [-9.55, -6.36]; ProC-SAM3 -2.51 [-3.77, -1.24]

| pipeline | class | S_k inner | Δ recall of k | Δ real mIoU | absent tiles: Δ k-share |
|---|---|---|---|---|---|
| SAM 3 | road | -0.03 [-0.18, +0.12] | +0.05 [-2.56, +2.66] | -0.59 [-1.60, +0.42] | +0.17 (1 tiles) |
| SAM 3 | building | +0.91 [+0.33, +1.49] | +0.68 [+0.28, +1.08] | -0.31 [-1.47, +0.85] | +0.53 (1 tiles) |
| SAM 3 | grass | +0.75 [+0.32, +1.18] | +11.97 [+8.63, +15.31] | +2.95 [+1.63, +4.28] | +0.06 (3 tiles) |
| SAM 3 | tree | +0.19 [-0.39, +0.76] | +0.55 [-0.13, +1.23] | -1.92 [-2.75, -1.09] | +0.48 (1 tiles) |
| SAM 3 | car | +0.02 [-0.03, +0.06] | -1.38 [-5.91, +3.14] | -1.46 [-2.48, -0.44] | +0.07 (52 tiles) |
| SegEarth-OV | road | +0.28 [-0.03, +0.60] | +2.94 [+1.01, +4.88] | +0.91 [+0.41, +1.40] | -0.05 (1 tiles) |
| SegEarth-OV | building | -2.01 [-3.13, -0.89] | -0.44 [-1.46, +0.58] | +1.42 [+0.92, +1.92] | +0.13 (1 tiles) |
| SegEarth-OV | grass | +0.17 [-0.03, +0.37] | +2.10 [+0.26, +3.94] | -1.05 [-1.63, -0.47] | +0.21 (3 tiles) |
| SegEarth-OV | tree | +0.27 [-0.72, +1.26] | -0.12 [-0.61, +0.38] | -2.56 [-3.21, -1.92] | +0.46 (1 tiles) |
| SegEarth-OV | car | +0.07 [-0.45, +0.59] | +3.54 [+1.28, +5.79] | +0.71 [+0.24, +1.18] | +0.24 (52 tiles) |
| ConInfer | road | -0.59 [-1.88, +0.69] | -2.11 [-6.26, +2.05] | +0.19 [-1.40, +1.78] | +0.09 (1 tiles) |
| ConInfer | building | -3.88 [-6.36, -1.41] | -32.72 [-38.77, -26.67] | -5.76 [-7.18, -4.34] | -3.22 (1 tiles) |
| ConInfer | grass | -2.01 [-3.94, -0.09] | +10.47 [+6.15, +14.78] | +5.06 [+3.47, +6.66] | -1.78 (3 tiles) |
| ConInfer | tree | -15.00 [-17.89, -12.11] | -9.90 [-12.04, -7.75] | +6.68 [+5.02, +8.34] | -3.75 (1 tiles) |
| ConInfer | car | -1.49 [-2.51, -0.46] | +12.15 [+7.29, +17.00] | +0.24 [-1.01, +1.49] | -0.99 (52 tiles) |
| ProC-SAM3 | road | +0.27 [+0.06, +0.49] | +5.05 [+3.85, +6.26] | +0.55 [-0.19, +1.29] | +0.15 (1 tiles) |
| ProC-SAM3 | building | +0.14 [-0.17, +0.45] | +0.51 [+0.18, +0.84] | +0.21 [-0.96, +1.38] | +0.35 (1 tiles) |
| ProC-SAM3 | grass | -0.25 [-0.92, +0.43] | +5.16 [+2.66, +7.65] | +0.60 [-0.04, +1.24] | -0.11 (3 tiles) |
| ProC-SAM3 | tree | +0.53 [+0.16, +0.89] | +2.17 [+1.25, +3.09] | -1.12 [-1.94, -0.31] | -0.01 (1 tiles) |
| ProC-SAM3 | car | +0.01 [-0.09, +0.11] | -1.17 [-4.86, +2.52] | -0.56 [-1.54, +0.43] | +0.05 (52 tiles) |

## Batch dependence — descriptive, NOT scored (amendment A1)

| pipeline | a (tile alone) | ab (tile in its recorded batch) | ab − a |
|---|---|---|---|
| ConInfer | 32.24 | 34.17 | +1.93 [+0.23, +3.63] |

| | prediction | measured | |
|---|---|---|---|
| **G** | own decision rule reproduces each prediction (≤ 0.0001) | SAM 3 0.0e+00, SegEarth-OV 0.0e+00, ConInfer 0.0e+00, ProC-SAM3 0.0e+00 | ✅ |
| **G3** | identical labels across pipelines | SAM 3 0, SegEarth-OV 0, ConInfer 0, ProC-SAM3 0 | ✅ |
| **G0** | arm a reproduces each new pipeline's recorded cache (|Δ| ≤ 0.5) | SAM 3 70.77 vs cache 70.77 (Δ +0.00, 113 tiles); SegEarth-OV no cache; ConInfer 32.89 (in its batch, A1) vs cache 32.89 (Δ -0.00, 113 tiles); ProC-SAM3 75.13 vs cache 75.15 (Δ -0.02, 113 tiles) | ✅ |
| **VF1** | context gain c − a > 0 with CI > 0 in all four pipelines | SAM 3 +3.03 [+1.75, +4.31]; SegEarth-OV -3.57 [-4.33, -2.81]; ConInfer +3.52 [+1.78, +5.26]; ProC-SAM3 +1.56 [+0.58, +2.54] | ⛔ |
| **VF2** | max − min of the four c − a ≤ 3.0 | 7.09 | ⛔ |
| **VF3** | ProC-SAM3: grass AND building spill (S_k ≥ +0.25 pp, CI > 0) | grass +0.42 [-0.17, +1.00]; building +1.00 [+0.71, +1.30] | ⛔ |
| **VF4** | ConInfer: S_k < 0 with CI < 0 for ≥ 3 of 5 classes | 4: building, grass, tree, car | ✅ |
| **VF5** | SegEarth-OV: no class spills (S_k ≥ +0.25 pp and CI > 0) | grass +0.47 [+0.22, +0.71] | ⛔ |
| **VF6** | ConInfer: batch effect ab − a > 0 with CI > 0 | +1.93 [+0.23, +3.63] | ✅ |

## Branch (fixed in advance)

⛔ VF1 fails: the four-pipeline claim is Potsdam-only; Vaihingen is reported pipeline by pipeline (c − a > 0 with CI > 0: SAM 3, ConInfer, ProC-SAM3). ⛔ VF3 fails: ProC-SAM3's hazard is Potsdam-only (SAM 3's own replicated). ⭐ VF4 holds: ConInfer's contrast is a property of the pipeline, not of Potsdam: frame-level evidence changes the tile's labels in both families, in opposite directions. ⛔ VF5 fails: the "local evidence does not spill" reading of SegEarth-OV is Potsdam-only. VF6 ✅: the batch dependence is general.
