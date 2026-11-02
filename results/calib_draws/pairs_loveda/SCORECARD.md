# LoveDA pair intervals with spatial scene units — amendment A1 of prereg/predict_calibration_draws.md

Same recorded runs and draws (`results/audit_wave2/runs/loveda_*`). Only the scene unit changes: 17 id blocks of 100
become the 175 4×4-tile blocks of the reassembled layout (`results/loveda_blocks/scene_map_block4.json`).

| pair | A, id blocks (17) | A, spatial blocks (175) | C, id blocks | C, spatial blocks | rung-C verdict |
|---|---|---|---|---|---|
| RSCLIP − SegEarth-OV | +0.95 [+0.77, +1.13] | +0.95 [+0.66, +1.25] | −0.88 [−1.11, −0.65] | −0.88 [−1.23, −0.54] | resolved, behind, both |
| RSCLIP − RSCLIP (SegEarth-OV vocabulary) | +0.73 [+0.52, +0.93] | +0.73 [+0.39, +1.06] | −1.00 [−1.22, −0.78] | −1.00 [−1.41, −0.60] | resolved, behind, both |
| ConInfer-b50 − SegEarth-OV | +3.65 [+1.79, +5.50] | +3.65 [+2.33, +4.96] | +0.13 [−1.33, +1.59] | +0.13 [−0.88, +1.14] | not resolved, both |
| ConInfer-b50 − ConInfer-b8 | +2.71 [+1.98, +3.44] | +2.71 [+1.92, +3.49] | +3.51 [+2.68, +4.34] | +3.51 [+2.71, +4.31] | resolved, both |

**P1 ✅ 4 of 4 verdicts unchanged.** Intervals over spatial blocks are 0.7–1.6× as wide as over id blocks. The
recorded draws themselves are still tile-random (results/loveda_blocks/check.md); arms S-block / S-comp test that.
