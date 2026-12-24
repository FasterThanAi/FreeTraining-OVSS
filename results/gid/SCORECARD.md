# GID — scorecard (prereg/predict_gid.md)

- prep test: 30 images, 1680 tiles, shares unlabeled 32.84%, built-up 17.06%, farmland 25.68%, forest 6.18%, meadow 1.29%, water 16.96%
- prep train: 30 images, 1680 tiles, shares unlabeled 33.93%, built-up 9.99%, farmland 38.17%, forest 9.59%, meadow 0.87%, water 7.45%

| gate | eqcal rung A, all tiles | caching run | |
|---|---|---|---|
| G0 SegEarth-OV3 | 32.81 | 32.81 | ✅ |
| G0 SegEarth-OV | 42.48 | 42.45 | ✅ |

| | prediction | measured | |
|---|---|---|---|
| H1 | SegEarth-OV − SegEarth-OV3, full mIoU at A > 0 | **+9.67** (SegEarth-OV 42.48, SegEarth-OV3 32.81; published 46.3 / 42.2, other vocabulary) | ✅ |
| ⭐ H2 | SegEarth-OV3 − SegEarth-OV, land at C > 0, interval > 0 | **-5.82** [-9.21, -2.43], 30 images; draws -6.81, -5.55, -5.10 | ⛔ |
| H3 | lever 1 (land B − A): SAM 3 > CLIP | SAM 3 **+6.69**, CLIP **+3.58** | ✅ |
| H4 | CLIP τ = 0.1 discards < 1% of labelled px | **0.00%** | ✅ |

Land cover at A: SegEarth-OV3 − SegEarth-OV **-15.12** [-19.96, -10.28]; rung C land: SegEarth-OV3 48.40, SegEarth-OV 54.22.

**Branch: H1 ✅ H2 ⛔ → the reversal survives equal calibration on real 4 m imagery; with the simulation, the cause is sensor, region or labels, not resolution alone.**
