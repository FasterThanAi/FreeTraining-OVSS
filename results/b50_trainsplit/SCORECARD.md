# ConInfer batch 50 and LoveDA train-split prices — scorecard (prereg/predict_coninfer_b50_loveda_trainsplit.md)

## Part A — ConInfer at its published batch size (50)

| dataset | full A, batch 8 | full A, batch 50 | Δ | land A / C, b8 | land A / C, b50 | C gap to SegEarth-OV, b8 | C gap, b50 | A1 same draws | OOM fallback |
|---|---|---|---|---|---|---|---|---|---|
| loveda | 36.99 | 39.79 | +2.80 | 39.11 / 41.09 | 41.74 / 44.60 | -3.38 | +0.13 | ✅ | none |
| potsdam | 47.32 | 50.52 | +3.19 | 53.33 / 57.33 | 56.08 / 60.71 | -1.79 | +1.60 | ✅ | none |

## Part B — LoveDA priced with calibration from the train split

| kind | older → newer | step at A (in-split draws) | step at A (val, all tiles) | LEV in-split | LEV train | per draw (train) |
|---|---|---|---|---|---|---|
| step | MaskCLIP-pub → SCLIP-pub | +4.95 | +4.86 | 8 | 11 | 10, 11, 14 |
| step | SCLIP-pub → GEM-pub | +2.21 | +2.24 | 4 | 5 | 7, 6, 4 |
| step | GEM-pub → ClearCLIP | +0.29 | +0.30 | < 1 | < 1 | < 1, < 1, < 1 |
| step | ClearCLIP → NACLIP | -0.43 | -0.40 | 0 | 0 | 0, 0, 0 |
| step | NACLIP → SegEarth-OV | +4.40 | +4.36 | 17 | 24 | 21, 28, 31 |
| step | SegEarth-OV → ConInfer | +0.94 | +0.94 | 2 | 3 | 4, 3, 3 |
| step | SegEarth-OV3 → ProC-SAM3 | -0.65 | absent | 0 | absent |  |
| control | SegEarth-OV → SegEarth-OV3 | +9.51 | +9.56 | > 200 | > 200 | > 200, > 200, > 200 |
| lineage | MaskCLIP-pub → SegEarth-OV | +11.41 | +11.36 | > 200 | > 200 | > 200, > 200, > 200 |

- T0 (evaluation caches reproduce their records at the published τ): {"ClearCLIP": 0.0, "ConInfer": 0.0, "GEM-pub": 0.0, "MaskCLIP-pub": 0.0, "NACLIP": 0.0, "SCLIP-pub": 0.0, "SegEarth-OV": -0.0, "SegEarth-OV3": 0.0}
- absent: ['ProC-SAM3 (calibration split)']

## Scorecard

| | measured | |
|---|---|---|
| C1 | LoveDA eval.py mIoU at batch 50 39.79 (bar ≥ 38.16; published 39.33) | ✅ |
| C2 | loveda +0.13, potsdam +1.60 (bar ≤ +0.3 on both) | ⛔ |
| C3 | loveda +2.80, potsdam +3.19 (bar: a change of at least 0.5 on one) | ✅ |
| T1 | median reachable price, train calibration 5.1 vs in-split 4.1 (bar: higher) | ✅ |
| T2 | 5 of 5 in-split positive steps still ≤ 200 train tiles (a step no longer positive counts as reached) (bar ≥ 3) | ✅ |
| T3 | control SegEarth-OV → SegEarth-OV3: > 200 (bar > 200) | ✅ |

Gates: Part A (A0 rule check / A1 same draws) ✅; Part B (T0) ✅.

**Pre-registered branches:** C1 ✅ → the reproduction gap is the batch; ConInfer rows report batch 50 beside batch 8. C2 ⛔ → the challenger claim is restated for ConInfer at its published batch. T1 ✅ T2 ✅ → prices are dearer with out-of-split labels but small steps stay cheap; both columns reported.

