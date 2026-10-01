# Scaled argmax — deployment fit and prediction

- cache: `/home/priyanshu/outputs/potsdam_ctx_full/cache`  |  tiles: **2016**  |  calibration: **200**, held out: **1816** (seed 0)
- published τ: **0.1**  |  objective **`real`**

## Predicted, on the held-out tiles

| rung | scale | thresholds | mIoU |
|---|---|---|---|
| baseline | — | published 0.1 | 61.97 |
| **per-class τ** | — | fitted | **62.05** (+0.08) |
| **+ class scale** | fitted | fitted | **65.75** (+3.78) |

⚠️ Rung 3 is quoted **debiased**: the exact rung 2 plus the subsampled increment. Its raw subsampled absolute is 65.79, which carries the subsample's own offset and is NOT what eval.py prints — the offset cancels in the increment but not in the level.

⭐ **The increment that matters is +3.70** — the scale over the thresholds, both measured on the same subsampled pixels. Beating the baseline proves nothing here; per-class τ already does that.

⚠️ Rungs 1–2 are exact over every pixel; rung 3 is over a 40000-px/tile subsample. Rung 2 recomputed on that same subsample gives 62.09, a drift of **0.025** mIoU — the increment above uses the subsampled rung 2, so the sampling difference is not credited to the scale.

## Fitted parameters

| class | scale `w` | τ **without** scale *(rung 2 cfg)* | τ **under** scale *(rung 3 cfg)* |
|---|---|---|---|
| road | **1.017** | 0.070 | 0.070 |
| building | **1.855** | 0.220 | 0.220 |
| grass | **0.530** | 0.090 | 0.085 |
| tree | **3.313** | 0.020 | 0.035 |
| car | **0.705** | 0.210 | 0.210 |
| clutter *(catch-all)* | **0.428** | 0.085 | 0.085 |

The segmentor echoes whichever vector it loads, so `grep "per-class prob_thd" <log>` should match the third column for the tau-only config and the fourth for the scaled one.


## Predicted per-class IoU — compare directly against eval.py

| class | A published τ | B per-class τ | C + scale | B−A | C−B |
|---|---|---|---|---|---|
| road | 74.07 | 75.84 | 75.70 | +1.78 | **-0.27** |
| building | 89.05 | 88.76 | 89.03 | -0.29 | **+0.27** |
| grass | 63.85 | 63.76 | 68.24 | -0.09 | **+4.60** |
| tree | 47.53 | 47.83 | 64.66 | +0.30 | **+16.79** |
| car | 80.97 | 81.54 | 83.44 | +0.58 | **+1.82** |
| clutter *(catch-all)* | 16.35 | 14.57 | 13.70 | -1.78 | **-1.00** |

⚠️ Every column is a **prediction**. Compare each against the matching `eval.py` table class by class — an aggregate that agrees can hide two classes that disagree in opposite directions, and an aggregate that disagrees says nothing about which class caused it.


## Run it — three passes, same tiles

⭐ Copy this whole block. The `&&` are load-bearing: each pass gates the next, so one failure stops the chain instead of producing three tracebacks for one cause.

```bash
cd ~/SegEarth-OV-3 && \
  python eval.py ./configs/cfg_potsdam_ctx_c.py --cfg-options test_dataloader.dataset.ann_file=/home/priyanshu/splits/potsdam_ctx_heldout.txt && \
  python eval.py ./configs/cfg_potsdam_ctx_tauonly.py && \
  python eval.py ./configs/cfg_potsdam_ctx_reorder.py
```

Each printed mIoU should match its predicted row above. Per-class values may differ by a few hundredths: the cache stores `conf` as float16 and rung 3 is subsampled.

`configs/cfg_potsdam_ctx_tauonly.py` written.
`configs/cfg_potsdam_ctx_reorder.py` written.

⛔ If pass 3 does not reproduce its prediction, **do not adjust the number** — find out which side is wrong. `verify_argmax_reorder.py` says the two rules are identical, so a disagreement means the config, the split, or the cache is not what this script assumed.
