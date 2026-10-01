# Lever 2 across splits — fit (w, τ) on one, evaluate exactly on another

- source (fit): `/home/priyanshu/outputs/vaihingen_train_ctx_full/cache` | **344** tiles
- destination (evaluate): `/home/priyanshu/outputs/vaihingen_ctx_full/cache` | **398** tiles, **every pixel**, no subsample
- published τ **0.1** | objective **`real`** | catch-all `clutter`

The splits share no filenames. The rule is `pred = argmax(w·s)` then keep if the **raw** score clears τ — verified line-by-line against `segearthov3_segmentor.py:496-508`, and evaluated with the same `hist_at` the fit uses, so the two cannot drift.

✅ **Gate:** published-τ reproduces **63.54** against an expected **63.54**.

## Arms

| arm | mIoU | Δ vs published |
|---|---|---|
| A  published τ, no scale | **63.54** | **+0.00** |
| B  per-class τ from src | **65.12** | **+1.58** |
| C  + per-class scale from src | **64.90** | **+1.36** |
| D  (w, τ) fitted on dst | **66.17** | **+2.63** |

⭐ **Lever 2 over lever 1, on held-out tiles: -0.22 mIoU.**

⚠️ **Arm D fits on the evaluation labels.** It bounds what any transfer could reach; it is not a method.

## Fitted on the source

| class | w | τ | IoU published | IoU lever 1 | IoU lever 2 | Δ (C−B) |
|---|---|---|---|---|---|---|
| road | **1.264** | 0.000 | 77.80 | 81.50 | 81.25 | **-0.25** |
| building | **0.707** | 0.360 | 90.34 | 91.05 | 89.80 | **-1.25** |
| grass | **2.124** | 0.010 | 59.32 | 63.08 | 64.15 | **+1.07** |
| tree | **1.226** | 0.240 | 77.04 | 77.66 | 77.39 | **-0.26** |
| car | **0.589** | 0.940 | 71.17 | 72.10 | 72.08 | **-0.02** |
| clutter *(catch-all)* | **0.729** | — | 5.60 | 5.34 | 4.74 | **-0.60** |

## Permutation control — does the argmax REORDERING transfer?

Arm C's `w` shuffled among the 5 real classes with τ held at arm C's values, 200 draws. This isolates the reordering from the fact that some classes were scaled at all.

| | Δ vs published |
|---|---|
| **real assignment (arm C)** | **+1.36** |
| shuffled, mean | +0.82 |
| shuffled, p95 | +1.76 |
| shuffled, max | +1.85 |
| matching or beating the real one | **29.0%** |

## Verdict

⛔ **Lever 2 does NOT transfer: -0.22 over lever 1.** The scale is fitted to the source split and does not survive the move.

⚠️ Quote the per-class table, never the mean alone.

## Deployed

`/home/priyanshu/SegEarth-OV-3/configs/cfg_vaihingen_ctx_scale.py`, written from the fit rather than transcribed. `eval.py` should report **64.90** against the published-τ **63.54**.
