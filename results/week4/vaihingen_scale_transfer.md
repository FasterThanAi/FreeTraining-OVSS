# Lever 2 across splits — fit (w, τ) on one, evaluate exactly on another

- source (fit): `/home/priyanshu/outputs/vaihingen_train_full/cache` | **344** tiles
- destination (evaluate): `/home/priyanshu/outputs/vaihingen_full/cache` | **398** tiles, **every pixel**, no subsample
- published τ **0.1** | objective **`real`** | catch-all `clutter`

The splits share no filenames. The rule is `pred = argmax(w·s)` then keep if the **raw** score clears τ — verified line-by-line against `segearthov3_segmentor.py:496-508`, and evaluated with the same `hist_at` the fit uses, so the two cannot drift.

✅ **Gate:** published-τ reproduces **60.75** against an expected **60.75**.

## Arms

| arm | mIoU | Δ vs published |
|---|---|---|
| A  published τ, no scale | **60.75** | **+0.00** |
| B  per-class τ from src | **62.73** | **+1.98** |
| C  + per-class scale from src | **63.01** | **+2.26** |
| D  (w, τ) fitted on dst | **63.88** | **+3.13** |

⭐ **Lever 2 over lever 1, on held-out tiles: +0.28 mIoU.**

⚠️ **Arm D fits on the evaluation labels.** It bounds what any transfer could reach; it is not a method.

## Fitted on the source

| class | w | τ | IoU published | IoU lever 1 | IoU lever 2 | Δ (C−B) |
|---|---|---|---|---|---|---|
| road | **1.818** | 0.000 | 75.99 | 78.23 | 78.85 | **+0.62** |
| building | **0.605** | 0.250 | 87.21 | 88.50 | 87.33 | **-1.17** |
| grass | **2.622** | 0.005 | 52.09 | 56.12 | 58.11 | **+1.99** |
| tree | **1.932** | 0.150 | 74.16 | 74.34 | 74.00 | **-0.34** |
| car | **0.424** | 0.540 | 68.67 | 72.28 | 73.85 | **+1.57** |
| clutter *(catch-all)* | **0.424** | — | 6.37 | 6.90 | 5.90 | **-1.00** |

## Permutation control — does the argmax REORDERING transfer?

Arm C's `w` shuffled among the 5 real classes with τ held at arm C's values, 200 draws. This isolates the reordering from the fact that some classes were scaled at all.

| | Δ vs published |
|---|---|
| **real assignment (arm C)** | **+2.26** |
| shuffled, mean | +0.44 |
| shuffled, p95 | +2.28 |
| shuffled, max | +2.52 |
| matching or beating the real one | **5.5%** |

## Verdict

⚠️ **Positive (+0.28) but the permutation control is not beaten** — 5.5% of shuffles match or exceed it. Consistent with scaling *some* classes helping, not with this particular assignment carrying across.

⚠️ Quote the per-class table, never the mean alone.

## Deployed

`/home/priyanshu/SegEarth-OV-3/configs/cfg_vaihingen_scale.py`, written from the fit rather than transcribed. `eval.py` should report **63.01** against the published-τ **60.75**.
