# Pre-registration: do the two levers still add on top of context?

**Written 30 Sep 2026, BEFORE the run.** `git log` is the timestamp. Not edited afterwards.

## The question, and why it is not obvious

Context (arm c) is an **evidence** change: it changes the scores SAM 3 produces. Every evidence
change measured before was **absorbed by lever 2**:

| evidence change | gain before the levers | after both levers |
|---|---|---|
| test-time augmentation (`TTA_RESULTS.md`) | +0.42 | +0.06 |
| self-exemplars (`SELF_EXEMPLAR_RESULTS.md`) | +2.12 | −0.40 |
| context (this) | **+4.20** | **?** |

And context repaired the **same class** lever 2 repaired on Potsdam: `tree` +10.33 from context,
+21.17 from lever 2 (`ARGMAX_SCALING_RESULTS.md`). So absorption is a live possibility.

⭐ **But there is a reason to expect it NOT to be absorbed.** Test-time augmentation and exemplars
did not change how well SAM 3 **separates** tree from grass (exemplars: pair AUC 0.874 → 0.867). A
scale can only move a class's overall level, so it absorbs any change that only moves levels.
Context adds information from outside the tile, which could change the **ranking** of pixels, and
a scale cannot reproduce a ranking change.

## Protocol (identical to the recorded Potsdam lever run, except the input)

1. Cache arm c (the materialized windows, labels *ignore* outside each tile):

       cd ~/SegEarth-OV-3
       python ~/FreeTraining-OVSS/scripts/measure_discard_rate.py \
           --config configs/cfg_potsdam_ctx_c.py \
           --img-dir ~/data/potsdam_ctx_c/img_dir/val --ann-dir ~/data/potsdam_ctx_c/ann_dir/val \
           --cache-full --cache-stride 2 --out ~/outputs/potsdam_ctx_full

2. Fit and score, **same settings as `results/week4/argmax_reorder_potsdam.md`**: τ 0.1, 5 folds,
   seed 0, objective `real`, subsample 40,000 px/tile, scale range 0.40–2.50. The fold partition
   depends only on the seed and the tile names, and the names are identical, so **every fold holds
   the same tiles as the recorded run** and the comparison is paired by fold.

       cd ~/FreeTraining-OVSS
       python scripts/argmax_reorder.py --cache ~/outputs/potsdam_ctx_full/cache --tau 0.1 \
           --md results/context/levers_potsdam.md

Recorded tile-level run, per fold (A / B / C):
58.33/58.07/62.59 · 58.00/58.74/63.21 · 57.35/58.24/63.40 · 57.88/58.85/64.07 · 57.65/58.28/63.24.
C − B **+4.86 ± 0.35**.

## Gates

- **G0.** The cache run reproduces arm c: mIoU **62.07 ± 0.10** (stride 2 affects only the stored
  cache, not the reported metric).
- **G1.** The script's own subsample gate passes (≤ 0.15).
- **G2.** Rung A on the context cache averages about 62.1 across folds (it *is* arm c).

## Predictions

| | prediction | point |
|---|---|---|
| **L1** | the levers still help on context: C − A ≥ +2.0, every fold positive, mean − 2sd > 0 | +3.0 |
| **L2** | lever 2 is **partly** absorbed: C − B on context **< +4.86** | +2.5 |
| ⭐ **L3** | **context survives the levers**: C(context) − C(tile) **≥ +1.0**, positive in 5/5 folds (paired by fold) | +2.0 |
| **L4** | `tree`'s fitted scale on context is **smaller** than on the tile (context already did part of its job) | |

## Branches, fixed now

| outcome | reading |
|---|---|
| ⭐ **L3 holds** | Context and the levers **add**. The new best Potsdam configuration is context + both levers; verify it end to end (`reorder_deploy.py` on this cache, then `eval.py` on the windows) before quoting an absolute. |
| **L3 fails, C(context) ≈ C(tile)** | Sixth substitution: context and lever 2 repair the same error. Context is then the **label-free route** to about the same endpoint the levers reach with ~200 labelled tiles, which is still the stronger practical statement. |
| **C(context) < C(tile)** | Context hurts the calibrated pipeline. Report it; context stays a label-free result only. |

**Vaihingen is not included.** Its lever 2 is null on tiles (+0.28, fails its permutation
control), so the absorption question does not arise there. ⛔ No dataset or setting is added after
seeing the Potsdam result.

## Cost

GPU ~31 min for the cache (one arm). The cache at stride 2 is estimated at ~7–8 GB; the script
estimates the size and refuses if the disk is short. The lever fit is CPU, ~30–60 min.
