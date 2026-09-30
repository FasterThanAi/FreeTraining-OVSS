# Pre-registration: the prototype head, alone, with few tiles, and with NO labels

**Committed 30 Sep 2026, before any of these arms has been run on real data.**
Script: `scripts/proto_ablate.py`, tests: `scripts/test_proto_ablate.py`.

The prototype head passed on Potsdam (C′ − C +1.87 ± 0.84) and on Vaihingen (+1.51 ± 0.45). Three
questions a reviewer will ask, none of which those runs answer:

1. **Does it work without the levers?** Every recorded number is head + lever 1 or head + both.
2. **How many labelled tiles does it need?** Prototypes came from 200 (Potsdam) or 344 (Vaihingen)
   tiles, and α was picked on about 240 more.
3. **Does it need labels at all?** If not, the "few-shot" objection goes away.

## Design: CPU only, on the caches that already exist

- **The same folds, the same paired 20 000 px/tile subsample, and the same exact held-out
  evaluation as `proto_head.py analyse`.** Potsdam uses random folds (seed 0). Vaihingen uses
  folds by area (`--group-re '^(area[0-9]+)_'`).
- **The same head (v2):** `argmax_c [log s_c + α cos_c + log w_c]`, with the threshold on the raw
  score, and the same α grid.

### Prototype sets

| set | built from | labels read |
|---|---|---|
| **full** | all calibration tiles, as recorded | yes |
| **n5, n10, n25, n50, n100** | n tiles drawn from the calibration tiles, 3 draws each, `default_rng(1000·n + d)` | yes, n tiles |
| **pseudo** ⭐ | all calibration tiles. Per class, the 30% most confident pixels that **SAM 3 itself** assigns to it (text argmax), at the 1500 already-sampled pixels | **none** |

A class with no prototype (absent from a small draw, or never predicted) gets the mean cosine of
the other classes, so it is pushed neither way.

⚠️ **One disclosed leak in `pseudo`:** the 1500 pixels per tile were sampled from *labelled* pixels
(`gt > 0`), so the pool excludes unlabelled pixels. It carries no class information. The eroded
boundary pixels on Vaihingen and the ignore pixels are a few percent of the image.

### Arms, per set

| arm | α | τ | w | labelled tiles used on the target dataset |
|---|---|---|---|---|
| **alone** | fitted on the calibration folds | published | 1 | prototypes + ~240 (for α) |
| **alone, α transferred** ⭐ | **fixed from the OTHER dataset**: Potsdam 16 (Vaihingen's), Vaihingen 32 (Potsdam's) | published | 1 | **prototypes only**, and **0** for `pseudo` |
| head + lever 1 | fitted | fitted | 1 | as recorded |
| head + both levers | fitted | fitted | fitted | as recorded. Only for full, n25 (3 draws) and pseudo, because lever 2 is slow |

Both α values come from runs that have **already been recorded** (Potsdam v2 α = 32 in 5/5 folds,
Vaihingen α = 16 in 5/5 folds), so the transferred values are fixed before this run.

## Gates

| gate | condition |
|---|---|
| **G1** | the `full` set reproduces the recorded `proto_head` run: every fold's A, B′ and C′ within **0.02**, and the same α in every fold. If it fails, nothing is read. |
| H1 | α = 0 is the pipeline (asserted in `test_proto_head.py`) |

**The references for G1:**
- Vaihingen: `results/proto/vaihingen_head.json`.
- Potsdam: the **v2** json. ⚠️ The file in the repo is the v1 run, so the v2 file must be pushed
  first.

## Predictions, the same on both datasets. Each is scored per dataset

The gate is mean − 2·sd > 0 and all 5 folds positive, on paired full-mIoU gains.

| | prediction | prior |
|---|---|---|
| **A1** | the head **alone** (labelled full prototypes, α fitted, published τ, no levers) clears the gate | 70% |
| **A2** | head alone gains **more** than head on top of both levers, because lever 2 partly overlaps | 50% |
| **T1** | **25 tiles** (mean of 3 draws) keep ≥ **80%** of the full-set gain on top of both levers | 60% |
| **T2** | **5 labelled tiles in total** (α transferred, no levers) keep ≥ **50%** of the full-set gain under the same rule | 55% |
| **Z1** ⭐ | **fully label-free** (pseudo prototypes, α transferred, published τ, no levers) clears the gate | **35%** |
| **Z2** | pseudo prototypes with α fitted and both levers keep ≥ **50%** of the labelled full-set C′ − C | 40% |

**Why Z1's prior is low:**
- Confident pixels are the easy ones, so their prototypes may miss exactly the confused tree/grass
  pixels.
- SAM 3's own tree/grass confusion is what the head is meant to correct, and pseudo-labels inherit
  it.
- The transferred α comes from a different sensor.

## Closure

- ⛔ **One pseudo-label rule (top 30% per predicted class) and one α transfer.** If Z1 fails, there
  is no second threshold, no iterative re-labelling, and no α tuned on the target.
- ⛔ **No other tile counts** after the curve is seen.
- **If Z1 holds on both datasets,** the head can be described as label-free given one α per
  sensor, with the α transfer stated. That claim is still bounded by two datasets.
- **If Z1 fails,** the method is reported as **few-shot calibrated**, with T1/T2 giving the
  budget, and Tip-Adapter (Zhang et al., ECCV 2022) is cited as the nearest precedent for the
  fusion either way.
