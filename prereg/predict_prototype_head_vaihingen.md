# Addendum: prototype head v2 on Vaihingen, with the rule unchanged

**Committed 30 Sep 2026, before any Vaihingen feature map or prototype exists.** This is the
replication `prereg/predict_prototype_head_v2.md` requires after Q1 held on Potsdam
(C′ − C +1.87 ± 0.84, 5/5).

## Why Vaihingen

- **Same six prompts as Potsdam, byte for byte.** The difference is the sensor (IRRG, 9 cm).
- **The starved class is the MIRROR of Potsdam's.** On Vaihingen it is `grass` (P 85.6 / R 57.1),
  and 19.0% of `grass` pixels are lost to `tree` (VAIHINGEN_RESULTS §11). On Potsdam the starved
  class was `tree`, lost to `grass`.
- **Lever 2 alone could not separate that pair here:** +0.28 transferred, and it failed its
  permutation control. The pair is right and a per-class scale is the wrong tool. A prototype
  changes the pair ranking itself, so if the Potsdam mechanism is real, this is where it should
  show.

## Unchanged from v2 (code: `scripts/proto_head.py analyse --version 2`, no edits)

- **The head:** `pred = argmax_c [log s_c + α·cos_c + log w_c]`, then keep the pixel if the raw
  `s_pred ≥ τ_pred`.
- **The α grid:** {0, 1, 2, 4, 8, 16, 32, 64, 128}.
- **How α is chosen:** best real-class mIoU after the τ refit, on the calibration folds only.
- **The lever fits:** τ grid, `w` grid 0.40–2.50, and geometric-mean renormalisation.
- **Everything else:** 5 folds, seed 0, the paired 20 000 px/tile subsample, objective real-class
  mIoU, prototypes from SAM 3 `vision_features` (1500 px/tile), and published τ = **0.1**.

## What has to differ, because the dataset's layout differs. Fixed here, not after the run

| | Potsdam | **Vaihingen** | why |
|---|---|---|---|
| prototype tiles | 200 calibration tiles of one split | **all 344 train tiles** | Vaihingen's calibration split *is* train; this is the same set its lever fits used (VAIHINGEN_RESULTS §10) |
| scored tiles | 300 held out | **300 of the 398 val tiles**, drawn with `default_rng(0)` | same count; no train tile is ever scored (checked in code) |
| folds | random | ⭐ **group-disjoint by source area** (`--group-re`) | tiles of one area are correlated; on UAVid a frame-level split leaked +0.54 mIoU. The area is read from the tile name. **If the names do not carry it, stop and record this addendum as not run.** |
| T (text-only) cache | from the self-exemplar screen | **built by `proto_head.py run --build-T`** (stride 2) | gate G0: it must reproduce `model.predict` within 1e-3 on 5 tiles, or the run stops and the cache is deleted |

## Gates

| gate | condition |
|---|---|
| **G0** | the T cache equals the pipeline (above) |
| **H1** | α = 0 reproduces T's histograms exactly (asserted in code) |
| **H0′** | T rung A lies within **2.0** of the published 60.76. This is a sanity check, not a reproduction: 300 of 398 tiles on a subsample. |
| **H2′** | fused pair AUC (tree, grass) ≥ text on held-out, pooled |

## Predictions

| | prediction |
|---|---|
| **V1** ⭐ | **C′ − C ≥ +1.0, mean − 2sd > 0, 5/5 folds.** The same bar as Potsdam. |
| **V2** | `grass` has the largest real-class ΔIoU at C′ (the mirror of Potsdam) |
| **V3** | α > 0 in 5/5 folds |
| **V4** | B′ − B > C′ − C |

**Honest prior on V1: about 30%.** Against it:

- **Power.** Vaihingen's fold baselines spanned 6.5 mIoU (VAIHINGEN_RESULTS §6), and group folds
  are wider than random ones.
- **Mass.** Only 19% of `grass` is lost to `tree`, against 47% of Potsdam `tree` lost to `grass`.

## Closure

- **If V1 fails,** the prototype head is reported as a **Potsdam result that did not replicate on
  its mirror dataset**, together with the V2–V4 readings. ⛔ No retuning: no second fusion form, no
  change to α or the grid, no random folds, no change of prototype source.
- **If V1 holds,** the head is a two-dataset result. The next step is an end-to-end `eval.py`
  verification on Potsdam, which needs a segmentor change; that change is pre-registered
  separately.
