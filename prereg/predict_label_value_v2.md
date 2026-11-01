# Pre-registration: label value on Vaihingen and UAVid (extends `prereg/predict_label_value.md`)

**Written 1 Nov 2026, before the train-split caches exist and before any curve below is computed.** Committed first.
`predict_label_value.md` stays as scored (LoveDA, Potsdam, DLRSD; L1–L4 ✅); nothing in it is re-scored.

## 1. What changes

Same quantity (LEV), same fit (lever 1, objective `real`), same grid (n = 0, 5, 10, 25, 50, 100, 200; 20 subsets per
n per draw; 3 recorded fair-eval draws), same steps and control. Two datasets are added, the two that calibrate on a
**separate train split**:
- **Vaihingen:** calibration from the 344 train tiles, evaluation on all 398 val tiles.
- **UAVid:** calibration from the 200 real train frames (augmented copies excluded), evaluation on all 70 val frames.

The CLIP methods' train caches were deleted after fair eval; they are re-cached **histogram-only** with the exact
config, overrides and grid of `run_fair_eval.sh` (`scripts/run_label_value_v2.sh`), as phase 2 of resolvability did
for the val caches. Steps available here: the CLIP lineage (`-pub` variants) and the SAM 3 control; no ConInfer or
ProC-SAM3 records exist on these two datasets.

⚠️ **What is already known, stated so the predictions are read correctly.** Every method's n = 0 and n = 200 values
are the recorded fair-eval A_land and B_land, so whether a step is reachable at 200 tiles is already decided by
`results/fair/`. **Only the intermediate curve, and therefore the LEV value itself, is new.** L5 and L7 are
consequently near-certain bookkeeping; L6 and L8 carry the information.

## 2. Gates (as V0–V2, plus)
- **V0** draws reproduce their recorded calibration and evaluation digests (now with a separate calibration cache).
- **V1** n = 0 = recorded A_land and n = 200 = recorded B_land, within 0.05, for every method and draw. A re-cached
  train split that fails V1 is dropped and reported, never substituted.
- **V2** identical ground truth across methods on evaluation **and** calibration tiles.

## 3. Predictions
Let S⁺ be the positive published steps on Vaihingen and UAVid together.
- **L5** at least half of S⁺ have LEV ≤ 200.
- **L6 ⭐** the median LEV of those is ≤ 50 tiles.
- **L7** (control) SegEarth-OV → SegEarth-OV3 has LEV > 200 on both datasets.
- **L8 ⭐** pooled over all five datasets, L1 (≥ half of positive steps ≤ 200) and L2 (median ≤ 50) still hold.

## 4. Branches
| outcome | written |
|---|---|
| L6 and L8 hold | the median-12 headline is a five-dataset result |
| L6 fails, L8 holds | the two separate-calibration datasets are dearer; reported per dataset, headline pooled |
| L8 fails | the headline is restated per dataset; the three-dataset result stands as scored, not as general |

## 5. Amendments
(none)
