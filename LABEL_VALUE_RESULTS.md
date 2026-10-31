# The label value of a published step — scored 31 Oct 2026

`prereg/predict_label_value.md` (committed before the script existed), code `scripts/label_value.py`
(+ `test_label_value.py`, LABEL-VALUE-SELFTEST PASS), runner `scripts/run_label_value.sh`. Results
`results/label_value/{loveda,potsdam,dlrsd}.json`, `SCORECARD.md`. CPU only, from the recorded fair-eval caches.

**The quantity.** LEV(old → new) = the number of labelled calibration tiles the older method needs, with its
per-class threshold fitted on them (lever 1), to reach the newer method's land-cover mIoU at its published setting,
on the same evaluation tiles. Curve: mean over the 3 recorded fair-eval draws × 20 random subsets of each draw's 200
calibration tiles, at n = 0, 5, 10, 25, 50, 100, 200.

## Gates

| | | |
|---|---|---|
| V0 | every draw reproduces its recorded calibration and evaluation digests | ✅ all methods, 3 datasets |
| V1 | n = 0 = recorded A_land, n = 200 = recorded B_land | ✅ max deviation **0.00** |
| V2 | identical evaluation ground truth across methods | ✅ |
| | methods absent | none |

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| ⭐ **L1** | ≥ half of positive published steps have LEV ≤ 200 | **8 of 12** | ✅ |
| **L2** | median LEV of those ≤ 50 tiles | **12 tiles** | ✅ |
| **L3** *(control)* | backbone gap SegEarth-OV → SegEarth-OV3 LEV > 200 on all 3 | 3 of 3 | ✅ |
| **L4** | four-year lineage MaskCLIP → SegEarth-OV LEV > 200 on all 3 | 3 of 3 | ✅ |

**Pre-registered branch: L1, L2, L3 hold → half of the published steps are worth fewer labelled tiles than the
fair-eval budget, and a backbone change is worth more than 200.**

## Per step (land cover; "step at A" = newer − older at their published settings)

| dataset | older → newer | step at A | LEV (tiles) | per draw |
|---|---|---|---|---|
| LoveDA | MaskCLIP → SCLIP | +4.95 | **8** | 8, 5, 9 |
| LoveDA | SCLIP → GEM | +2.21 | **4** | 5, 3, 5 |
| LoveDA | GEM → ClearCLIP | +0.29 | **< 1** | |
| LoveDA | NACLIP → SegEarth-OV | +4.40 | **17** | 18, 15, 17 |
| LoveDA | SegEarth-OV → ConInfer | +0.94 | **2** | 3, 2, 2 |
| Potsdam | GEM → ClearCLIP | +5.06 | **116** | >200, 69, 98 |
| Potsdam | SegEarth-OV3 → ProC-SAM3 | +0.62 | **111** | 139, 200, 38 |
| DLRSD | SCLIP → GEM | +0.63 | **41** | 44, 41, 39 |
| Potsdam | MaskCLIP → SCLIP | +6.41 | > 200 | |
| Potsdam | NACLIP → SegEarth-OV | +6.78 | > 200 | |
| DLRSD | MaskCLIP → SCLIP | +6.75 | > 200 | |
| DLRSD | NACLIP → SegEarth-OV | +3.04 | > 200 | |
| *control, all 3* | SegEarth-OV → SegEarth-OV3 | +7.15 to +12.60 | **> 200** | |
| *all 3* | MaskCLIP → SegEarth-OV (2022 → 2025) | +9.31 to +16.74 | **> 200** | |

Steps that are not positive at the published setting (LEV 0): 2 on LoveDA, 3 on Potsdam, 2 on DLRSD (7 of 19). These are
counted out of L1's denominator, as pre-registered.

## Reading

1. ⭐ **On LoveDA every published step in the CLIP lineage is worth at most 17 labelled tiles**; four of five are
   worth ≤ 8. Five labelled tiles already raise every CLIP method but ConInfer (+0.54) by +2.4 to +4.4 land-cover mIoU there
   (MaskCLIP-pub 26.76 → 31.16).
2. **The large steps are not purchasable.** The biggest single steps (Potsdam/DLRSD MaskCLIP → SCLIP, NACLIP →
   SegEarth-OV, +3 to +7) and the whole 2022 → 2025 lineage stay out of reach of threshold calibration, and so does
   the SAM 3 backbone (the control). The measure separates small steps from large ones; it does not call
   everything cheap.
3. **The value depends on the dataset**, in the same order as everything else in the project: LoveDA cheapest
   (median 4), Potsdam and DLRSD dearer. LoveDA's published τ is the most off-level for CLIP pipelines.
4. ⚠️ **Small label budgets can hurt.** SAM 3 pipelines (LoveDA, Potsdam) and every method on DLRSD (17 classes,
   stratified draws) score **below** their published setting at n = 5–10 (e.g. DLRSD MaskCLIP 21.44 → 14.14 at 5
   tiles). LEV reads the first grid point at or above the target, so a dip does not shorten it, but it means "a few
   labels" is not free on every dataset.

## Limits, stated before a reviewer does

- **Lever 1 only.** Both levers would lower every LEV (rung C > B everywhere); these are upper bounds.
- **Three datasets.** Vaihingen and UAVid calibrate on a train cache that has no histogram re-cache.
- Per-draw spread is large where the curve is flat near the target (Potsdam GEM → ClearCLIP: >200, 69, 98).
- LEV is a property of these benchmarks' tiles, not a general price of a method.

## How to word it (checked 31 Oct)

⛔ **Do not write "these papers tune their threshold with labels".** We cannot prove how they chose it. What is
verifiable from SegEarth-OV3's released configs: **26 dataset configs use six different thresholds, from 0.1 to 0.6**
(LoveDA 0.5, Potsdam/Vaihingen/OEM 0.1, UAVid 0.3, iSAID 0.5, …), and the README gives no rule for choosing them.
ConInfer likewise uses 0.8 / 0.3 / 0.1. Circumstantial, not proof: on LoveDA the published 0.5 is within **+0.04**
mIoU of the best single threshold chosen WITH the evaluation labels (`WEEK3 §9a`).
✅ **Safe wording:** "published pipelines use a dataset-specific threshold whose selection is not reported; a
typical published step is worth about as much as fitting that threshold per class on a dozen labelled tiles."
LEV itself does not depend on how the published threshold was chosen.
