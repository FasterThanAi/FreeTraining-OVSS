# Yan's text predictor: why Y1-Y3 fail (4 Dec 2026)

Scorecard: `SCORECARD.md` (generated). Y1 ⛔ (25 tiles, rho +0.25, p 0.72), Y2 ⛔ (200, +0.10), Y3 ⛔ (1 of 4), Y4 ✅.

**Our code and logic first.**
- G-load: all 295 language-backbone tensors load strictly into SAM 3's `VETextEncoder` (no missing, no unexpected key).
- G-det: identical vectors on re-encoding.
- G-rec: the per-class Delta reproduce the records' per-dataset FT − P on the never-labelled classes exactly at both
  budgets.
- The vocabulary order was asserted against each record's class list.
- The nearest labelled word is sensible where a near name exists: field → grass 0.63, water → sea 0.59,
  ship → sea 0.57, vegetation → tree 0.54. Both text vectors give the same sign (Y4).

No code fault was found. The statistic is computed as pre-registered.

**Cause 1 of the pre-registration (§2), checked on the flow tables** (`sam3ft_anchor25.json` `flow`;
`unseen_flow.json` at 200; per dataset, never-labelled pixels, FT − P, percentage points):

| | to labelled classes, 25 | to catch-all, 25 | to labelled classes, 200 | to catch-all, 200 |
|---|---|---|---|---|
| LoveDA | −12.0 | +19.0 | −1.6 | +20.1 |
| Potsdam | +5.7 | −1.8 | +10.6 | −0.6 |
| Vaihingen | +8.7 | −0.0 | +19.3 | −0.4 |
| UAVid | +2.0 | +12.9 | +4.6 | +8.0 |
| DLRSD | +12.4 | +5.1 | +14.1 | +1.5 |

On LoveDA and UAVid, the fine-tune's loss on never-labelled classes goes mainly to the catch-all (the
below-threshold rule), not to labelled classes. Name similarity has no reason to predict that route. On Potsdam,
Vaihingen and DLRSD, the loss does go to labelled classes, which is Yan's route. Even there the ranking is wrong on
Vaihingen: `car` (s 0.40) loses 11.5 and `building` (s 0.44) loses 2.1. DLRSD's within-dataset rho is −0.43, in
Yan's direction (descriptive).

Two further reasons, argued:
1. The s_c values span only 0.38-0.63, and Yan's AUROC concerns a collapse to < 1 % IoU, which almost none of our
   classes reach.
2. The record does not store which labelled class receives each never-labelled class's pixels, so "to the
   nearest-named class" cannot be checked per class on these records.

**Reading.** With SAM 3 fine-tuned on a few remote-sensing tiles, which never-labelled classes lose is not predicted
by their text similarity to the labelled words. Part of the loss is a calibration effect: pixels fall under the
refitted threshold. Yan's diagnosis is not refuted here: their setting is a readout trained on full COCO labels. The
paper gets one sentence. As pre-registered, no other vector, statistic or class set is tried on these records.
