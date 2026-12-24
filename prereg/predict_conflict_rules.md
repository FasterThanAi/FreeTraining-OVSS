# Pre-registration: zero-label rules for a conflict between SAM 3 and a specialist

Written 12 Nov 2026 before `scripts/conflict_rules.py` is run. CPU only, minutes. Uses the tree-cover maps already
predicted in step A1 (`~/fable_outputs/a1_tree`) and the recorded SegEarth-OV3 caches. No new model run.

## 1. Question (the guide's, 11 Nov)

SAM 3 **without any labelled tile** (published setting A) and a released specialist disagree on a pixel. Who should
win, using no labels? A1 tried one rule only: the specialist always wins.

## 2. What I have already seen (so nothing below is presented as blind)

A1's override rule against A, land-cover: LoveDA +0.34 [−0.05, +0.86], Potsdam +7.21 [+5.45, +8.75], Vaihingen −3.52
[−4.81, −2.09], UAVid +2.26 [−1.56, +5.51], DLRSD +0.15 (policy R). Against the tuned base C I have seen the per-class
table (Vaihingen `tree` 74.1 → 56.1; UAVid `vegetation` 63.0 → 49.3). I have NOT seen any other rule, nor which
conflict type carries the gains and losses.

## 3. Closed results that predict failure

Scores of different models are not comparable without labels; cross-model agreement failed for thresholds (errors are
correlated); no label-free rule has set a fusion weight. Different here: the second model is a specialist trained on
other data (its errors need not correlate with SAM 3's), the decision is binary per pixel, and three of the rules
compare nothing across models at all.

## 4. Rules (zero labels, nothing fitted; specialist says "tree" when its probability ≥ 0.5)

- R0 override (A1's rule, reference): specialist "tree" → tree; elsewhere SAM 3 with `tree` removed.
- R1 fill: SAM 3's decision is kept wherever it names a class; the specialist's "tree" is used only on pixels SAM 3
  left to the catch-all.
- R2 add-only: specialist "tree" → tree everywhere; its "not tree" never removes SAM 3's tree.
- R3 veto-only: the specialist never adds; where SAM 3 says tree and the specialist says no, SAM 3's next class is used.
- R4 quantile arbitration: each model's confidence is turned into its percentile among all (unlabelled) pixels of
  the dataset: the specialist's tree probability, and SAM 3's winning score. In a conflict the model with the higher
  percentile wins; on catch-all pixels the specialist's "tree" is used.
- Policy R (10 cm/px) is primary as in A1; N is reported. Base: published SAM 3 (A). Draw-0 evaluation tiles.

## 5. Gates

G-A: base A reproduces the record's land-cover mIoU within 0.005. G-R0: R0 reproduces A1's scorecard gain at base A
within 0.01 on every dataset. Every labelled pixel counted once per rule.

## 6. Predictions (policy R; gains over A; land-cover unless marked; 95% scene bootstrap)

| | prediction | bar |
|---|---|---|
| F1 ⭐ | a rule that is useful and safe exists among R1–R4: ≥ +2.0 with interval above 0 on ≥ 2 of 5 datasets, and no dataset loses more than 1.0 in land-cover or in full mIoU | at least one rule |
| F2 | fill (R1) is safe: no dataset loses more than 0.5, land-cover or full | 5 of 5 |
| F3 | add-only (R2) removes Vaihingen's loss | Vaihingen ≥ −1.0 |
| F4 | where SAM 3 names another class and the specialist says tree, the specialist is right more often than SAM 3 | on ≥ 3 of 5 |
| F5 | a label-free statistic orders the datasets like R0's true gain: agreement (IoU) of the specialist's tree mask with SAM 3's, on SAM 3's most confident quarter of pixels | Spearman ≥ 0.8 |

**Expectation:** F1 fails (only Potsdam reaches +2.0; UAVid's low vegetation painted as tree hurts every adding
rule). F2 holds. F3 holds. F4 fails (Potsdam only). F5 is a coin flip with five points.

## 7. Branches

- F1 ✅: the passing rule is fixed and must be confirmed on specialists and classes not used here (building, road),
  under a new pre-registration. Until then it is a rule chosen on one specialist.
- F1 ⛔: for this specialist no zero-label rule is both useful and safe; the conflict table says which conflicts a
  rule would have to tell apart, and that is reported.

## 8. Limits

One specialist, one class, one draw; rules are compared on tiles whose override result is known; R4's percentiles
use the evaluated tiles' pixels (no labels). Five datasets make F5 weak whatever it shows.
