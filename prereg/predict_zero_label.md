# Pre-registration: zero target labels (published SAM 3 teaches a student; fixed fusion)

Written 11 Nov 2026, before any pseudo-label is written or any student is trained. GPU, about 4 hours.
Script `scripts/zero_label.py`, runner `scripts/run_zero_label.sh`, results `results/zero_label/`.

## 1. Question

The reviewers' and the guide's main concern is the 200 labelled tiles. Everything in this project that beat SAM 3
used target labels somewhere. **With no target label at all, does a small network trained on SAM 3's own decisions
over the target's unlabelled images, fused back with SAM 3 at a fixed weight, beat published SAM 3 on most
datasets?** This is the zero-label end of the label-budget pipeline (teacher → student → fused decision).

## 2. What is known

- With a teacher calibrated on 200 tiles and a fusion weight fitted on them, the pseudo-label student fused back added
  +1.45 / +2.90 / +5.02 over calibrated SAM 3 (LoveDA / Vaihingen / Potsdam; `STUDENT_RESULTS.md`, ResNet-18).
- Stage C (11 Nov): published SAM 3 fused with a supervised SegFormer-B2 student beats both levers from 25 tiles on
  5 of 5 datasets.
- Not known: the same with the *published* teacher, a *fixed* weight, five datasets.

## 3. Closed results that predict failure, and what is different

1. LoveDA pseudo-labels were 64% coverage / 66% accuracy even with a calibrated teacher; the pseudo-label student
   alone lost 2.04 there, and in one run the catch-all lost 25 IoU.
2. Cross-model agreement is closed: a student trained on the teacher inherits its errors.
3. No label-free rule has ever set a fusion weight or a threshold in this project.
4. The fusion fit could not choose between models on DLRSD even with labels.
Different here: the fused rule (not the student alone) is the method, and it was positive on 3 of 3 with a calibrated
teacher; nothing is fitted (alpha = 1, published threshold), so results 3 and 4 cannot bite as fitting failures,
only as a wrong fixed value, which Z6 measures. Result 1 is why LoveDA and full mIoU have their own line (Z2).

## 4. Design

- Datasets: LoveDA, Potsdam, Vaihingen, UAVid, DLRSD. SegEarth-OV3 scores from the recorded caches.
- **Teacher:** the published setting (one threshold, no scale). A pixel's pseudo-label is the teacher's class; pixels
  the threshold discards are ignored in the loss (`student_distill.pseudo_label`, unchanged).
- **Students:** SegFormer-B2, ImageNet MiT-B2 initialisation, 2000 iterations, batch 8, crop 512, lr 6e-5 (Stage C's
  recorded recipe, unchanged; no early stopping, no model selection).
  - **T (transductive, primary), 2 seeds:** trained on every unlabelled tile of the evaluated split. The evaluated
    images are seen without labels. This is the deployment setting: the images to be mapped are in hand.
  - **I (inductive), 1 seed:** trained only on tiles that are not evaluated (the record's calibration tiles; for
    Vaihingen and UAVid the separate training split). Their labels are not used.
- **Fused rule (primary, nothing fitted):** winner = argmax of log s + alpha · log p with alpha = 1; the published
  threshold is applied to the winner's SAM 3 score s, as in the published pipeline.
- Also scored: the student alone; alpha = 0.25, 0.5, 2, 4 (sensitivity; the best one with hindsight is a ceiling).
- References on the same tiles: A (published) and C (thresholds + scales fitted on 200 labelled tiles, draw 0).
- Evaluation: the recorded evaluation tiles of fair-eval draw 0. Land-cover (real-class) and full mIoU, both
  reported; per-class table; 95% scene bootstrap (1000 resamples). T results are the mean of the two seeds.
- Cost reported: minutes per student, peak GPU memory, student seconds per tile.

## 5. Gates (hard stops)

- SELF: `python scripts/zero_label.py selftest` prints `ZERO-LABEL-SELFTEST PASS`.
- G-A, G-C: A and C reproduce the record's land-cover mIoU within 0.005.
- G-pool: the inductive pool contains no evaluated tile. G-px: every arm counts every labelled pixel once.
- Pseudo-label coverage and accuracy are printed as diagnostics only; they select nothing.

## 6. Predictions (bars fixed now)

| | prediction | bar |
|---|---|---|
| Z1 ⭐ kill line | fused (T, alpha 1) − A ≥ +1.0 land-cover, scene interval above 0 | on ≥ 4 of 5 |
| Z2 ⭐ safety | full mIoU, fused − A ≥ −0.5 | on 5 of 5 |
| Z3 | the inductive student still adds: fused (I) − A, interval above 0 | on ≥ 3 of 5 |
| Z4 | SAM 3 is still needed: fused − student alone, interval above 0 | on ≥ 4 of 5 |
| Z5 | worth 200 labelled tiles: fused − C ≥ 0 | on ≥ 2 of 5 |
| Z6 | alpha = 1 is within 0.5 of the best alpha chosen with hindsight | on ≥ 4 of 5 |
| Z7 | the two seeds agree in sign | on 5 of 5 |

**My expectation, stated so it can be wrong:** Z1 fails narrowly (Potsdam, Vaihingen and UAVid pass; LoveDA and
DLRSD do not). Z2 holds on four and is at risk on LoveDA. Z3 holds. Z4 holds. Z5 fails (C's scale is worth too much
on Potsdam, UAVid, DLRSD). Z6 holds. Z7 holds.

## 7. Branches

- **Z1 ✅ and Z2 ✅:** the pipeline has a zero-label point. Next pre-registration: classes the student was not taught
  (does SAM 3 keep them), the label curve with this student added (0 / 5 / 25 / 200), and a full prior-art reading
  (pseudo-label self-training; FoMA) before any contribution sentence.
- **Z1 ✅, Z2 ⛔:** reported as a trade against the catch-all; no zero-label claim in full mIoU.
- **Z1 ⛔:** no zero-label claim. The pipeline's claims start at 25 labelled tiles (Stage C); this run is reported as
  a measured negative. No second teacher, student or alpha is tried on these tiles.

## 8. Limits (stated in advance)

One draw of evaluation tiles; two seeds. The transductive student sees the evaluated images (without labels). The
student is closed-vocabulary: classes outside the teacher's vocabulary are not tested here. Pseudo-label
self-training and foundation-model fusion are known techniques (FoMA, CVPRW 2024, not yet read in full): a pass
supports a result, not a novelty claim.
