# Pre-registration: label-free per-class thresholds from cross-model agreement (Idea 2)

**Written 6 Oct 2026, BEFORE `scripts/agreement_calibration.py` has read any real cache.** `git log` is the timestamp. This file is not edited afterwards; the outcome is appended below a rule.

## The question

Per-class τ needs each class's local precision curve q(b) to about ±0.05 (THRESHOLD_LAW §11). No single-model label-free statistic reaches that (§12: best 0.111), and moving labelled curves between regions fails because class-conditional scores themselves move (LABEL_SHIFT_RESULTS). Can three pipelines with unrelated backbones, run on the same UNLABELLED tiles, estimate each other's curves?

Model: Dawid–Skene (1979) over the three models' votes (argmax class × 4 confidence bins split at each model's published τ and the label-free medians either side). For a target model, its own (pred, bin) is a fourth annotator with a fine alphabet, fitted by EM with the other parameters held. The estimated labelled histogram N(p,b)·P(g | p, b, other votes) is fed to the project's usual `fit`. Consistent if the models' errors are independent given the true class.

## Protocol, fixed now

- One command: `scripts/run_agreement.sh`. `--folds 5 --seed 0 --objective real --calib 200`, each model at its published τ.
- Datasets and models (all caches already exist; same tiles, identical gt checked tile by tile, fatal above 1% mismatch):

| dataset | SAM 3 (SegEarth-OV3) | SegEarth-OV (CLIP) | ConInfer (CLIP + DINOv3) |
|---|---|---|---|
| LoveDA, 1669 tiles | τ 0.5 | τ 0.3 | τ 0.8 |
| Potsdam, 2016 tiles | τ 0.1 | τ 0.1 | τ 0.1 |

- Each model is a target in turn: **6 cells**.
- Arms, Δ land cover (catch-all-excluded mIoU) against A on the same held-out fold:
  - **A** published τ
  - **DS** the method, label-free; Dawid–Skene fitted transductively on the fold's unlabelled votes
  - **CONS** τ fitted where the other two thresholded votes agree
  - **P\*** the same EM with π and the other two Θ from labels — the ceiling
  - **M** 200 labelled tiles from the other folds
  - **O** peeking
- Diagnostics:
  - curve error: mean |q̂(b) − q(b)|, 10-bin pooling, weighted by pixels;
  - within-class φ between the models' thresholded-vote errors.
- Synthetic check (`scripts/test_agreement_calibration.py`):
  - independent models: DS curve error 0.006, DS = O;
  - errors shared on 25% of pixels: P\* curve error 0.006 → 0.101.

## Predictions

| | prediction |
|---|---|
| **I1** ⭐ *method* | On **≥ 3 of 6** cells, DS Δ land cover **≥ +0.5** and **≥ 50%** of M's Δ |
| **I2** ⭐ *ceiling* | On **≥ 3 of 6** cells, P\* curve error **≤ 0.05** |
| I3 | DS beats CONS on **≥ 4 of 6** cells |
| I4 | The two CLIP pipelines share errors most: within-class φ(SegEarth-OV, ConInfer) **≥ 0.2** and above both SAM 3 pairs, on both datasets |
| I5 | DS curve error is within **0.02** of P\* on **≥ 4 of 6** cells (estimating π, Θ is not the bottleneck; independence is) |

Point expectation: the models share failures on hard pixels (shadows, mixed land cover), so P\* curve errors land around 0.05–0.10. I1 holds on 1–2 cells, most likely with SAM 3 as the target, because its two annotators are a different family from it.

## Branches, decided now

| outcome | reading |
|---|---|
| **I2 ⛔** | The models' errors are correlated given the class, so cross-model agreement cannot replace labels for thresholds. The label-free threshold family closes, with within-class φ as the measured reason. No fourth model and no correlated-annotator extension |
| I2 ✅, I1 ⛔ | The model is right and estimating π and Θ is the bottleneck (identifiability with three annotators). Report it; a follow-up would be the estimator |
| **I1 ✅** | ⭐ Label-free per-class thresholds for open-vocabulary RS segmentation. Next steps: end-to-end `eval.py` on one cell, a literature check (agreement-based accuracy estimation: Platanios et al.; Dawid–Skene in crowdsourcing) before any novelty claim, and a cross-region test where the labelled route fails |

⛔ **Not allowed after seeing a result:**
- changing τ, Q, the vote bins, the folds, the seed, the objective, the calib size, or the curve-error pooling;
- dropping a model or a cell;
- choosing which metric carries the verdict (land cover, fixed here).

## Known limits, stated now

- Three models is the minimum that makes Dawid–Skene identifiable. Two of the three share a CLIP ViT-B/16, so the independence assumption is weakest for that pair. That is what I4 measures.
- On LoveDA the vocabularies differ across models (`building,roof,house` vs `roof`, `water` vs `river`). Classes are paired by index, as in the audit.
- Deployment would cost three forward passes per tile.
