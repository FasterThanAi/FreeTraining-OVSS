# Paper 2 (shared-label estimation of map revisions): status, 21 Dec 2026

Separate from the equal-label paper. Everything below is pre-registered (`prereg/predict_shared_stage0.md`) or a
verification (`results/shared_sample_check/`).

## What holds
- The equal-group theorem (exact minimax expected labels C_k for one unbiased, range-bounded estimate of every
  union's IoU change): no counterexample; exact checks N ≤ 8, vector LP N ≤ 6, construction exact and Monte Carlo,
  failing mutations fail. Not a proof certificate (LP numerical).
- Overlap (anchor) conjecture: **false** (21 Dec, `results/shared_followup/COUNTEREXAMPLE.md`). N = 6, a = 2, the five
  pairs of two triangles sharing an edge: anchor bound 37/12 exactly, optimum ≥ 31/10 by an exact dual (gap ≥ 1/60).
  No counterexample among all 175 N = 5 families (up to relabelling). Truths two flips from A already force the gap.
- Unequal groups: exact optimum = per-site bound in 7 of 7 small cases (stronger than the note's factor 2; conjecture).

## What Stage 0 showed
- S0a ⛔: our real family (deferral additions by tile) has at most +0.30 protected-mIoU room with peeking
  (pixel bound +0.35). Nothing to estimate there.
- S0b ⛔: at fixed budgets the construction is never the best design (median regret 2.8× / 8.4× / 16× the best
  comparator at 100 / 500 / 1,000 labels). Its unbiasedness and range bound for every truth are what cost it.
- S0b-pi ✅: the theorem's per-site requirements as stratified allocation weights with a plug-in estimator (STR-π)
  had the lowest regret on 15 of 16 cells at 500-1,000 labels.

## Prior art for the practical side (search 21 Dec; snippets and abstracts only, full texts not read)
Variance-optimal label sampling for F-type metrics under a budget is established: Sawade, Landwehr & Scheffer, "Active
Estimation of F-Measures" (NIPS 2010) and "Active Risk Estimation" (ICML 2010); OASIS (Marchant & Rubinstein,
arXiv 1703.00617); Burgess & Barber, "Sample Efficient Model Evaluation" (arXiv 2109.12043; Poisson sampling);
Fogliato et al., "A Framework for Efficient Model Evaluation" (ECCV 2024, arXiv 2406.07320; stratified, Neyman);
"Needle in a Haystack" (arXiv 2006.06963). IoU is a monotone function of F1, so STR-π is most likely a special case of
this line; its fair comparator is Sawade-style optimal sampling for the IoU difference, which was not run.
Coordinated multi-objective sampling: Cohen-Kaplan-Sen (arXiv 0906.4560), Cohen (arXiv 1509.07445).

## Assessment
- For a remote-sensing venue there is no Paper 2 yet: no real family with room, the construction loses at fixed
  budgets, and the allocation idea that wins is prior art in model evaluation.
- What may be new is purely theoretical: the exact minimax query complexity of unbiased, range-bounded estimation of
  Jaccard differences against an unknown truth, its attainment by first-element coordinated samples (where
  Cohen-Kaplan-Sen say the maximum is not generally attainable), and the overlap characterisation if proved. That is
  a theory-venue note (algorithms / statistics), not a remote-sensing paper.
- Not started, and not recommended before a decision: the overlap proof (open research problem), the multiclass
  extension, a real-data experiment (would first need a nested family with measured room, e.g. per-class threshold
  bands, plus the Sawade-style comparator).

## Follow-up (21 Dec, `prereg/predict_shared_followup.md`)
- C1 ✅: exact certificates (primal and dual exactly feasible, equal objective) for six cases: single edit 11/6; equal
  groups 17/6, 7/2, 11/4; unequal groups 37/12 (= the per-site bound); triangle 5/2 (= the anchor bound).
  `results/shared_followup/CERTIFICATES.md`.
- O1 ⛔ (predicted to hold): the counterexample above; O2: the anchor bound exceeds the per-site bound on 17 of 193.
- I1 ✅ I2 ✅: the independent-estimates comparator (one single-edit run per union, cached) affords 0-7 rounds at 1,000
  labels and is worse than the shared construction on 15 of 16 cells and behind the best plug-in on 16 of 16; the
  Stage-0b arms reproduce exactly with the same seeds. `results/shared_stage0/BUDGET_IND.md`.
- Updated theory claim: for disjoint equal (and, in the certified case, unequal) additions the sensitivity bound is the
  exact optimum and sharing makes all unions free; for overlapping additions neither the per-site nor the anchor bound
  is tight in general.
