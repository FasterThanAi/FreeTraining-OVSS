# Pre-registration: shared-label estimation, Stage 0 (does the problem pay in practice?)

**Written 21 Dec 2026, before any Stage-0 number exists; the user's instruction 21 Dec ("do the best").** Paper 2
(separate from the equal-label paper): optimal label-query cost for evaluating and selecting segmentation map
revisions. The theorem (external note 19 Dec, "One label sample for a family of map edits") was verified on small
synthetic instances (`results/shared_sample_check/SUMMARY.md`). It counts the expected labels for ONE unbiased,
range-bounded estimate of every revision's IoU change. Whether that is useful depends on two things the theorem does
not answer, tested here before any further theory (overlap proof, multiclass) is built.

## Closed results that predict failure (CLAUDE.md rule)
1. The per-class deferral switch had at most ~0.23 protected-mIoU points of oracle room (external note, R2).
2. Deferral-added pixels are under 5% of the deferral mask for 12 of 14 never-labelled classes; the IoU change of
   adding all of them is within ±0.66 except DLRSD `ship` (+4.58) (`results/defer_added/SUMMARY.md`).
3. Point budget (`results/pointbudget/SCORECARD.md`): fitting from labelled points needed 3,000–10,000 points spread
   over tiles; 1,000 points recovered 50–92% of the dense gain. Small label budgets are noisy.
Two closed results predict that 0a fails. **What is different:** 0a is a tile-level ceiling over the addition
groups (finer than the per-class switch of result 1), and it is the note's own pre-registered stop rule; it is run
because it is cheap and decides whether any real-data experiment follows. 0b is synthetic and tests the estimator,
not the data; no closed result covers it.

## 0a. Ceiling on our records (CPU, peeking; `scripts/shared_ceiling.py`)
Family (the note's): for each never-labelled class u of the U25 unit (retrained LoRA cohort, `MX_U25_<ds>_d<k>.npz`,
arms P and DLR), A = the frozen model's u-mask, candidate additions = deferral's added u-pixels, grouped by tile (a
partition fixed by the data, before any label is looked at). A revision adds any subset of tile groups.
- **Oracle (peeking):** the subset maximising u's IoU, exact (sort tile groups by correct/wrong added pixels, best
  prefix; groups with no wrong pixel always added). Also the pixel-level bound (add only the correct added pixels).
- **Protected mIoU** = mean IoU over the never-labelled classes of the dataset, per draw, mean of three draws.

| id | | prediction |
|---|---|---|
| S0a | ⭐ | tile-level oracle − deferral ≥ +1.0 protected mIoU on ≥ 3 of 5 datasets (the note's stop rule) — **predicted to fail** (results 1, 2) |
| S0a-px | | pixel-level bound − deferral ≥ +1.0 on ≥ 3 of 5 (descriptive upper bound; if this fails, no grouping can pass) |

## 0b. Fixed-budget estimation and selection (CPU, synthetic; `scripts/shared_budget.py`)
**Task.** N sites; known A; k disjoint equal groups D_1..D_k outside A; unknown fixed truth Y. With a budget of m
distinct labelled sites, estimate Δ_S = J(B_S, Y) − J(A, Y) for every nonempty union S, and select
Ŝ = argmax over {no change} ∪ {S} of the estimate. Simulation at the site level with fixed Y (exact for every design
below, because all of them sample uniformly within strata).

**Designs at equal distinct labels m ∈ {100, 500, 1000}:**
- **SH (the theorem's construction).** Independent repetitions, fresh randomness, answers cached; the number of
  repetitions n is fixed before labelling as the largest n whose expected distinct labels (Monte Carlo over the
  design's randomness only; the design is nonadaptive, so this does not depend on Y) is ≤ m. Estimate = mean of the
  repetitions' vectors. Realised label counts are reported (they vary around m).
- **SRS.** m sites uniformly without replacement; ratio plug-in: estimate the positive count in each stratum
  (A, each D_j, outside O) by its sample fraction × stratum size, plug into J.
- **STR-π.** Stratified sampling with the theorem's per-site requirements as allocation weights (n_h ∝ N_h π_h),
  same plug-in. (Uses the theorem's design with a low-variance estimator.)
- **MA (model-assisted).** Every site has a model score q_i; Neyman allocation over the strata with SD estimated
  from scores, difference estimator per stratum (Σ q_i + N_h × mean of sampled y − q). The strongest declared
  comparator.
**Synthetic truths (fixed grid, fixed seeds):** N = 100,000; a ∈ {2,000, 10,000}; k ∈ {4, 8}; groups of size
d = a/(2k); group precisions drawn once per scenario from {0.1, 0.3, 0.5, 0.7, 0.9}; precision of A 0.8; missed
positives outside A ∪ D: 1% of O. Scores q_i ~ Beta with mean equal to the site's stratum rate (calibrated) and, in a
second variant, sharpened towards the truth (informative): MA's score model is declared before running. 8 scenarios
× 2 score variants; 400 replicate experiments per cell (estimation error) — seeds 0..399.
**Metrics:** mean over S of RMSE(Δ̂_S); selection regret Δ_best − Δ_Ŝ (mean over replicates); probability of
selecting the best.

| id | | prediction |
|---|---|---|
| S0b | ⭐ | at m = 1000, SH has ≥ 20% lower mean selection regret than the best of SRS, STR-π, MA on ≥ 9 of 16 cells — **predicted to fail**: SH spends each repetition's ~C_k labels on one ±r_S draw (variance r_S² − Δ_S²), while plug-ins use every label for every coordinate |
| S0b-est | | at m = 1000, SH's mean RMSE is below the best comparator's on ≥ 9 of 16 cells (predicted to fail, same reason) |
| S0b-π | | STR-π beats SRS in mean regret at m = 1000 on ≥ 9 of 16 cells (does the theorem's allocation help a plug-in?) |

## Gates
Self-tests (synthetic, with mutation checks); G-ceil: with no groups the oracle equals deferral's frozen IoU and with
all groups it equals the recorded deferral IoU (`defer_added.json`) on every class-draw; G-sim: SH's single
repetition is unbiased for every S (|mean − Δ| < 4 SE over 20,000 repetitions on two cells) and its mean distinct
cost equals C_k within 2% when nothing is cached (k equal groups).

## Branches (fixed now)
- S0a and S0b both fail: Paper 2 is a **theory paper** (exact minimax query cost, the overlap characterisation, the
  multiclass question) with an honest statement that a single unbiased bounded estimate is not the practical
  fixed-budget optimum and that our remote-sensing family has little room; no real-data method claim.
- S0b passes: a practical estimator section is justified; S0a decides whether the real-data family is ours.
- S0a passes, S0b fails: real room exists but the construction is not the way to spend a budget; the theory paper
  states it and recommends the winning comparator for practice.
Every outcome is reported; a failed prediction gets a cause.

## Why, and why not the other way
| choice | why | alternative not taken (status) |
|---|---|---|
| tiles as groups in 0a | a data-fixed partition the note allows; per-tile confusions exist | connected components (needs pixel maps; untested) |
| protected mIoU as 0a's metric | the note's stop rule | land-cover mIoU (removed pixels have no defined alternative label in this family; argued) |
| SH with fixed n from expected cost | nonadaptive design, so n cannot depend on labels; avoids truncation bias (note p. 9) | stop when the budget runs out (biased; argued) |
| plug-in ratio estimators for comparators | what "estimate the confusion table" means in practice | unbiased HT for J (not available for a ratio; argued) |
| synthetic 0b first | exact truth, many replicates, no data leakage | real maps (only after 0a; branch) |

## Amendment A1 (21 Dec, after the first 8 cells of 0b were scored, before the next 8 were run)
The grid as written (a ∈ {2,000, 10,000} × k ∈ {4, 8} × 2 score variants) has 8 cells, not 16: "8 scenarios" was an
arithmetic error in this pre-registration (there are 4 (a, k) scenarios). The bars ("≥ 9 of 16") were written for 16
cells and cannot be met by 8. Fix, chosen to restore the stated design rather than to rescore: the same grid with a
second, independent draw of group precisions (scenario seeds 8-15), run with the code, seeds and settings unchanged;
the bars stay "≥ 9 of 16" over all 16 cells. The first 8 cells' results (S0b 0 of 8, S0b-est 0 of 8, S0b-pi 8 of 8)
are reported as they are; the scorecard also shows each half separately.
