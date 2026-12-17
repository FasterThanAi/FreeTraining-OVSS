# Pre-registration: seed-aware 25-tile comparison (WP SEED of docs/TGRS_PLAN.md)

**Written 17 Dec 2026, before any seed-2/3 run of FT, FS or the fused arms with varied networks; the user's
instruction 17 Dec ("plan properly, run ... finish it").** Final review (17 Dec), priority 1: the central claim is
"adaptation beats the other uses of the same labels", so the frozen comparator FS gets the same repetitions, and the
whole pipeline (SAM 3 adaptation and the fused arms' networks) varies with the seed.

## Run matrix (fixed now; no seeds are added after results)
25 tiles; five datasets; draws 0, 1, 2; seeds 1 (the records), 2 and 3. Arms FT, LR, FTS, FTES and FS (= FSr: the
published scores fused with the same cross-fitted networks as FTS, alpha refitted, as every fused run produces).
Seed schedule: seed 1 = offsets (0, 0) = the recorded runs; seed 2 = SAM 3 offset 1000, network offset 1000; seed 3 =
2000, 2000 (`SAM3FT_SEED_OFFSET`, `SAM3FT_STU_SEED_OFFSET`). Within a seed and draw, FTS, FTES and FS share one pair
of networks (disclosed). LR seed 2 draw 0 is group B's run (same offset, same code path) and is reused; group B's
fused seed-2 runs kept the recorded networks and are **not** reused.

| choice | why | alternative not taken |
|---|---|---|
| FS repeated with new networks | FT − FS was +0.93 to +2.07 while seed changes reach 1.8: the comparator's noise matters | FS fixed at its record (understates the comparison's uncertainty) |
| networks shared by FTS, FTES, FS within a seed | the fused arms differ only in the SAM 3 part, as in the records | separate networks per arm (3× cost, mixes two effects) |
| three seeds × three draws | fixed by the reviews; 6 new seed-draw cells | more seeds until significance (forbidden) |
| 25 tiles only | the recommendation's budget | 5 / 200 (cost; not requested) |

## Statistics
Per dataset, for arms A, B: the estimate is the mean over draws and seeds of land-cover mIoU(A) − mIoU(B). Interval:
95% percentile bootstrap (Stage B's 1000 scene resamples per draw, `prompt_stageb.boot_weights`, the same
for every arm and seed: scenes are resampled jointly across arms and repeated models) and, independently, the three
seeds within each draw with replacement. Draws are averaged, not treated as new scenes. All-class mIoU likewise.
"Resolved" = interval excludes 0. Equivalence is claimed only if the 90% interval lies inside ±1.0 (author-fixed
practical margin; two one-sided tests at 5%). Per-draw and per-seed scores are tabulated.

**Closed results that bear on it:** group B S1 ⛔ (winner flips on Potsdam and DLRSD under a second seed); FT − FS
+0.93 to +2.07 with intervals > 0 at one seed (F1 ⛔ of the fine-tune pre-registration: FT beat FS on 5 of 5).

## Gates
Self-tests of every script; G-init, G-lambda0/G-restore, G-loss and G-hook as in each runner; seed 1 = records read
from file (no retraining); a gate that the seed-1 files used are the records (paths fixed above); evaluation tiles
identical across arms, seeds and draws (else stop); smoke run with both offsets.

## Predictions (land-cover; seed-aware intervals)
| id | | prediction |
|---|---|---|
| E1 | ⭐ | the best adapted arm (by mean) − FS > 0 with interval > 0 on ≥ 4 of 5 datasets |
| E2 | | FT − FS > 0 with interval > 0 on ≥ 4 of 5 |
| E3 | | among LR, FTS, FTES the leader is not resolved from the runner-up (interval contains 0) on ≥ 3 of 5 |
| E4 | | equivalence of leader and runner-up within ±1.0 is shown on ≤ 2 of 5 (seed noise too large for it) |
| E5 | | FT and LR are below the published-setting reference in 0 of the 45 seed-draw-dataset cells each |

**Consequence.** E1 holds: the paper's central claim is stated with seed-aware intervals. E1 fails: the claim is
scoped to the datasets where it holds, and the failure is reported in the abstract. The ranking among adapted arms is
reported as resolved or unresolved by E3, never as "equivalent" unless E4 shows it. Card `scripts/seeds_card.py`,
runner `scripts/run_seeds3.sh`, outputs `~/fable_outputs/seeds/s2`, `s3`, results `results/seeds3/`.
