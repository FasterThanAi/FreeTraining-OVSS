# Pre-registration: routing the target on never-labelled pixels, step 1 (CPU, recorded data only)

**Written 2 Dec 2026, before `scripts/route_s1.py` has computed any routing statistic.** The commit hash is the
timestamp. User's request 2 Dec: "start it" (step 1 of candidate 1 in `reports/Novel SAM 3 few label methods.md`).

## 1. Why

On the never-labelled unit (`prereg/predict_sam3ft_anchor.md`, 200 labelled tiles, a fixed third of the real
classes never labelled), two training-time remedies split the datasets: the free negatives (N: never-labelled
pixels are negatives for every labelled word) and the anchor (A: on those pixels, labelled words are trained towards
the published score). Recorded A − N on H: LoveDA +1.04, Potsdam +0.17, Vaihingen −0.28, UAVid +2.35, DLRSD +7.56
(`results/sam3ft/SCORECARD_anchor.md`). The candidate method chooses the target **per labelled word**: negatives where
the labelled word and the never-labelled classes are separate, anchor where they overlap. Step 1 asks only whether a
statistic available at training time predicts, per labelled class, where the negatives cost that class.

| choice | why | alternative not taken, and its status |
|---|---|---|
| the router is a statistic of the **labelled tiles** (published SegEarth-OV3 decisions on the never-labelled region of the 200 training tiles), not a hand-written legend relation | (a) only UAVid of the five benchmarks has written class definitions (28 Nov); (b) I have already seen the per-class A and N tables for LoveDA and UAVid's `tree` (2 Dec, while answering the user), so a relation written by hand now would be contaminated; a mechanical statistic cannot be steered by that | legend relations written by hand: rejected for this step (contamination, 1 of 5 datasets); text-embedding similarity: Yan, arXiv 2611.11926, owns that form (abstract and a summariser's reading only, 2 Dec) |
| which pixels form the never-labelled region is known at training time (they are the ignore pixels of the unit); which never-labelled class each pixel is, is NOT used | that is what a user with these labels has | per-pair statistics using the never-labelled classes' identity: would use labels the unit does not have (rejected) |
| outcome: per labelled class, A − N on its IoU, mean of three draws, from `results/sam3ft/sam3ft_anchor.json` | the negatives' failure mode is a labelled-class cost (UAVid `tree`); the router decides labelled words | outcome on never-labelled IoU: routing is per labelled word, so per-U outcomes mix several decisions (descriptive only) |

Known before this file (disclosed): dataset-level A − N on H and Lab (all five), the LoveDA per-class table, UAVid
`tree` under A and N. Not looked at: per-class labelled IoUs under A and N for Potsdam, Vaihingen, UAVid (other than
`tree`), DLRSD.

## 2. Closed results that could predict failure

1. Label-free statistics of SAM 3's own scores predicted nothing several times (Stage 0, amortcal, tile selection S6,
   conflict F5). What differs: this statistic is computed **on labelled tiles** (the unit's training tiles), and it
   predicts a training-time interaction, not a precision curve.
2. Yan (2611.11926) reports that one global setting beats per-class oracle tuning. What differs: their remedies are
   all of one kind; here the two targets fail on different classes (A4 ✅: on UAVid A − N on Lab +3.35).

## 3. Design

Per dataset and draw (0, 1, 2): the unit's training tiles (`sb.cal_subset(S, 200)`), the recorded published
SegEarth-OV3 calibration cache (`logits`, `gt`), the published decision (argmax, below the published tau to the
catch-all) through `resolve_test.tile_hist` and `tau_oracle.confusion_at` at the record's stride. U = the unit's
never-labelled classes (`sb.unseen_classes`). For each labelled real class L:
- **o(L)** = share of never-labelled pixels the published model labels L (primary statistic);
- r(L) = o(L) / share of L's own pixels it labels L (descriptive).
Mean over draws. Outcome Δ(L) = IoU_A(L) − IoU_N(L) (recorded, mean of three draws). Classes with IoU 0 under both
arms are dropped (no information). Pooled over the five datasets (about 25 labelled classes).

## 4. Gates

| gate | check |
|---|---|
| G-cpu | `route_s1.py selftest` passes (a synthetic tile where L overlaps the ignore region gives o(L) = its planted share; a mutated ignore set fails) |
| G-unit | the never-labelled classes from `sb.unseen_classes` equal `U` in `sam3ft_anchor.json` on 5 of 5 |
| G-pub | the published land-cover mIoU of the full calibration histogram at the published tau equals the record's calibration-cache value within 0.01 where the record holds one (else: printed, not gated) |

## 5. Predictions (fixed now)

| id | prediction | bar |
|---|---|---|
| R1 ⭐ | the statistic ranks where negatives cost a labelled class: Spearman(o(L), Δ(L)) pooled | ρ ≥ +0.5 and one-sided permutation p < 0.05 (10,000 permutations, seed 0) |
| R2 | a fixed router separates them: mean Δ over classes with o(L) ≥ 0.10 minus mean Δ over the rest | ≥ +2.0 IoU, both groups non-empty |
| R3 | it holds inside datasets, not only between them: within-dataset Spearman, datasets with ≥ 3 labelled classes | > 0 on ≥ 3 of 5 |

## 6. Branches (fixed now)

- **R1 ✅:** step 2 (GPU, one draw: the hindsight-best per-word assignment must beat max(A, N) on H by ≥ +1.0 on ≥ 2
  of the 4 losing datasets) may be pre-registered, with o(L) and its 0.10 cut fixed from this file.
- **R1 ⛔:** the per-word router is not supported by recorded data; candidate 1 stops as a method; the paper reports A
  and N as two remedies with the per-class costs (as now).
- R2, R3 are reported either way; neither overrides R1.

## 7. Cost

CPU only, the recorded caches (≤ 200 tiles × 5 datasets × 3 draws, many identical), minutes. No GPU (the
specification run holds it). Results `results/route/`.
