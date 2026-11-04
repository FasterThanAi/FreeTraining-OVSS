# ConInfer: batch size or batch composition? — pre-registration (3 Nov 2026)

**Why.** Third external review (ChatGPT v3), section F. Going from batch 8 to its published batch of 50 moves
ConInfer's full mIoU by +2.80 (LoveDA) and +3.19 (Potsdam) (`B50_TRAINSPLIT_RESULTS.md`). Both runs take the
dataloader's fixed (sorted) order, so the step changes the batch **size** and **which tiles share a GMM fit**. The
paper now calls it batch-context sensitivity. This experiment separates the two by permuting the order at each
size. Committed before any permuted run exists.

## Design

- Pipeline: ConInfer, its released single-GPU configs, histogram-only caches on the fair-eval grid (stride 2), the
  same settings as `run_b50_trainsplit.sh` Part A. The order is set by an `ann_file` listing the tiles.
- Datasets and thresholds: LoveDA val (τ 0.8, 1669 tiles), Potsdam val (τ 0.1, 2016 tiles).
- Arms, per dataset:
  - **G0**: sorted order (the recorded order), batch 50. A gate: the `ann_file` route must reproduce the recorded
    batch-50 mIoU (39.79 LoveDA, 50.52 Potsdam) within 0.05, or the mechanism changed something else and the run stops.
  - **P8-k, P50-k**, k = 1, 2, 3: a uniform random permutation of the tiles (numpy seed `1000·k + 7`, the same
    permutation for both batch sizes), batch 8 and batch 50.
  - Batch 8 in sorted order is the recorded run (36.99 LoveDA, 47.32 Potsdam).
- Scoring: `fair_eval.py` on the recorded three draws (grid stride 2, LoveDA id blocks of 100 as recorded, Potsdam
  source image), giving full mIoU on all tiles (A_full), land-cover mIoU at the published setting (A_land) and
  after both levers (C_land). SegEarth-OV's recorded fair-eval record is the baseline for the challenger gap.
- With the OOM fallback of `run_b50_trainsplit.sh` (encoder in chunks of 8, GMM still over the whole batch).

## Statistics

- size effect S = mean over k of A_full(P50-k) − mean over k of A_full(P8-k);
- composition range R_b = max − min over k of A_full(Pb-k), for b = 8 and 50;
- order effect O = A_full(G0) − mean over k of A_full(P50-k).

## Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **Q1** | the size effect survives random composition, on both datasets | S > 0 and S > 2 · max(R_8, R_50) |
| Q2 | at batch 50 the composition matters little | R_50 < 1.0 full mIoU, both datasets |
| Q3 | Potsdam's land-cover lead over SegEarth-OV after equal calibration (+1.60 at G0) stays positive | C_land(P50-k) − C_land(SegEarth-OV) > 0 for all three k (mean over the three draws) |
| Q4 | the sorted order is not special on LoveDA, whose ids are not spatial | \|O\| < 0.5 on LoveDA |
| Q5 | it is on Potsdam, where sorted batches of 50 hold tiles of one source image | O > +0.5 on Potsdam |

Q4/Q5 are directional guesses, recorded so that their outcome cannot be read after the fact.

## Branches

| outcome | what the paper says |
|---|---|
| Q1 ✅ | "batch size matters beyond composition": the +2.8 / +3.2 is reported as a size effect, with R_b beside it |
| Q1 ⛔, Q2 ✅ | the size effect is not separable from composition at these sizes; keep "batch-context sensitivity" |
| Q2 ⛔ | the batch composition itself moves ConInfer's benchmark score by R_50; report it as a protocol finding |
| Q3 ⛔ | the Potsdam lead depends on the order; the challenger sentence names it |
| Q5 ✅ | scene-coherent batches help ConInfer; the order is a reported choice in its own right |

No setting is changed after a run. A failed G0 stops the runner (nothing is scored).

## Amendment A1 (4 Nov 2026, before any permuted arm ran)

The design said "histogram-only caches". That was my error: `fair_eval.py` fits lever 2 (rung C, needed for
C_land and Q3) and so needs full score stacks. Caches are written with `--cache-full --cache-stride 2`, exactly as
`run_b50_trainsplit.sh` Part A did for the recorded batch-50 run. Nothing else changes: same arms, seeds, draws,
statistics and bars. G0 had already passed on the first attempt (eval.py 39.79 vs 39.79 on LoveDA; eval.py's mIoU
does not depend on the cache mode); fair_eval then stopped on the histogram cache, so no arm was scored.
