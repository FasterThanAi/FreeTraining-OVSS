# Pre-registration: recovery precision, the adaptive-fusion ceiling, and draw-to-draw uncertainty

**Written 9 Oct 2026, before any of the three was measured.** Commit hash is the timestamp.

## What is measured

1. **Recovery precision** (`student_distill.py --analysis`, saved checkpoints, no retraining). Of
   the real-class pixels the published pipeline (A) discards, the share each rule gives back, the
   share of those that are correct, and the pixels it newly discards. Same accounting as
   DISCARD_AFTER_RESULTS.md (both levers: 79.2% correct on LoveDA, 5-fold).
2. **Adaptive-fusion ceiling** (same pass). The deployed rule uses one α per dataset. Per tile,
   with the labels, choose the best of {every α of the grid with its own fitted (w, τ), the
   student alone}; and per pixel, count a pixel right if C, the student or FS is right. Both
   oracles peek. Datasets: the SegFormer-B2 runs at 200 tiles on Potsdam, Vaihingen, LoveDA and
   DLRSD, plus DLRSD ResNet-18 at 100 tiles (where fusion fell below the student).
3. **Draw-to-draw uncertainty** (`run_student_draws.sh`, new training). Calibration draws 1 and 2
   (draw 0 is the recorded one), SegFormer-B2, student seeds 0 and 1, the same four datasets and
   split rules as the recorded runs: 6 (draw, seed) runs per dataset.

A gate precedes every number: the per-pixel decisions must equal the histogram path exactly,
and the re-evaluated FS must reproduce its recorded value.

## Predictions

| | prediction | bar |
|---|---|---|
| **R1** | the fused student's recoveries on LoveDA are mostly right | FS recovers at ≥ 70% correct |
| **R2** | it recovers more than both levers | FS recovered share > C's |
| **R3** | it rarely discards what A kept | FS newly discarded < 2% of real px |
| **A1** ⭐ *decision* | adaptive fusion is worth building | tile oracle − max(FS, SS, best fixed α) ≥ +2.0 land cover on ≥ 2 of the 4 SegFormer datasets |
| **A2** | DLRSD has the most to gain | the largest tile-oracle gain of the four is DLRSD's |
| **A3** | the single α is well fitted where fusion already works | best fixed α on evaluation within 1.0 of deployed FS on Potsdam, Vaihingen, LoveDA |
| **M1** | the fused gain is not a lucky draw | FS − C > 0 in all 6 runs on all 4 datasets |
| **M2** | the student alone beats C on most datasets in every draw | SS − C > 0 in all 6 runs on ≥ 3 of 4 datasets |
| **M3** | the spread is small where scenes are many | sd of FS − C over the 6 runs ≤ 2.0 on Potsdam and Vaihingen |

## Branches

- **A1 fails.** Adaptive fusion is closed: even a per-tile oracle buys under 2 points. Report the
  ceiling; no gating module is built.
- **A1 holds.** A label-free per-tile or per-pixel rule is pre-registered next, compared against
  confidence-weighted fusion, and must capture a stated share of the ceiling. The oracle itself
  is never reported as a method.
- **M1 fails on a dataset.** That dataset's student result is draw-dependent; report its spread,
  and the 200-tile figure as a single draw.
