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

## Outcome (10 Oct 2026) — 8 of 9 hold; ⛔ R3 fails; A1 holds, narrowly

Gates: every re-evaluated FS reproduces its recorded value (largest gap 0.01); the per-pixel path
equals the histogram path exactly on all six runs.

**Recovery precision, LoveDA** (1469 held-out tiles; real-class pixels; vs rung A, discard 29.23%):

| rule | discard after | recovered | of which correct | wrong per right | newly discarded |
|---|---|---|---|---|---|
| C both levers | 21.12% | 8.50% | 71.9% | 0.39 | 0.39% |
| **FS SegFormer-B2** | **13.52%** | **18.72%** | **90.3%** | **0.11** | 3.00% |
| FS ResNet-18 | 12.18% | 19.50% | 89.8% | 0.11 | 2.45% |
| FP pseudo-label student | 7.48% | 22.64% | 76.2% | 0.31 | 0.89% |

Other datasets, FS SegFormer: Potsdam 4.78 → 1.01% at 78.7% correct; Vaihingen 7.71 → 0.81% at
80.0%; DLRSD 6.29 → 2.46% at 84.3%.

**Adaptive-fusion ceiling** (land cover; oracles peek):

| dataset | FS | SS | best fixed α on eval | tile oracle | over the best rule | pixel oracle |
|---|---|---|---|---|---|---|
| LoveDA | 61.68 | 60.87 | 61.90 | 61.05 | −0.85 | 74.35 |
| Potsdam | 81.12 | 79.06 | 81.12 | 83.49 | **+2.37** | 88.23 |
| Vaihingen | 81.53 | 79.67 | 81.78 | 82.82 | +1.03 | 88.49 |
| DLRSD | 67.24 | 69.63 | 69.20 | 75.56 | **+5.93** | 80.83 |
| DLRSD ResNet n100 | 54.38 | 57.21 | 60.87 | 71.80 | +10.92 | 77.12 |

⚠️ The tile oracle chooses each tile's option by the number of correct real-class pixels, not by
the pooled mIoU, so it is approximate and can fall below the best fixed rule (LoveDA −0.85).

**Draw-to-draw** (SegFormer-B2, 3 calibration draws × 2 seeds; land cover Δ vs C):

| dataset | FS − C | SS − C | FS − SS |
|---|---|---|---|
| Potsdam | **+8.85 ± 0.35** (6/6) | +7.03 ± 0.63 (6/6) | +1.82 |
| Vaihingen | **+7.38 ± 0.40** (6/6) | +5.56 ± 0.31 (6/6) | +1.82 |
| LoveDA | **+11.77 ± 0.83** (6/6) | +10.93 ± 0.71 (6/6) | +0.84 |
| DLRSD | **+24.20 ± 1.68** (6/6) | +24.72 ± 1.30 (6/6) | −0.52 (FS < SS in 3 of 6) |

| | bar | result | |
|---|---|---|---|
| R1 | FS recovers at ≥ 70% correct (LoveDA) | 90.3% | ✅ |
| R2 | FS recovers more than C | 18.72% vs 8.50% | ✅ |
| R3 | FS newly discards < 2% | 3.00% (ResNet 2.45%) | ⛔ |
| A1 ⭐ | tile oracle ≥ +2.0 over the best rule on ≥ 2 of 4 | Potsdam +2.37, DLRSD +5.93 | ✅ narrowly |
| A2 | DLRSD gains most | +5.93 | ✅ |
| A3 | best fixed α within 1.0 of FS on P/V/L | 0.00 / 0.25 / 0.22 | ✅ |
| M1 | FS − C > 0 in all 6 runs, all 4 datasets | 24 of 24 | ✅ |
| M2 | SS − C > 0 in all 6 on ≥ 3 of 4 | 4 of 4 | ✅ |
| M3 | sd ≤ 2.0 on Potsdam and Vaihingen | 0.35, 0.40 | ✅ |

**Branch: A1 holds.** Per this pre-registration a label-free (or calibration-fitted) per-tile or
per-pixel rule is pre-registered next, compared against confidence-weighted fusion, and must
capture a stated share of the ceiling. The oracle is never reported as a method. ⚠️ The case rests
on two datasets (Potsdam +2.37, DLRSD +5.93); on LoveDA and Vaihingen a single α is already near
the per-tile ceiling.
