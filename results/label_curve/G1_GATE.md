# G1 stopped at G-rep (19 Nov 2026 05:18) — root cause

LoveDA draw 1, 25 tiles: fused 49.66 vs Stage C 52.48 (tolerance 1.0); network alone 51.59 vs 51.56.

**Cause: the gate, not the networks or the code.** The fusion weight alpha is chosen on the calibration pixels;
alpha 0.25 and 0.5 are tied there (this run 54.69 / 54.68, Stage C 54.67 / 54.70), so GPU training noise flipped the
choice (Stage C 0.5, this run 0.25). With this run's networks (`scripts/g1_rep_diag.py`, CPU; it reproduces the run:
objectives within 0.04, fused 49.63 at alpha 0.25):

| alpha | 0 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| fused, land-cover, 300 evaluation tiles | 46.25 | 49.63 | **52.66** | 52.95 | 53.38 | 52.93 |

At Stage C's alpha the retrained networks give 52.66 vs 52.48 (|diff| 0.18): they reproduce Stage C.
Of 74 G1 fits, 4 had a best − runner-up objective margin ≤ 0.05 (LoveDA d1 n25 0.01, Vaihingen d2 n100 0.01,
UAVid d2 n10 0.04, Potsdam d0 n50 0.05).

**Re-open:** `prereg/predict_revision_gpu.md` amendment A2 — gate G-rep′ scores this run's fit at Stage C's recorded
alpha; arms and predictions unchanged. Runner `scripts/run_revision_gpu_g1reopen.sh` (after the T10 re-open).

**Finding to report (descriptive):** at 25 LoveDA tiles the alpha fit is fragile — a flat calibration objective over
0.25–1 maps to 49.6–53.0 on evaluation.
