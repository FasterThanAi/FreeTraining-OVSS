# Idea 1 — label-shift threshold transfer: CLOSED, and why

**6 Oct 2026.** Pre-registered in `prereg/predict_label_shift.md` (`e1d1127`) before any real cache was read. Full table and scorecard there.

**The question.** Can per-class τ be moved to a new region with zero labels there, by reweighting the labelled source's `P(pred, bin | class)` with target class priors estimated from unlabelled predictions (MLLS / BBSE)?

**Answer: no.** 10 pairs, 4 datasets (LoveDA domains and splits, UAVid, Potsdam↔Vaihingen), 3 pipelines (SAM 3, SegEarth-OV, ConInfer):
- even with the TRUE target priors (R\*), reweighting closes ≥ 50% of the copy→matched gap on only **2 of 7** pairs;
- the label-free version (MLLS) beats copying on **0 of 8** within-domain pairs and is catastrophic on several;
- MLLS's prior estimate is worse than doing nothing on 7 of 10 pairs.

**The reason is measured, not argued.** Under true priors, the reconstructed target histogram differs from the real one by **1.8–6.3×** the no-shift noise floor on 9 of 10 pairs. The class-conditional score distribution moves between regions, even within one dataset and one sensor. Label shift holds only on UAVid train→val (0.8×), where copied thresholds already work (+1.03).

> ⭐ **A general, reusable finding: in remote sensing, per-class threshold miscalibration across regions is APPEARANCE (conditional) shift, not class-mix shift.** It is why every "calibrate on the distribution you evaluate on" caveat in this project held, and it rules out the whole family of prior-correction methods (Saerens, BBSE, MLLS and their Bayesian variants) for this problem.

Scripts: `scripts/label_shift_transfer.py`, `scripts/test_label_shift_transfer.py`, `scripts/run_label_shift.sh`.
