# Deferral at five tiles on DLRSD: reading (2 Jan)

Numbers from `five_defer.json` and `why.json` (`scripts/five_defer_why.py`). The scorecard is generated.

**Result.** D1, D5, D6 hold; D2, D3, D4 fail. Deferral recovers +4.32 (fine-tune) and +4.30 (LoRA), on every draw, and ends at -0.97 and -0.09 against the zero-label model, both intervals containing 0. Less harm, no gain. The 5-tile advice does not change (fixed before the run).

**Fault check (own code first).** All gates passed. LoRA draw 3 stopped G-rep; the two code paths are identical in every training input and every count (`GREP_CAUSE.md`).
The rule reads training noise (1.91 over four runs of the recorded code, bar 1.5), but the gate run's `dock` (53) lies outside those four (12 to 18): a rare outcome, not explained further. Without that draw: LoRA D - A +0.15, D - X +3.92; fine-tune D - A -0.45, D - X +3.94.
**So the fine-tune's failure of D2 (limit -0.5) rests partly on draw 3**; that draw is valid (its repeat is within 0.10) and stays. D4 fails with or without it (-2.38 and -3.30 without). Draw 3 in the code is draw 4 in the paper.

**Cause (descriptive, read after the scores).** The zero-label model gives 10.7% of the labelled pixels, belonging to classes the tiles show, to a missing class. Deferral keeps those errors. On the labelled classes, in points of land-cover mIoU, fine-tune / LoRA: adaptation +1.60 / +2.59; keeping those pixels -1.63 / -1.74; thresholds fitted on five tiles -0.87 / -0.87.
