# Concentrated vs dispersed labelled tiles: cause of G2 ⛔ (20 Dec)

G2 predicted that the sampling effect (dispersed − concentrated) is larger for FT than for thresholds + scales (P_C),
with the interval of the difference above 0. FT − P_C sampling effect +0.72 [−0.79, +2.12]; LR − P_C +1.20 [−0.62, +3.24].

**Code checks (no fault found).** Every training step passed G-init and G-restore exactly (41 lines, agreement
1.00000) and every subset passed G-override (26 lines); the runner logged no other stop. The card's effects equal the
differences of the tabled group means (FT 78.88 − 76.38 = +2.50; P_C 74.02 − 72.24 = +1.77).

**Cause: a wrong expectation.** Thresholds + scales also lose when the labels come from one area (+1.77
[+0.16, +3.66]); concentrated area 13, the only concentrated selection missing a class (5 of 6), is below the
published reference for P_C (69.90 vs 71.77) and is the worst selection for every arm. FT does gain more from
dispersion than P_C (+0.72), but with four selections per group the difference is not resolved.

**Reading.** G1 ✅, G4 ✅: dispersed labels beat concentrated ones for FT (+2.50 [+1.02, +4.04]) and LR (+2.98); the
fused arm shows the largest effect (+3.11 [+0.60, +6.20]). G3 ✅: concentrated FT still beats the published setting on
4 of 4 source areas. The claim "fine-tuning is more sensitive to label placement than calibration" is not supported;
"every label-using arm prefers dispersed labels" is. One dataset (Vaihingen), one evaluation draw.
