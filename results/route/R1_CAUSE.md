# Step 1, R1 ⛔: root-cause check (2 Dec 2026)

**Verdict: no fault found in our code or logic; the statistic does not carry the signal.**

Checks:
- Self-test passes (planted shares recovered exactly; a mutated ignore set changes o(L); permutation p behaves at
  rho = +1 and −1).
- G-unit: the never-labelled classes from `sb.unseen_classes` equal the recorded `U` on 5 of 5.
- The outcome column is the recorded table: e.g. UAVid `tree` A 48.89 / N 40.24 and LoveDA `agricultural`
  67.17 / 68.06 equal `results/sam3ft/SCORECARD_anchor.md`.
- Published land-cover on the training tiles is in the expected range (LoveDA 46.3–50.1, UAVid 56.07 on all three
  draws because UAVid's 200 calibration frames are one set).

Why it fails (descriptive, not predictions):
- The published model rarely labels never-labelled pixels as a labelled class: o(L) ≤ 0.06 on 24 of 25 classes
  (LoveDA `agricultural` 0.13 is the only one above the 0.10 cut, and its A − N is −0.90). UAVid `tree`, where the
  negatives cost most (A − N +8.65), has o 0.021. The negatives' cost is not visible in the published decisions; it
  arises in training (the labelled word's score, not its argmax, is pushed down on pixels that look like it).
- The largest swings are on DLRSD classes with o ≈ 0 and few pixels (airplane +19.30, dock +16.73, tanks −16.25,
  mobile home −15.05, sea −14.22): they are not overlap effects.
- Not rescued by other cuts of the same data (descriptive only, no verdict changes): without DLRSD rho −0.29 (n 14);
  r(L) instead of o(L) rho −0.10 (n 24).

Consequence (pre-registered branch): candidate 1 stops as a method. A score-level statistic (mean published score of
L on the ignore region) is a different router and would need its own pre-registration; it is not run here.
