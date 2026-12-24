# FSS-SAM3 geometry controls: causes of F1 ⛔ and F2 ⛔ (20 Dec)

**Code checks (no fault found).** G-pub exact before and after every run (patched view without supports = published,
agreement 1.00000, max |Δ| 0); G-ev (same evaluation tiles in every arm); FSM really resamples (FSM ≠ P_A everywhere;
UAVid −1.22 [−1.27, −0.79]). Every class had a support in FSA except DLRSD `field`, `mobile home`, `tanks` (text only,
as recorded).

## F1 ⛔ (where the canvas shrinks the query, FSM − P_A < 0 with interval < 0 on both LoveDA and UAVid)
UAVid holds (−1.22, interval < 0); LoveDA −0.37 [−1.00, +0.28]. **Cause: wrong expectation.** Squeezing a LoveDA tile to
404 of 1024 rows costs less than predicted. Why it costs little is untested (no per-class or object-size analysis was
pre-registered).

## F2 ⛔ (at matched geometry the support helps, FSA − FSM > 0 on ≥ 3 of 5): holds on 2 (Potsdam, DLRSD)
**Cause: a design gap in the control, not a code fault.** `--mode small` resizes the query to the canvas's 1008 × 404
strip, but SAM 3's `set_image` then resizes that image to its square input, so FSM sees the tile at 404-row
resolution with its original aspect ratio. In FSA the query is drawn squashed (2.5 : 1) in the lower strip of a canvas
with a support above it. FSM matches the resolution but not the squash or the canvas layout, so FSA − FSM mixes the
support's content with the remaining canvas geometry. The pre-registered FSE arm (black support, same canvas, no box)
does match the geometry, but was run on draw 0 only as a descriptive control.

**Descriptive, draw 0 only (not a prediction; F2's verdict stands):**

| dataset | support content FSA − FSE | FSA − FSM (draw 0) | canvas geometry FSE − P_A |
|---|---|---|---|
| LoveDA | −0.15 [−1.91, +1.43] | −0.87 [−2.49, +0.64] | −1.10 [−2.00, −0.26] |
| Potsdam | +5.59 [+3.69, +7.36] | +4.29 [+2.88, +5.79] | −1.77 [−3.67, +0.16] |
| Vaihingen | +1.32 [−0.76, +3.85] | +0.04 [−1.99, +1.91] | −1.16 [−2.41, +0.09] |
| UAVid | −3.80 [−5.47, −1.34] | −3.20 [−5.96, −1.02] | −0.63 [−2.53, +0.61] |
| DLRSD | +8.44 [+5.25, +11.31] | +7.94 [+4.13, +10.82] | −0.09 [−2.91, +2.39] |

Against the geometry-matched control the support's content helps on Potsdam and DLRSD, is not resolved on LoveDA and
Vaihingen, and hurts on UAVid; the canvas layout itself costs about one point on LoveDA and Vaihingen (draw 0).

**Paper consequence.** F2 ⛔ changes the sentence "its weakness is not evidence against visual support": a one-shot
visual support helps on 2 of 5 datasets (Potsdam, DLRSD) at matched resolution and hurts or does not help on 3; the
draw-0 geometry-matched control (descriptive) shows that part of the loss on LoveDA and Vaihingen is canvas layout,
not support content. Reported as failed predictions with this cause.
