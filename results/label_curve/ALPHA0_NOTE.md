# Why fused − tuned is not 0 where alpha = 0 (22 Nov 2026, descriptive; read from the code, no new run)

Cells with alpha = 0 on all three draws still differ from the tuned arm: LoveDA n5 −0.10, DLRSD n5 +0.49,
DLRSD n10 −1.28 (`SCORECARD.md`).

**Cause: two fits of the same rule on different pixel samples; not a code fault.**
- Tuned (P_C, `label_curve.py fit_levers` = Stage B's lever fit): scale by `argmax_reorder.fit_scale` on a
  40,000-pixel subsample per labelled tile (`prompt_stageb.SUBSAMPLE`), thresholds by `prompt_ceiling.fit`.
- Fused at alpha = 0 (`prompt_stagec.fit_fusion` → `student_distill.fit_rule` → `proto_head.fit_scale_split`,
  `vocab_calibrate.fast_fit_tau`): the same form (per-class scale, then per-class threshold) refitted on the fusion
  calibration pixels, 10,000 per tile (`prompt_stagec.PX`, rng seed [0, draw, n, 17]), scores rounded to fp16.
  With alpha = 0 the network term is dropped (`fused_conf`: `Lp if al else None`).
- So at alpha = 0 the two arms are two fits of one rule on different samples; at 5–10 tiles that sampling noise is
  up to about a point. This is Stage C's recorded design (same as the records the paper's tables use).

**Consequence for the paper:** `paper_equal/main.tex` said "With α = 0 this is arm 2 exactly"; corrected to "the
form of arm 2, refitted on its own pixel sample", and the DLRSD 10-tile cell is described as fitting noise, not as
the network being too weak.
