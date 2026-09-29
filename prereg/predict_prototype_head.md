# Pre-registration: a prototype head, i.e. do SAM 3's own features raise mIoU on top of both levers?

**Committed 29 Sep 2026, before any dense feature map has been extracted.** The script
`scripts/proto_head.py` is committed with this file.

## Where this comes from: the screen, scored

`prereg/predict_feature_separability.md`, run on 29 Sep. Tree vs grass, 300 held-out Potsdam tiles:

| source | pair AUC | text + α·proto |
|---|---|---|
| text (SAM 3 head) | 0.875 | — |
| **proto(SAM 3 `vision_features`)** | **0.885** | **0.926 (+0.051)** |
| proto(DINOv3 SAT-493M) | 0.888 | 0.926 (+0.051) |
| proto(SAM 3 `backbone_fpn[0]`) | 0.713 | 0.884 |

What was scored:

- **P1 holds, but only by 0.001** over its +0.05 bar.
- P2 fails.
- P3 holds, by 0.003.
- P4 holds: a prototype alone is **worse** than text (68.8% against 82.3% multi-class accuracy). It
  helps only as a second opinion.

Three readings:

1. **SAM 3's prompt-free image features already rank tree against grass better than its own
   text-conditioned head does.** 0.885 against 0.875, and that is with a plain mean prototype.
   Part of the distinction is lost in text grounding.
2. **DINOv3 adds nothing over SAM 3's own features** (0.926 = 0.926). The second model and its
   licence are **not needed**, and the overlap with ConInfer goes away.
3. ⭐ **Why this can survive where five interventions did not.** The pair AUC is **invariant to
   any per-class scale**: multiplying `s_tree` by `w` shifts log `s_tree` − log `s_grass` by a
   constant, and a constant shift does not reorder pixels. So lever 2 **cannot** produce this
   gain, and every earlier failure had left the AUC untouched. This is the first intervention that
   moves the AUC. Whether that becomes mIoU after both levers is the question here.

## The head, fixed here

For each class `c`, the fused score is

```
s'_c(x) = s_c(x) · exp( α · ( cos(f(x), p_c) − 1 ) )
```

- `s_c` is SAM 3's pipeline score.
- `f(x)` is SAM 3's `vision_features` (72×72×256), bilinearly upsampled to the pixel.
- `p_c` is the class prototype: the mean of L2-normalised features of the class's pixels over the
  **200 calibration tiles** (`~/outputs/feat_potsdam`, fixed). No held-out label builds it.
- **α = 0 is exactly the published pipeline.** The −1 keeps `s'_c ≤ s_c`.
- `s'_c` then replaces `s_c` everywhere, the threshold included, and both levers are refit on it.

**α** is chosen from {0, 1, 2, 4, 8, 16, 32, 64, 128}, by the same objective (real-class mIoU,
per-class τ refit) on the calibration folds only. **α = 0 is in the grid**, so the fit can switch
the head off.

## Protocol

- **Tiles.** The same 300 held-out Potsdam tiles, the same 5 folds (seed 0), and the same paired
  pixel subsample as the self-exemplar screen.
- **Scores.** The T arm of `~/outputs/sep_potsdam` supplies `s_c`. Only `vision_features` is new.
- **Arms.**
  - **T**: rungs A, B and C, as before.
  - **P**: prototype head. α and τ are fitted on the calibration folds (rung B′), then lever 2 is
    fitted on `s'` (rung C′).
- **Paired gains:** B′ − B and C′ − C, exact over every cached pixel of the held-out fold.

## Gates

| gate | condition |
|---|---|
| **H0** | the T rungs reproduce the self-exemplar screen's T row (A 58.97, B 58.96, C 63.99) within **0.05** |
| **H1** | α = 0 reproduces T exactly, bit for bit (checked in code) |
| **H2** | the pair AUC of `s'` on held-out pixels, at each fold's fitted α, is ≥ the text AUC |

## Predictions

| | prediction | branch |
|---|---|---|
| **Q1** ⭐ | **C′ − C ≥ +1.0 mIoU, paired, mean − 2·sd > 0 and 5/5 folds** | fails → the closure below |
| **Q2** | B′ − B > C′ − C: part of the gain overlaps lever 2, but not all of it, because the AUC gain is scale-invariant | if B′ − B ≤ C′ − C, the head and lever 2 are fully independent |
| **Q3** | the gain is concentrated on `tree` and `grass`, over 50% of the summed real-class ΔIoU | if elsewhere, report where |
| **Q4** | the fitted α is > 0 in 5 of 5 folds | if α = 0 is chosen, the calibration objective does not want the head |

Honest prior on Q1: **about 35%**. The AUC gain is real but small (+0.051), and 0.05 of AUC on one
pair is not obviously worth a full point of mIoU over six classes.

## Closure

If Q1 fails, the prototype head is **not a result on Potsdam**. It is reported as: *SAM 3's
image features carry grass/tree information its text head does not use (AUC +0.05), but not enough
to move mIoU after both levers.*

⛔ Afterwards, under this file:

- no learned classifier on the features;
- no multi-prototype or k-NN variants;
- no second dataset.

**If Q1 passes**, Vaihingen gets the same script with the rule unchanged. Its starved class is
`grass`, the mirror of Potsdam. A short addendum is committed before that run.
