# Pre-registration: prototype head v2. v1 was badly posed; this fixes the score scale and nothing else

**Committed 30 Sep 2026, before v2 has been run on any real data.** v1
(`prereg/predict_prototype_head.md`, run 29 Sep) is **not overwritten**. Its result stands in
`results/proto/potsdam_head.md`, and it is recorded here as *badly posed*: the same treatment as
UAVid's U4 and DLRSD's D6.

## Why v1 was badly posed, measured rather than argued

v1 fused `s'_c = s_c · exp(α(cos_c − 1))` and then **thresholded `s'`**. The cosine to the
prototypes has a median of **0.504** (p10 0.210, p90 0.679). So at the fitted α of 16–32 every
score was multiplied by e^−8 or less. From the read-only diagnosis (`proto_head.py --diagnose`, run
on v1's own outputs and v1's own αs):

| fold | α | winning score in threshold bin 0 (< 0.005): text → fused | pair AUC, text | fused, v1's `log(s+1e-4)` | fused, exact |
|---|---|---|---|---|---|
| 1 | 32 | 0.0% → **100.0%** | 0.876 | 0.844 | **0.920** |
| 2 | 16 | 0.0% → **84.0%** | 0.911 | 0.859 | **0.933** |
| 3 | 16 | 0.1% → **83.9%** | 0.866 | 0.869 | **0.887** |
| 4 | 16 | 0.0% → **82.6%** | 0.840 | 0.824 | **0.879** |
| 5 | 16 | 0.0% → **81.8%** | 0.893 | 0.868 | **0.917** |

Two defects, both of **score scale**, neither of the features:

1. **Lever 1 was disabled.** 82–100% of winning scores sat in the lowest of the 200 threshold bins,
   so the per-class thresholds had no resolution to act with. v1's C′ − C therefore compared "both
   levers" against "lever 2 plus a blind lever 1".
2. **Gate H2 measured a floor, not the head.** `log(s′ + 1e-4)` saturates once `s′ < 1e-4`, and
   that is what reported the AUC falling. Computed exactly, **the fused pair AUC rises in 5 of 5
   folds**, mean 0.877 → **0.907**.

## v2, one change: the prototype acts at the argmax only; the threshold reads the RAW score

This is the project's own lever-2 convention (`argmax_reorder.py`), which exists for exactly this
reason: a threshold should read a score on its native scale.

```
pred(x) = argmax_c [ log s_c(x) + α · cos(f(x), p_c) + log w_c ]
keep    if  s_pred(x) ≥ τ_pred          (the RAW SAM 3 score)
```

- **α = 0 with w = 1 is the published pipeline, histogram for histogram.** This is checked in code.
- `w` is lever 2, now fitted on this fused argmax. `τ` is lever 1, on the raw score. Both are refit
  exactly as before: the same grid, geometric-mean renormalisation, and the fast exact τ fit.
- **Unchanged from v1:**
  - α grid {0, 1, 2, 4, 8, 16, 32, 64, 128};
  - prototypes (SAM 3 `vision_features`, 200 calibration tiles);
  - the 300 held-out Potsdam tiles, the 5 folds (seed 0) and the paired pixel subsample;
  - the objective (real-class mIoU);
  - the gates and the bar.
- **The only difference: how α is chosen.** In each calibration fold, α is picked by the best
  real-class mIoU after refitting τ (lever 1). Lever 2 is then fitted at that α.

## Gates

| gate | condition |
|---|---|
| **H0** | T row = 58.97 / 58.96 / 63.99 (unchanged code path) |
| **H1** | α = 0 reproduces T's histograms exactly |
| **H2′** | pair AUC in exact log space: fused ≥ text on held-out, pooled over folds |

## Predictions

| | prediction |
|---|---|
| **Q1** ⭐ | **C′ − C ≥ +1.0 mIoU, paired, mean − 2·sd > 0 and 5/5 folds.** The same bar as v1. |
| **Q2** | B′ − B > C′ − C: partial overlap with lever 2 |
| **Q3** | `tree` + `grass` carry > 50% of the real-class gain |
| **Q4** | α > 0 in 5/5 folds |
| **Q5** | `car` loses less than it did in v1 (−3.54 IoU), because a raw-score threshold no longer discards small-object pixels whose fused score was crushed |

Honest prior on Q1: about **40%**. The exact AUC gain is real in every fold (+0.03 on average),
but one pair's AUC is a small part of a six-class mIoU.

## Closure

**v2 is the only re-run.** If Q1 fails, the prototype head is closed on Potsdam, and it is written
up with both versions and this diagnosis.

⛔ No third fusion form, no multi-prototype or k-NN variants, no learned classifier.

**If Q1 passes**, Vaihingen gets the same script, unchanged, under an addendum committed first.
