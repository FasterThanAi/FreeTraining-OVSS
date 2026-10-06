# Idea 2 — label-free thresholds from cross-model agreement: CLOSED

**6 Oct 2026.** Pre-registered in `prereg/predict_agreement.md` (`4ebacb7`). Script `scripts/agreement_calibration.py`, runner `scripts/run_agreement.sh`, synthetic test `scripts/test_agreement_calibration.py`.

## What was tested

Three pipelines with different backbones, run on the same tiles:
- SAM 3 (SegEarth-OV3);
- CLIP + SimFeatUp (SegEarth-OV);
- CLIP + DINOv3 (ConInfer).

Each was treated as a noisy annotator. A Dawid–Skene model was fitted to their votes on the **unlabelled** fold. Each model's own (class, score-bin) was added as a fourth annotator by EM. The estimated labelled histogram was fed to the usual per-class τ fit.

The ceiling arm, P\*, runs the same EM with π and the other two confusion matrices taken from labels. If P\* fails, the models make the same mistakes and no estimator can help.

On synthetic data with independent errors, the method recovers the curve to 0.006 and matches the peeking oracle. On the real data it does not.

## Result (Δ land cover vs published τ, 5 folds)

| dataset · target | DS *(label-free)* | CONS *(label-free)* | P\* *(ceiling)* | M *(200 labels)* | curve err DS / P\* |
|---|---|---|---|---|---|
| LoveDA · SAM 3 | ⛔ −3.13 | −1.12 | +0.85 | +1.15 | 0.178 / 0.111 |
| LoveDA · SegEarth-OV | +1.06 | +4.21 | +4.01 | +4.57 | 0.308 / 0.173 |
| LoveDA · ConInfer | −0.40 | +0.30 | +1.63 | +1.96 | 0.264 / 0.158 |
| Potsdam · SAM 3 | ⛔ −1.46 | +0.05 | +1.19 | +1.05 | 0.154 / 0.066 |
| Potsdam · SegEarth-OV | +1.20 | +1.89 | +2.84 | +2.90 | 0.132 / 0.118 |
| Potsdam · ConInfer | +1.11 | +1.62 | +2.42 | +2.52 | 0.110 / 0.116 |

Within-class error correlation (φ, thresholded votes):

| pair | LoveDA | Potsdam |
|---|---|---|
| SAM 3 ~ SegEarth-OV | +0.236 | +0.335 |
| SAM 3 ~ ConInfer | +0.155 | +0.318 |
| SegEarth-OV ~ ConInfer | **+0.316** | **+0.423** |

Predictions: I1 ⛔ 0/6 · I2 ⛔ 0/6 · I3 ⛔ 0/6 · I4 ✅ · I5 ⛔ 2/6.

## Reading

1. ⛔ **The ceiling fails.** Even with labelled π and Θ, the curve error is 0.066–0.173 against a ±0.05 spec, on all six cells. The models' errors are positively correlated **given the true class**, on every pair and both datasets. That is the measured reason, and it is a property of the pipelines, not of the estimator.
2. ⛔ **Dawid–Skene makes it worse:**
   - it is behind the plain consensus baseline on all 6 cells;
   - it lowers SAM 3, the best pipeline, on both datasets (−3.13, −1.46).

   Correlated mistakes look like agreement, so EM learns them as truth.
3. ✅ **I4: the two CLIP pipelines share the most errors** (φ 0.32 / 0.42). They share a ViT-B/16. A second feature source (DINOv3) does not make ConInfer's errors independent of SegEarth-OV's.
4. ⚠️ **Unregistered: consensus helps the weaker models.** CONS reaches ≥ 50% of M on 3 cells, all with a CLIP target whose annotators include SAM 3. It is flat or harmful with SAM 3 as the target. This is a strong model pseudo-labelling weaker ones. It does not calibrate the best pipeline, and it costs three forward passes. Not claimed.

## What this closes

Label-free per-class thresholds have now failed by three independent routes. Each failure has a measured reason:

| route | result | measured reason |
|---|---|---|
| single-model proxies (`THRESHOLD_LAW` §12) | best curve error 0.111 vs a ±0.05 spec | the score is not the local precision |
| transfer from a labelled region (`LABEL_SHIFT_RESULTS`) | 0 of 8 label-free | class-conditional scores move (appearance shift) |
| ⭐ agreement of independent pipelines (this file) | 0 of 6; even the labelled ceiling misses the spec | errors correlated given the class, φ 0.16–0.42 |

> ⭐ **The ~200-tile calibration cost is irreducible for these pipelines.**
>
> Three things fail:
> - the model's own scores cannot estimate its precision curve;
> - a labelled curve from elsewhere cannot be carried over;
> - other models cannot vote it into place, because they fail on the same pixels.
>
> This is the strongest form the project's label-free negative takes. It belongs in the paper as the closing bound.
