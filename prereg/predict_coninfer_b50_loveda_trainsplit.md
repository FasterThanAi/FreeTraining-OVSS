# Pre-registration: ConInfer at its published batch size, and LoveDA priced with train-split labels

**Written 1 Nov 2026, before either run.** Committed first. Both answer points from the external reviews
(Gemini: batch 50; Gemini/ChatGPT: in-split calibration may be optimistic). Nothing already scored is re-scored.

## Part A — ConInfer at batch 50

Every ConInfer number in the project is at batch 8 (one 16 GB card was assumed too small for 50; never tried).
ConInfer fits its GMM over the whole batch (`ConInfer_segmentor.py: predict`, `gmm.py: gmm_fitting`), so the batch
is part of the method. Our LoveDA reproduction is 36.99 against the published 39.33 (batch 50).

- **Run:** their `configs_ConInfer/cfg_{loveda,potsdam}_1gpu.py` with only `test_dataloader.batch_size=50` changed
  (published value; tile order is the dataloader's, as published), cached by `coninfer_cache.py --cache-full
  --cache-stride 2` (read-only wrapper), then `fair_eval.py` on the recorded LoveDA / Potsdam split rules.
- **Pre-declared fallback, only on CUDA out-of-memory:** encode the 50 tiles in chunks of 8 (`dense_forward`'s
  chunk size, an engineering constant) while the GMM is still fitted over all 50. The GMM's input is unchanged by
  this, so the method is unchanged. Reported if used.
- **Gates.** A0 the read-only wrapper's rule check passes; A1 the fair-eval draws reproduce the batch-8 record's
  calibration and evaluation digests (same tiles).
- **C1** LoveDA mIoU at batch 50 (eval.py, all 1669 tiles) is ≥ 38.16, i.e. closes at least half of the
  reproduction gap.
- **C2 ⭐** at equal calibration (rung C, land cover, mean of the 3 draws) ConInfer-b50 minus SegEarth-OV is ≤ +0.3
  on both LoveDA and Potsdam: no lead appears at the published batch.
- **C3** the published-setting full mIoU moves by ≥ 0.5 between batch 8 and batch 50 on at least one dataset.

| outcome | written |
|---|---|
| C1 holds | the reproduction gap is the batch; the ConInfer rows report batch 50 beside batch 8 |
| C1 fails | the gap stays unexplained and is stated so |
| C2 fails | the challenger claim is restated for ConInfer at its published batch |

## Part B — LoveDA priced with labels from the train split

On LoveDA, Potsdam and DLRSD the 200 calibration tiles come from the evaluation split (scene-disjoint from the
evaluation tiles). A user's labelled tiles may come from elsewhere; on LoveDA a train-split calibration of SAM 3
lost −0.12 (WEEK3 §9b). Here every LoveDA step is re-priced with calibration drawn from LoveDA **train** (2522
tiles, 3 draws of 200, seeds 0–2) and evaluation on **all 1669 val tiles**.

- **Caches:** histogram-only train caches for the six CLIP methods and ConInfer (batch 8, as its val record), and a
  (conf, pred) train cache for SegEarth-OV3; same configs, overrides and grid (stride 2) as the recorded runs.
  ProC-SAM3 is not cached: its LoveDA step is not positive at the published setting, so it has no price.
- **Gates.** T0 each evaluation cache reproduces its record's all-tile full mIoU at the published τ (±0.02);
  V2 identical labels across methods on every evaluation and calibration tile.
- **T1 ⭐** the median price of LoveDA's positive steps that 200 train tiles reach is higher than with in-split
  calibration (4): in-split calibration is optimistic.
- **T2** at least 3 of LoveDA's 5 positive steps are still matched by ≤ 200 train tiles.
- **T3** the backbone change SegEarth-OV → SegEarth-OV3 stays > 200.

| outcome | written |
|---|---|
| T1 and T2 hold | prices are dearer with out-of-split labels but small steps stay cheap; both columns reported |
| T2 fails | the "handful of tiles" headline is restated as an in-distribution-calibration result |
| T1 fails | in-split calibration is not optimistic on LoveDA; reported |

## Amendments

**A1 (1 Nov, after scoring, before any of the following was computed).** Descriptive follow-ups, no new
prediction; each applies a definition already fixed elsewhere:
- ConInfer-b50 vs SegEarth-OV and ConInfer-b50 vs ConInfer-b8: eqcal reports on the same draws and the wave-2
  pair statistic (scene jackknife, `scripts/audit_wave2.py pair`). "Resolved lead" keeps the wave-2 rule
  (`prereg/predict_audit_wave2.md`: C ≥ the survival bar and the scene interval above 0).
- The SegEarth-OV → ConInfer price at batch 50 on LoveDA and Potsdam: `label_value.py` with the batch-50 record in
  place of the batch-8 one, robustness mode (`prereg/predict_price_robustness.md`, 400 scene resamples).

