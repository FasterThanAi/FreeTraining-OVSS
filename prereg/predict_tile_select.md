# Pre-registration: which tiles to label (the ceiling for choosing 25 calibration tiles)

Written 12 Nov 2026, before any run. Branch `fable/research`. CPU only.

## 1. Question

The guide's concern is the 200 labelled tiles. Stage B and the point budget show that 25 tiles drawn at random are
a poor calibration set on some datasets (rung C − A at 25 dense tiles: LoveDA −0.49, DLRSD +0.16) while 200 are good.
Is that because 25 tiles carry too little information, or because *which* 25 matters? If the choice matters, a rule
that picks the tiles before anyone labels them would cut the label budget. This experiment measures the ceiling
first, then three simple label-free rules.

## 2. Closed results that bear on this

Predict room:
- Point budget P4 ✅: at 1000 points, 200 tiles × 5 points beat 25 tiles × 40 by +0.93 to +3.82. Spread matters.
- Point budget P3 ✅: stratifying points by predicted class helps at 1000 points (+0.70 to +1.43), not on LoveDA.
- Stage B: at 5 tiles refitting the threshold hurts (LoveDA −2.33, DLRSD −5.83), so small sets are unsafe.

Predict failure of a label-free rule:
- Conflict scorecard F5 and the opportunity rule: label-free statistics did not predict where a change helps.
- Label-free calibration is closed six ways; but those estimate *parameters* without labels. Here labels are still
  bought; only the choice of tiles is label-free. That is what is different.

One strong predictor of failure for the *rule*, none for the ceiling. The run is allowed.

Known limit, stated now: at 25 tiles the student fusion already beats the levers on 5 of 5 (Stage C). A pass here
only licenses a GPU test of the same selection for the student's training tiles; it is not a method by itself.

## 3. Design

- Pipeline: SegEarth-OV3 recorded caches, five datasets, three fair-eval draws (UAVid's three draws share one
  calibration set). Fit: the dense rule of `fair_eval.py` (per-class scale then thresholds, rung C), through
  `point_budget.py`'s functions. Scoring: exact, on the record's evaluation tiles.
- Pool: the draw's calibration tiles (200). Subset size 25.
- Arms: 200 random 25-tile subsets per draw (seeded); the full set; Stage B's nested 25 tiles; and three selectors
  that use only the model's predictions on unlabelled tiles:
  - **SC, scene spread:** round robin over scenes, a random tile from each (10 repetitions). Not applicable where
    every tile is its own scene.
  - **PB, class balance:** greedy; add the tile that makes the pooled predicted-class distribution (land-cover
    classes, published rule) most even.
  - **PR, representative:** greedy; add the tile that brings the pooled predicted-class distribution closest (L1)
    to that of all 200 tiles.
- **Ceiling (the peeking oracle, made honest):** split the evaluation scenes in two halves (20 random splits per
  draw); choose the best random subset by its score on one half; report its score on the other half minus the mean
  of all random subsets there. This is what a perfect selector could reach among 200 candidates, without the
  winner's curse.
- Intervals: 95% scene bootstrap over evaluation scenes, paired across arms, averaged over draws.

## 4. Gates (hard stops)

- G-fit: the fit on the full set reproduces the recorded thresholds and scale; the fit on Stage B's nested 25 tiles
  reproduces the point-budget run's D25 parameters.
- G-A, G-B, G-C: land-cover mIoU of A, B, C equals the record within 0.005 on every draw.
- G-sel: every subset is 25 distinct tiles of the draw's calibration set.

## 5. Predictions (land-cover mIoU, rung C; "≥ 3 of 5" scales down if fewer datasets apply)

- **S1 ⭐ (kill line):** the ceiling is ≥ +1.0 on ≥ 3 of 5.
- **S2:** random 25-tile subsets have a standard deviation ≥ 1.0 on ≥ 3 of 5.
- **S3:** split-half rank correlation of subset scores ≥ 0.5 on ≥ 3 of 5 (a good subset is good on other scenes).
- **S4:** scene spread beats the random mean, interval above 0, on ≥ 3 of the datasets with scenes.
- **S5:** one selector (the same one) closes ≥ 50% of the gap between the random mean and the full set on ≥ 3 of 5.
- **S6:** among random subsets, distance of the predicted-class mix from the pool correlates with the score at
  ≤ −0.3 on ≥ 3 of 5.
- **S7:** class balance beats the random mean, interval above 0, on ≥ 3 of 5.

My expectation: S1, S2 hold; S3 uncertain; S4 holds weakly; S5 fails; S6, S7 uncertain. A failed prediction is
reported as failed.

## 6. Branches

- S1 ⛔: tile selection is closed as a method. The paper recommends random tiles spread over scenes and reports the
  spread of random 25-tile sets as a risk.
- S1 ✅ and S5 ✅: pre-register the GPU test: the same rule for the 25 tiles a student is trained on.
- S1 ✅ and S5 ⛔: room exists, simple rules do not find it. No further selector on these tiles without a new
  pre-registration that names what is different (for example image features).

Nothing is changed after the numbers are seen: subset size, number of subsets, selectors, bars and seeds are fixed
in `scripts/tile_select.py`. Full mIoU is reported next to land-cover.

## 7. Limits

One pipeline; calibration only (no student); 200 candidate subsets is a lower bound on the true best; selection is
simulated inside a 200-tile pool, not the whole unlabelled set; prior work on active learning for segmentation is
not yet read, so no novelty is claimed.

## 8. Commands

```
python scripts/tile_select.py selftest
nohup bash scripts/run_tile_select.sh > ~/logs/tile_select.log 2>&1 &
```

## Amendment A1 (12 Nov, before any scoring)

The run stopped on UAVid before any fit: the calibration tiles come from the train cache, whose file names
(`seq1_file12-7`) the scene rule for evaluation tiles does not match. For UAVid calibration tiles the scene is now
the name without its trailing frame index (21 groups of about 10 frames). This grouping is read from the file
names, not checked against the dataset's sequence list. It affects only the scene-spread selector and the
"number of scenes" statistic on UAVid. Potsdam, Vaihingen and LoveDA had finished their runs (gates exact); no
scorecard had been generated. Nothing else changes.
