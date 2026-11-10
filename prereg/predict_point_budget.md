# Pre-registration: the label budget in points (direction B, step B0)

**Written 10 Nov 2026, before `scripts/point_budget.py run` has read any real cache.** The commit hash is the
timestamp. Nothing below is changed after the run. A failed prediction is reported as failed.

The kill line (P1) was fixed earlier still, in `docs/RESEARCH_ASSESSMENT.md` section 4 (`0ba56dd`): "stop unless 1,000
points or fewer reach 90% of the 200-tile gain on at least 4 of the 5 SAM 3 caches". It is copied here unchanged.

The CPU self-test passes (`python scripts/point_budget.py selftest`, Python 3.11, `POINT-BUDGET-SELFTEST PASS`):
- **Threshold fit.** The vectorised fit equals `tau_cv.fit` exactly on 240 random histograms: dense, sparse, with a
  class that has no labelled pixel, with the catch-all first, last, and as an unscored sink.
- **Scale fit.** The weighted scale fit equals `argmax_reorder.fit_scale` with a catch-all and with a sink, finds a
  scale different from 1, and is unchanged by a constant weight.
- **Weights.** The weighted histogram equals `argmax_reorder.hist_at` with unit weights; a weight of 2 equals a
  duplicated point.
- **Sampling designs.** Points are distinct; design weights sum to the pool; a small stratum or tile is taken whole;
  the weighted total is unbiased over 400 samples; the whole pool gets weight 1.
- **Scoring.** Per-pixel decisions equal `tau_oracle.confusion_at` on the histogram, and every labelled pixel is
  counted.
- **Click estimator.** With every pixel clicked and the exact K it returns the dense thresholds; K = N(0) moves them.
- **End to end.** On fake caches, `fair_eval.py` writes a record and the run reproduces its draws, its fitted
  parameters and its A, B and C (with a catch-all and with a sink). A record with a changed scale stops the run.
- **Scorer.** The scorecard is generated from the prediction list; the branch table gives the expected branch for
  synthetic verdicts; an incomplete set of datasets is marked and takes no branch.

## 1. Why

Review point R2 and the guide's question ("is 200 labelled images few?") are about the label budget. The honest
answer is that 200 dense tiles is not few (`docs/RESEARCH_ASSESSMENT.md` section 3.1). But a densely labelled tile may
be a wasteful unit. Our records show that tiles of one scene are strongly correlated (design effect 3.23 to 8.24,
`RESOLVABILITY_RESULTS.md`), and the scale fit already uses only a sample of each tile's pixels.

**Question.** For the two fitted parameter sets (one threshold per class, one scale per class), can a small sample of
labelled *points*, drawn by a known sampling design from the same calibration tiles, replace the dense labels?

This step tests the calibration parameters only. It trains nothing and uses no GPU.

## 2. Closed results that bear on it (the rule in `CLAUDE.md` section 1)

| closed result | what it predicts here | what is different this time |
|---|---|---|
| Click calibration: 300 clicks per class reached 80% of the dense threshold gain on only 2 of 6 caches (`CLICK_CALIBRATION_RESULTS.md`, K1 ⛔). | Points fail for thresholds on LoveDA, Potsdam and UAVid. | That estimator rebuilt IoU from a precision curve and replaced the class's true pixel count K by N(0), the pixels the model assigns to the class. The file measures that this costs 0.72 to 2.80 mIoU held out and names it as the cause. Here nothing is replaced: a design-weighted sample estimates the whole (truth, prediction, score) table, and the recorded fit is run on it. P6 re-runs the old estimator with the exact K, the ceiling that file asks for. |
| With 5 or 25 dense tiles, refitted thresholds fall below the published setting on several datasets (`results/promptb/SCORECARD.md`, P_B − P_A at n = 5: LoveDA −2.33, Potsdam −1.42, DLRSD −5.83). | A small labelled sample can do harm. | Those samples were few *tiles*. Here the points are spread over all 200 tiles of the draw. P4 tests exactly this difference, and P5 tests harm. |
| The scale's search range is sensitive: on LoveDA a wider range raised the spread fourfold (`PROGRESS_SINCE_LEVERS.md` section ⑥). | The scale fit is noisy with little data, most of all on LoveDA and for rare classes. | Nothing. This is a reason to expect P1 to fail on LoveDA and DLRSD. |

Two closed results predict failure, so the difference is named above, as the rule requires.

## 3. The method (fixed now)

**Data.** SegEarth-OV3 on LoveDA, Potsdam, Vaihingen, UAVid and DLRSD: the five recorded fair-eval records
(`results/fair/<dataset>_SegEarth-OV3.json`), their three recorded draws, their calibration tiles and their evaluation
tiles, on the recorded pixel grid.

**The pool** of a draw is every labelled grid pixel of its calibration tiles (200 tiles).

**The fits** are `fair_eval.py`'s, unchanged: the same threshold grid (201 values), the same scale grid (11 values
from 0.40 to 2.50), three rounds, objective "real", the same start, the same strict-improvement rule and tie-break.
They are re-written only so that they accept weighted samples (and run fast enough); gate G-D checks that they
reproduce the record.

**Arms.** For each dataset and draw:

| arm | labelled data | fitted on |
|---|---|---|
| D200 | all labelled pixels of the 200 tiles | the record's own fit (thresholds on all pixels, scale on its recorded 40,000-pixel sample per tile). **Gate and reference.** |
| D25, D5 | all labelled pixels of 25 / 5 tiles (Stage B's nested subsets) | the same rule |
| U(m) | m points drawn uniformly from the pool, without replacement | the sample, unweighted |
| **S(m)** | m points stratified by the class the model predicts at the pixel (argmax of the published scores; known without labels). Equal allocation over the classes; a class with fewer pixels is taken whole. | the sample, each point weighted by N_h / m_h (pixels in the stratum / points drawn from it) |
| T(n × p) | p points in each of n tiles: 25 × 40, 50 × 20, 100 × 10, 200 × 5 (1,000 points each; tiles are Stage B's nested subsets) | the sample, each point weighted by the tile's labelled pixels / its points |
| CK(300), CH(300) | the click estimator of `prereg/predict_click_calibration.md`: 300 clicks per class over 20 score strata, isotonic curve, threshold from the rebuilt IoU | CK uses the class's exact pixel count K; CH uses K = N(0), as registered then. Thresholds only. Both use the same clicks. |

- m = 100, 300, 1,000, 3,000, 10,000. **The primary budget is m = 1,000 and the primary design is S.**
- 10 repetitions per sampled arm and draw (30 fits per dataset). Seeds are `[2026, draw, design, sizes, repetition]`.
- For a point arm, the threshold (rung B) and the scale + threshold (rung C) are fitted on the same sample.
- Points are simulated from the existing dense labels.

**Scoring.** Every fitted parameter set is applied to every recorded evaluation tile of its draw, pixel by pixel, by the
segmentor's rule. This is exact, not a sample. Evaluation tiles and calibration tiles are disjoint as recorded (other
scenes on LoveDA and Potsdam, other areas on Vaihingen, other flights on UAVid, other tiles on DLRSD).

**Statistics.**
- The **gain** of an arm is its land-cover (real-class) mIoU minus that of the published setting A, on the same
  evaluation tiles, averaged over the 10 repetitions and then over the 3 draws.
- The **share** of an arm is its rung-C gain divided by D200's rung-C gain.
- Differences between arms carry a 95% scene bootstrap interval (1,000 resamples per draw, paired across arms,
  averaged across draws; scenes as in Stage B: LoveDA's block map, Potsdam images, Vaihingen areas, UAVid flights,
  DLRSD tiles).
- Full mIoU is reported beside every land-cover number, and the per-class table beside the mean.

## 4. The ceiling

The dense fit D200 is the ceiling: a sample of the pool can equal the fit on the whole pool in expectation, not beat
it. Its size is on record (rung C − A, land-cover, mean of the three draws): LoveDA about +2.2, Potsdam +6.3,
Vaihingen +2.5, UAVid +7.7, DLRSD +5.8 (`results/fair/*_SegEarth-OV3.json`). So there is room to recover on every
dataset, and the question is only how many points it takes.

A second ceiling is the one `CLICK_CALIBRATION_RESULTS.md` asks for before any click follow-up: the old estimator with
the exact K (P6). It is scored in the same run. It does not stop the run, because the whole run is short and
CPU-only; it decides only whether thresholds from 300 clicks per class are claimed.

## 5. Gates (a failed gate stops that dataset; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | `point_budget.py selftest` passes on the workstation |
| V0 | each draw reproduces the record's calibration and evaluation digests |
| G-D | the dense fit on all 200 tiles reproduces the recorded thresholds, scale and rung-C thresholds of each draw |
| G-A, G-B, G-C | our A, B and C land-cover on the evaluation tiles equal the record's within 0.005 |
| G-w | the design weights of every S and T sample sum to its pool's pixel count |
| G-ev | every arm counts every labelled pixel of every evaluation tile |

## 6. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **P1** (kill line) | 1,000 stratified points reach the dense fit | share of S(1,000) ≥ 90% on ≥ 4 of 5 |
| P1b (second tier) | some budget up to 10,000 points reaches it | S(m) share ≥ 90% for some m ≤ 10,000, on ≥ 4 of 5 |
| P2 | 1,000 points are not worse than 25 dense tiles | rung C, S(1,000) − D25 ≥ −0.25 on ≥ 4 of 5 |
| P3 (control) | stratifying by the predicted class is what helps | rung C, S(1,000) − U(1,000) > 0 on ≥ 4 of 5 |
| P4 | at 1,000 points, many tiles with few points beat few tiles with many | rung C, T(200 × 5) − T(25 × 40) ≥ +0.25 on ≥ 3 of 5 |
| P5 (safety) | a 1,000-point fit never falls below the published setting | the worst of the 30 fits has rung C − A ≥ 0, on ≥ 4 of 5 |
| P6 (the click file's ceiling) | the old click estimator was limited by K | rung B: CK(300) ≥ 80% of D200's threshold gain on LoveDA **and** UAVid, and CK(300) > CH(300) on both |

**Reported, descriptive only:** the whole curve in m for U and S at both rungs; the smallest m that reaches 90%; the
standard deviation and the worst fit of every arm; D5 and D25; all four allocations; full mIoU; the per-class table at
1,000 points; the interval of D200 − S(1,000); CPU time.

**My expectation, stated so it can be wrong:**
- **P1 fails, 2 or 3 of 5.** It holds on Potsdam and UAVid, where the scale's gain is large and carried by two
  classes. It fails on DLRSD (17 classes: 59 points per class) and on LoveDA (a small gain, so 10% of it is 0.2 mIoU).
  Vaihingen is uncertain.
- **P1b holds** (4 or 5 of 5).
- **P2 holds** on LoveDA and DLRSD by a wide margin, and is close elsewhere, because 25 dense tiles already reach most
  of the dense gain on Potsdam, Vaihingen and UAVid in Stage B. 4 of 5 is a coin flip.
- **P3 holds** narrowly; the gain from stratifying is small.
- **P4 fails**: it holds on LoveDA and DLRSD only.
- **P5 holds.**
- **P6 holds.**

## 7. Branches (fixed now; generated by the scorer)

| outcome | what follows |
|---|---|
| a gate fails | Stop. It is a bug, not a result. |
| P1 ✅ | About 1,000 labelled points fit both parameter sets as well as 200 dense tiles. Next, under its own pre-registration (GPU, after Stage C): learned prompts and a student trained from the same points (step B1). The audit paper may state its prices in points as well as tiles. |
| P1 ⛔, P1b ✅ | Direction B is **closed as a method**: no B1. The measured curve goes into the audit paper as one paragraph on the label unit, with no method claim. |
| P1 ⛔, P1b ⛔ | **Closed.** Up to 10,000 points do not replace the dense tiles; the paper's label unit stays the tile. Reported as a measured negative. |
| P3 ⛔ | No claim about stratification; uniform points are reported beside the stratified ones. P1 is still read on S, the design registered as primary. |
| P4 ⛔ | No claim that spreading a fixed number of points over more tiles matters in this pool. |
| P5 ⛔ | The 1,000-point fit is reported with its worst case, and is not recommended without it. |
| P6 ✅ / ⛔ | Wording only: whether the earlier click failure was K, as its file read it. |

No budget, design, allocation, bar, gate, tile set, seed or fit setting is changed after the run. No second design is
tried if S fails.

## 8. Limits stated now

- **The pool is the record's 200 calibration tiles.** On LoveDA and Potsdam they come from 2 scenes. This step
  therefore tests whether dense labelling *within* those tiles is needed. It does not test spreading labels over more
  scenes than the record has; that needs a different split and its own pre-registration.
- **Points are simulated.** A point takes the dense label at its pixel. A real annotator makes more errors near class
  boundaries, and may not agree with the benchmark's label. No person clicked anything.
- **No claim about annotation time.** A time per click must be measured or taken from a paper we have read; neither
  has been done.
- **Points fall on labelled pixels only.** A point on a no-data pixel would be discarded in practice; the stratum
  sizes N_h count labelled pixels, which a user would have to estimate from the same sample.
- **The stratified design uses the model's own predictions**, so it is specific to the pipeline being calibrated.
- **One pipeline.** SegEarth-OV3 only. ConInfer, where K = N(0) cost most, is not run.
- **UAVid's three draws use the same 200 frames** (the whole training set), so its 30 fits differ by sample only.
- **Thresholds and scales only.** Whether learned prompts or a student can be trained from points is step B1, which
  runs only if P1 holds.
- **Labels still come from the evaluated distribution.** Nothing here changes the finding that calibration does not
  transfer across regions.

## 9. Run (workstation, CPU only)

```bash
cd ~/fable-ovss && mkdir -p ~/logs && nohup bash scripts/run_point_budget.sh > ~/logs/pointbudget.log 2>&1 &
sleep 3; tail -F ~/logs/pointbudget.log
```

- Expected time: about 2 hours (an estimate; the run prints its own times). No GPU. Niced, 8 worker processes, so that
  Stage C is not disturbed.
- It reads the recorded caches under `~/outputs` and writes nothing there. Its outputs go to
  `~/fable_outputs/pointbudget` (about 1 GB), its scorecard to `results/pointbudget/`.
- It uses the `segov3` environment read-only: nothing is installed.
- Resumable: a dataset whose output exists is skipped. The runner commits the results and pushes to `fable/research`.
