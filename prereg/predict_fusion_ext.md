# Pre-registration: fusion extension (a CLIP pipeline; classes never labelled; maps for the paper)

Written 14 Nov 2026, before any student of this run is trained. Branch `fable/research`. GPU, about 13 hours (under
one day). Script `scripts/fusion_ext.py`, runner `scripts/run_fusion_ext.sh`, results `results/fusion_ext/`.

## 1. Why

The equal-label paper (`paper_equal/`) says that from 25 labelled tiles a small network fused with frozen SAM 3 beats
per-class tuning on five datasets. Three things are owed before that sentence can stand in a paper:

1. **One foundation model.** Every fused result is on SegEarth-OV3. A reviewer will ask whether it is a property of
   SAM 3. Part **K** repeats the 25-tile comparison on SegEarth-OV, a CLIP pipeline, on the same tiles.
2. **Open vocabulary.** The small network has a fixed class list. If fusion erases classes that were never labelled,
   the fused model is not open-vocabulary. Part **U** measures this and tests one rule that should prevent it.
3. **A qualitative figure.** Stage C stored no prediction maps. Part K stores them for draw 0.

Not part of this pre-registration, because it is a recomputation of recorded arms with no new prediction: mIoU over
all classes for Stage C's arms (`fusion_ext.py fullmiou`, CPU, from Stage C's stored per-tile confusions; gate:
land-cover equals `stagec.json` exactly). It was run on 14 Nov and is in `results/promptc/full_miou.json`.

## 2. Closed results that bear on this

Predict failure of K:
- ConInfer on LoveDA: the per-class scale gains −0.10; what works on SAM 3 does not always carry to a CLIP pipeline.
- Stage C, DLRSD at 200 tiles: the fused fit cannot choose "network alone" when that is better. On a weak pipeline
  the network is relatively stronger, so fused CLIP may sit below the network alone (K4).

Predict failure of U:
- Stage B, unseen unit: improving the labelled classes moves the unlabelled ones by about ±1 IoU through
  competition at the argmax, in both directions.
- Specialist panel: a model's "no" for a class it does not know is wrong; the plain fused rule gives an unlabelled
  class a near-zero student probability, which is such a "no".

Fewer than two closed results predict K1's failure. For U, the named difference is the neutral rule of section 3.

## 3. Design

Common: Stage B and C's draws (0, 1, 2), nested calibration subsets and 300 evaluation tiles per draw (UAVid 70);
SegFormer-B2 students with Stage C's recipe, imported unchanged; the fusion fit of Stage C (`fit_fusion`: alpha from
{0, 0.25, 0.5, 1, 2, 4}, scales and thresholds refitted for each, on 10,000 pixels per calibration tile with the
same seed, cross-fitted halves; at test time the two half-students are averaged). No SAM 3 forward pass: both
pipelines are read from the recorded score caches.

**Part K (25 tiles).** The two half-students of Stage C are retrained from the same seeds and tiles (their weights
were not kept).
- S_FS: the fused rule on SegEarth-OV3 scores, as in Stage C (gate G-rep).
- K_A: SegEarth-OV at its published threshold. K_C: scales and thresholds fitted on the same calibration pixels
  (the alpha = 0 option of the same fit). K_FS: the fused rule with the fitted alpha.
- The network alone (SS) and tuned SAM 3 (P_C) are Stage C's recorded arms on the same tiles.
- Draw-0 maps (zero-label, tuned, fused SAM 3, ground truth) are stored for every evaluation tile. The paper's
  qualitative figure shows, per dataset, the tile at the median of the per-tile change in pixel accuracy (fused
  minus tuned), and the tile at the 10th percentile (a failure case). No tile is picked by eye.

**Part U (200 tiles, Stage B's unseen unit).** A fixed third of the real classes is never labelled (every third
real class from the second: LoveDA road, forest; Potsdam and Vaihingen building, car; UAVid road, vegetation; DLRSD
bare soil, chaparral, field, pavement, ship, water).
- Students: the two halves, trained with the unlabelled classes' pixels set to "ignore".
- The fit never sees the unlabelled classes: their ground-truth pixels are dropped and their score columns are set
  to zero, so they are neither labels nor competitors. Afterwards they return with scale 1 and the published
  threshold.
- **R_U (reference):** the alpha = 0 option (scales and thresholds on the labelled classes only).
- **U_keep (primary rule, fixed now):** the fused rule, with the student's log-probability for an unlabelled class
  replaced by its largest labelled-class log-probability at that pixel. The student then neither favours nor
  penalises an unlabelled class; that class competes with SAM 3's score alone against the student's favourite.
- **U_naive:** the fused rule with the student's own probability for the unlabelled classes.

Intervals: 95% scene bootstrap, paired, averaged over draws (Stage B's `diff_ci`). Cost: minutes per student, peak
memory, seconds per tile.

## 4. Gates (hard stops)

- CPU self-test passes (`FUSION-EXT-SELFTEST PASS`).
- G-sub: calibration and evaluation tiles equal Stage B's, and are the same for both pipelines.
- G-grid: the two pipelines' caches hold identical ground truth on every tile used.
- G-A: published SAM 3 reproduces Stage B's per-tile confusions exactly.
- G-pix: the per-pixel fused decision equals the histogram path used for scoring.
- G-rep: with the retrained students, fused SAM 3 is within 1.0 land-cover of Stage C's record, per dataset and
  draw. (Stage B measured training randomness of about ±0.5.)
- G-gt: student outputs are on the cache grid.

## 5. Predictions

Land-cover mIoU unless marked.

- **K1 ⭐ (kill line):** on the CLIP pipeline, K_FS − K_C ≥ +1.0 with its interval above 0, on ≥ 4 of 5.
- **K2:** the gain is larger on the weaker pipeline: (K_FS − K_C) > (S_FS − P_C), on ≥ 4 of 5.
- **K3:** the foundation model still matters: S_FS − K_FS > 0 with its interval above 0, on ≥ 4 of 5.
- **K4:** fused CLIP is not clearly below the network alone: K_FS − SS ≥ −1.0, on ≥ 4 of 5.
- **K5:** full mIoU agrees: K_FS − K_C > 0 over all classes with its interval above 0, on ≥ 4 of 5.
- **U1 ⭐ (kill line):** unlabelled classes survive: U_keep − R_U ≥ −1.0 IoU on the unlabelled classes, on ≥ 4 of 5.
- **U2:** the plain rule loses them: U_naive − R_U ≤ −5.0 on the unlabelled classes, on ≥ 4 of 5.
- **U3:** the labelled classes still gain: U_keep − R_U ≥ +2.0 with its interval above 0, on ≥ 4 of 5.
- **U4:** land-cover mIoU over all real classes rises: U_keep − R_U > 0 with its interval above 0, on ≥ 4 of 5.

My expectation, stated so it can be wrong: K1 holds, K2 holds, K3 holds, K4 fails (on LoveDA and DLRSD the network
alone will lead by more than 1), K5 holds. U1 holds narrowly (some unlabelled classes will lose pixels to improved
neighbours), U2 holds, U3 holds, U4 holds.

## 6. Branches

- K1 ✅: the paper reports both pipelines. K1 ⛔: the paper states that its 25-tile result is for SAM 3 only. No
  other CLIP pipeline, weight grid or student is tried on these tiles.
- U1 ✅: the paper lifts its restriction to labelled classes, for the neutral rule. U1 ⛔: the restriction stays and
  the loss is reported. No second rule is tried on these tiles.
- G-rep fails: the run stops; the students are not Stage C's and nothing is claimed from them.

## 7. Limits

One CLIP pipeline; 25 tiles for K and 200 for U only; the unseen classes are chosen by position, not difficulty;
one student seed per half; K_C is fitted on the sampled calibration pixels, where Stage B's tuned arm for SAM 3
used every pixel of the tiles.

## 8. Commands

```
python scripts/fusion_ext.py selftest
nohup bash scripts/run_fusion_ext.sh > ~/logs/fusion_ext.log 2>&1 &
```

## Amendment A1 (14 Nov 2026, 01:15; before any tile of this run was scored)

The run stopped at its first scoring step, before any score: `airplane63.npz has no logits`. Cause: the recorded
SegEarth-OV (CLIP) caches hold full score maps only for Potsdam; for LoveDA, Vaihingen, UAVid and DLRSD the record
kept per-tile histograms, which the fusion rule cannot use. My check before the run compared tile lists and grids,
not the cache contents. Section 3's sentence "both pipelines are read from the recorded score caches" is therefore
false for part K on four datasets.

Changes, fixed now:
- **Order.** Part U (which needs only SAM 3's caches) runs first. Part K runs after its inputs exist.
- **Part K inputs.** SegEarth-OV score maps are regenerated, with the recorded configuration, for exactly the tiles
  part K uses (the 25 calibration and 300 evaluation tiles of each draw). **New gate G-clip:** on every regenerated
  tile, the histogram computed from the new score map equals the recorded histogram of that tile exactly; if it
  does not on a dataset, that dataset is dropped from part K and reported as dropped.
- **K's rule of counts** is unchanged (4 of 5). A dropped dataset counts as not passed.
- Nothing else changes: predictions, bars, gates, students, fit and branches are as written above.

## Amendment A2 (14 Nov 2026, 13:55; before any part-K score)

G-clip as written in A1 ("equals the recorded histogram exactly") stopped part K on its first calibration tile
(DLRSD `airplane63`). Measured on 40 random tiles per regenerated cache, before any part-K score existed:

| cache | tiles exactly equal | labelled pixels that change score bin | pixels whose predicted class changes | eval.py mIoU, new / record |
|---|---|---|---|---|
| Vaihingen val, Vaihingen train, UAVid val | 40 of 40 | 0 | 0 | 29.13 / 29.13, 27.55 / 27.55, 35.40 / 35.40 |
| DLRSD | 1 of 40 | 0.044% (largest tile 0.092%) | 0 | 30.77 / 30.77 |
| LoveDA | 1 of 40 | 0.007% (largest 0.015%) | 0.0001% | 36.92 / 36.92 |
| UAVid train | 0 of 40 | 0.031% (largest 0.053%) | 0.0002% | 35.96 / 35.96 |

The pipeline reproduces the record; the differences are float rounding at score-bin edges (GPU non-determinism).
An exact gate was stricter than the hardware allows, and I had not checked that before writing it. Applied
literally it would drop three datasets and fail K1 for a reason unrelated to its question.

**Changed, fixed now:** G-clip passes a tile if at most **0.25%** of its labelled pixels change score bin (about
three times the largest value measured), and a dataset only if its regenerated cache's eval.py mIoU equals the
record to two decimals. The largest and mean shares are reported per dataset. A dataset that fails is dropped and
counts as not passed (A1). Nothing else changes.

The runner's "drop the dataset" branch did not fire on the first stop because the gate message went to stderr
only; fixed.
