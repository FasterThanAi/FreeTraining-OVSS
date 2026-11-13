# Pre-registration: an image-aware combiner trained on other datasets (zero target labels)

Written 13 Nov 2026, before any combiner is trained. Branch `fable/research`. GPU, about half a day (under one day).
Script `scripts/combiner.py`, runner `scripts/run_combiner.sh`, results `results/combiner/`.

## 1. Question

The guide asks for a function or network that combines SAM 3's per-class maps into a better final map, with no
labelled tile of the dataset being mapped. The fixed-rule form of that question is closed (joint-fill ceiling K1 ⛔,
joint query Q1 ⛔). What is left is the reading used by CrossEarth: **the combiner is trained once on other datasets
that have labels, and applied unchanged to a new dataset with no labels there.** Whether the guide accepts this
reading is still open; this run measures whether it works.

**Does a small network that sees the image and SAM 3's score maps, trained on four labelled datasets, improve
published SegEarth-OV3 on the fifth, on most datasets and without clearly hurting any?**

## 2. Closed results that predict failure, and what is different

1. Stage 0, C2 ⛔: a per-pixel probe on score-map features, trained on four datasets, loses on LoveDA (−2.18) and
   DLRSD (−3.22). C1 ⛔: even in-domain it adds +0.05 to +1.92 over per-class thresholds.
2. Cross-dataset student (12 Oct) ⛔: one SegFormer-B2 trained on four datasets and mapped to LoveDA's classes scores
   28.26 against SAM 3's 47.68; fused, the best weight for it was 0.
3. MapCtx phase 1 ⛔: SAM 3 image features at the pixel added +0.10 / +0.02 over scores, in-domain.
4. Stage B, X ⛔: learned prompts transfer one way (Vaihingen → Potsdam +2.37, Potsdam → Vaihingen −1.03).
5. Lever 1 and the price list (S2 ⛔): calibration does not carry across distributions.
6. RSKT-Seg: a trained open-vocabulary segmenter is 13 to 29 points below SAM 3 out of its training set.

Five or more predict failure, so the differences are named:
- Against 2 and 6: the network does **not** predict classes. It answers one question for any class, "given the image
  and SAM 3's score map for this class, where is this class?". It has no class list, so nothing is mapped between
  vocabularies, and it starts from SAM 3's own answer (at initialisation its output is SAM 3's score).
- Against 1 and 3: it is a dense network with spatial context trained end to end on pixels, not a per-pixel probe
  on fixed features.
- Against 5: it may still fail for the same reason. That is what X1 and X2 test.
The in-domain bound is measured first (H0): if the same network trained on the target's own 200 tiles does not
gain, the cross-dataset run is not made.

## 3. Design

- Datasets: LoveDA, Potsdam, Vaihingen, UAVid, DLRSD. SegEarth-OV3 score maps from the recorded caches. Evaluation
  on the record's draw-0 evaluation tiles; references A (published) and C (scale + thresholds on 200 tiles).
- **The combiner.** SegFormer-B2 (ImageNet MiT-B2 start), first layer widened to 5 input channels: the image (3),
  SAM 3's score map of the queried class (1), and the highest score among all other class words (1). One output
  channel. Output logit = network + a · logit(score of the queried class) + b, with a = 1, b = 0 at the start.
  Loss: binary cross-entropy on labelled pixels (target: the pixel has the queried class). No class identity, class
  name or dataset identity is given to it.
- **Training samples.** One dataset per iteration, in turn. A tile at random; with probability 0.5 a class present
  in the tile, otherwise any real class of that dataset (so it also learns "this class is not here"); a 512 crop
  (the whole tile if smaller), rotations by 90° and a flip. Catch-all classes are never queried.
- **Decision on the target (nothing fitted there).** Every real class is queried; the pixel takes the class with
  the highest output; if that output is below 0.5 it goes to the catch-all. The published threshold is not used.
- **Arms.**
  - **X (primary), 2 seeds:** trained on every cached labelled tile of the four other datasets; 4000 iterations,
    batch 8, lr 6e-5 (Stage C's recipe with twice the iterations, fixed now). Result = mean of the two seeds.
  - **N (control), 1 seed:** the same, with the image channels set to zero (score maps only).
  - **W (in-domain bound), 1 seed:** trained on the target's own 200 calibration tiles of draw 0; 2000 iterations.
  - Thresholds 0.1 to 0.9 on the output are also scored, as a diagnostic only (X9).
- Intervals: 95% scene bootstrap, paired. Cost: minutes per model, peak memory, seconds per tile.

## 4. Gates (hard stops)

- Self-test passes on the CPU.
- G-A, G-C: A and C reproduce the record's land-cover mIoU within 0.005, for every scored model.
- G-leak: no tile of the target dataset is in an X or N training pool; W's pool has no evaluated tile.
- G-img: every training and evaluation tile has an image whose size is the cache grid times one whole number.
- G-px: every arm counts every labelled pixel once.
- G-init: with the network's last layer zeroed, the output equals SAM 3's score of the queried class.

## 5. Predictions (land-cover mIoU; X at threshold 0.5)

- **H0 (run first; stop if it fails):** the in-domain bound has room: W − A ≥ +3.0 on ≥ 3 of 5.
- **X1 ⭐ (kill line):** X − A ≥ +1.0 with its interval above 0, on ≥ 3 of 5.
- **X2 ⭐ (safety):** X − A ≥ −1.0 on 5 of 5.
- **X3:** full mIoU, X − A ≥ −0.5 on ≥ 4 of 5.
- **X4:** the image matters: X − N has its interval above 0 on ≥ 3 of 5.
- **X5:** transfer keeps a quarter of the in-domain gain: (X − A) ≥ 0.25 · (W − A) on ≥ 3 of 5.
- **X6:** it beats zero-label self-training on the same tiles (the Z1 record) on ≥ 3 of 5.
- **X7:** it reaches 200 labelled calibration tiles: X − C ≥ 0 on ≥ 2 of 5.
- **X8:** the two seeds agree in sign on 5 of 5.
- **X9:** 0.5 is within 0.5 of the threshold that is best with hindsight, on ≥ 3 of 5.

My expectation, stated so it can be wrong: H0 holds. X1 fails: Potsdam and Vaihingen gain (they are a matched
pair), LoveDA and DLRSD lose. X2 fails. X3 fails. X4 holds. X5 fails. X6 uncertain. X7 fails. X8 holds. X9 fails.

## 6. Branches

- H0 ⛔: stopped; the network does not help even with target labels. Reported.
- X1 ✅, X2 ✅, X4 ✅: a candidate method. Before any claim: read the prior art (mask refinement, CrossEarth and
  other domain-generalised segmentation), a second pipeline, more seeds, and a pair-removed arm (below).
- X1 ✅, X4 ⛔: the gain does not come from the image; reported as a score recalibration and checked against
  Stage 0.
- X1 ✅, X2 ⛔: gains on most, clear loss on some; no method claim without a label-free rule for when to use it
  (none has ever worked here).
- X1 ⛔: closed. No second architecture, input, loss, recipe or threshold is tried on these tiles. With the fixed
  rules closed, target-label-free combination is closed by measurement in both readings.

## 7. Limits

One pipeline; draw-0 evaluation tiles; one seed for N and W. Potsdam and Vaihingen share a class list and a sensor
family, so each is an easy source for the other; X1's three-of-five rule cannot be met by that pair alone, and a
pair-removed arm is owed before any claim. Vaihingen images are infrared-red-green. Source labels are dense masks
of four public benchmarks, about 400 to 2100 tiles each.

## 8. Commands

```
python scripts/combiner.py selftest
nohup bash scripts/run_combiner.sh > ~/logs/combiner.log 2>&1 &
```
