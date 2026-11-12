# Pre-registration: the joint query on the two gap-heavy datasets (LoveDA, UAVid)

Written 12 Nov 2026, before any run. Branch `fable/research`. GPU, under one hour, after Stage D. A **new**
experiment, asked for by the student after the five-dataset ceiling failed its kill line
(`prereg/predict_joint_fill.md`, K1 ⛔: 2 of 5). That result stands; nothing here revises it.

## 1. Question

On LoveDA and UAVid the ceiling found room: filling exactly the right gaps would gain +9.00 and +4.19 land-cover
mIoU. A gap is a pixel whose best class scored below the published threshold. Does a **joint query** (all class
names in one prompt, the guide's M_C) say which gaps to fill, with no labelled tile?

## 2. Closed results that bear on this

Predict failure (three):
- Joint grounding (2 Oct, closed): all class tokens in one SAM 3 pass, read out as per-pixel attention, gave
  +0.32 on Potsdam; the attention carried almost no class identity.
- Cross-model agreement and six label-free threshold routes: closed.
- Stage 0: features of the per-class score maps do not find the right gaps.

What is different, named: (a) the read-out is the joint query's **own segmentation score**, used only as a
class-agnostic "something is here" selector, not as class identity from attention; (b) it is run where the
ceiling is large (LoveDA, UAVid), not on Potsdam where the ceiling is +1.52; (c) the requirement is known in
advance from the ceiling: find half the right gaps while firing on fewer than 22% (LoveDA) / 25% (UAVid) of the
wrong ones. My expectation is that it fails; it is run because it is the direct test of the guide's proposal and
costs under an hour.

## 3. Design

- Published SegEarth-OV3, the record's draw-0 evaluation tiles (LoveDA 1469, UAVid 70). No labelled tile.
- **Joint phrase, primary:** the first prompt word of every real class in config order, joined by ", "
  (LoveDA: "building, road, water, barren, forest, agricultural"; UAVid: "building, road, car, tree, vegetation,
  human"). **Sensitivity, one:** joined by " or ". No other wording.
- The phrase is sent as a single query through the unmodified SegEarth-OV3 pipeline (same windows, both heads,
  presence gate); the segmentor's query list is replaced from our script, no file of the clone is edited.
- The joint map **fires** where its score ≥ the dataset's published threshold. No new threshold.
- Arms: A (published); **fill** (a gap where the joint map fires keeps its best class); **veto** (a kept pixel
  where it is silent goes to the catch-all); **both**; **control** (the threshold lowered for all classes until at
  least as many gap pixels are filled as the joint map filled: same amount, location chosen by score).
- Selector quality: share of right gaps and of wrong gaps on which the joint map fires.
- Intervals: 95% scene bootstrap, paired (LoveDA 172 scenes; UAVid 7, so its interval is wide). Cost logged.

## 4. Gates (hard stops)

- G-word: the single word `road` through the same single-query path reproduces the cached `road` score map on 20
  tiles (mean absolute difference ≤ 1e-3, max ≤ 3e-2; the tolerances are those the joint-grounding run measured
  for GPU noise against a float16 cache).
- G-A: A equals the record within 0.005. G-shape: joint map and labels share the grid. G-cls: class count.
- Self-test: a joint map that fires everywhere makes fill equal to threshold 0 and veto equal to A.

## 5. Predictions (land-cover mIoU, primary phrase; "both" = both datasets)

- **Q1 ⭐ (kill line):** fill − A ≥ +1.0 with its interval above 0, on both.
- **Q2:** fill − control > 0 with its interval above 0, on both (the location matters, not the amount).
- **Q3:** the joint map fires on ≥ 50% of the right gaps and on fewer wrong gaps than the break-even share
  (22% / 25%), on both.
- **Q4:** fill does not lower full mIoU by more than 0.5, on both.
- **Q5:** veto − A ≤ 0, on both.
- **Q6:** the " or " phrase changes fill − A by less than 0.5, on both.

Expectation: Q1 fails; Q2 uncertain; Q3 fails; Q4 uncertain (LoveDA's catch-all is a scored class); Q5 holds;
Q6 uncertain.

## 6. Branches

- Q1 ✅ Q2 ✅: a zero-label rule for gap-heavy datasets. Next: prior-art search and a second pipeline before any
  claim. It is not a rule for all datasets (ceiling K1).
- Q1 ✅ Q2 ⛔: a threshold effect, reported as such.
- Q1 ⛔: closed. No other wording, rule or threshold is tried on these tiles.

## 7. Limits

Two datasets chosen after seeing the ceiling (stated); one pipeline; one draw's evaluation tiles; a joint prompt
is outside SAM 3's one-concept design.

## 8. Commands

```
python scripts/joint_query.py selftest
nohup bash scripts/run_joint_query.sh > ~/logs/joint_query.log 2>&1 &
```
