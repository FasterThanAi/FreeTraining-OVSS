# Pre-registration: where fine-tuned SAM 3's pixels come from (descriptive)

Written 24 Nov 2026, before any run. Requested by the user on 24 Nov ("add both in queue": the 25-tile reload and the
5-tile retrain). Follows `prereg/predict_sam3_finetune.md` (P1, P2; `results/sam3ft/SCORECARD.md`).
Script `scripts/sam3ft_pixels.py`; runner `scripts/run_sam3ft_pixels.sh`; results `results/sam3ft/` (`*_pixels*`).

## 1. Why

The user asked how many pixels the published SegEarth-OV3 discards (sends to the catch-all) that fine-tuning
recovers, and how many of those are correct. The phases saved one confusion matrix per tile and model, which gives
each model's totals but not which pixel moved where. From the totals (5 tiles, three draws pooled, computed 24 Nov
from `F_*_n5.npz` and Stage B's `pub_*.npz`, descriptive):
- discarded land-cover pixels, published → FT: LoveDA 30.38 → 29.97%, Potsdam 5.21 → 4.25%, Vaihingen 7.63 → 4.78%,
  UAVid 6.80 → 7.25%, DLRSD 5.00 → 11.58%;
- wrong-class land-cover pixels: 9.16 → 9.12%, 15.75 → 12.83%, 10.99 → 9.90%, 13.08 → 6.06%, 34.69 → 25.30%.
Net counts mix opposite moves (a "precision of the extra pixels" from them came out above 100% on Potsdam), so they
cannot say what fine-tuning fixes. The paper's account of fine-tuning (does it recover abstentions, or correct
wrong classes?) and DECISIONS B3 (abstention mixes with recognition) need the per-pixel answer.

**Why not the other way:**
- *Keep the totals only*: they cannot separate recovered from reassigned pixels (above).
- *Save prediction maps*: 300 tiles × 30 units of maps is more disk than is free (5.6 GB). A transition count
  T[true class, published decision, fine-tuned decision] per tile holds the full answer for labelled pixels in
  nc × ncp × ncp numbers (343 on LoveDA).
- *25 tiles from the saved weights, not a retrain*: the weights exist (`W_*_n25.pt`, bf16); reloading reproduces the
  recorded model within G-W, the ensemble control's tolerance, at a fraction of the cost.
- *5 tiles retrained*: the 5-tile weights were not kept, and the user's table is at 5 tiles. A same-seed retrain is
  a second model (GPU training is not bit-reproducible); its distance to the record is reported (G-rerun). It also
  gives the first same-seed rerun spread of FT (DECISIONS B7, open item 2; not a seed spread).
- *200 tiles*: not asked; 1000 steps × 15 units (~10 GPU-hours) for a retrain.
- *Published SegEarth-OV3 at its published threshold (P_A) as the reference*: the user's question is base vs
  fine-tuned. Its decisions come from the recorded cache scores and must equal P_A exactly (G-pub).

**Closed results that bear on it:** T10 G-off (`results/label_curve/T10_GATE.md`): same-seed GPU retrains drift
(final fits differ on 3 of 3), which is why G-rerun is reported, not a stop. Nothing predicts the transition shares.

## 2. Design

- Datasets LoveDA, Potsdam, Vaihingen, UAVid, DLRSD; recorded draws 0-2; EV300 tiles (UAVid: 70 frames); labelled
  pixels only (gt > 0).
- **n25**: phase P1's weights reloaded (`sam3ft_ens.load_weights`), at the recorded τ (`F_*_n25.npz` meta).
- **n5**: phase P2's unit retrained: same 5 tiles (`cal_subset`), same tile order and seed (`sb_seed(d, 'n5')`), same
  recipe and steps (250), τ refitted on the same 5 tiles (Stage B's fit).
- Per pixel: published decision (cache scores, published τ) and fine-tuned decision (`G.exact` scores, FT τ), both
  by the segmentor's rule (float16 scores, argmax, binned confidence ≥ τ, else catch-all / DLRSD's sink).
- Outcomes of a land-cover pixel: correct, wrong class, discarded. Catch-all pixels: discarded or given a class.

## 3. Gates (hard stops unless marked)

- **G-init / G-restore**: as P1 (published weights reproduce the cache; restored bit for bit after each unit).
- **G-sub**: calibration tiles equal the recorded unit's; evaluation tiles equal the unit's and Stage B's.
- **G-pub**: on every tile, the per-pixel published decisions summed equal the recorded P_A matrix exactly. (Checked
  on CPU before the run: 12 tiles of draw 1 on each of the 5 datasets, exact.)
- **G-px**: on every tile, the per-pixel fine-tuned decisions summed equal `conf_of(hist_of(L), τ)` exactly.
- **G-W** (n25): reloaded FT land-cover mIoU within 0.30 of the recorded FT, per draw.
- **G-loss** (n5): the rerun's loss falls.
- **G-rerun** (n5, *reported, not a stop*): rerun FT vs recorded FT, per draw, with both τ vectors.
- **G-gt**: score and label grids align, and the cache's labels equal the scored labels.
- Budget stop at 12 h (ASK_USER).

## 4. Predictions (descriptive; three draws pooled; no intervals)

| id | prediction | why expected |
|---|---|---|
| X1 ⭐ | at 5 tiles, most of FT's newly correct land-cover pixels were given a **wrong class** by the published model, not discarded: wrong→correct > discarded→correct on ≥ 3 of 5 | the totals above: the wrong-class share falls more than the discarded share on 4 of 5 (partly seen, so a weak test) |
| X2 | the same at 25 tiles | no totals computed at 25 before writing this |
| X3 | at 5 tiles, FT labels correctly fewer than half of the land-cover pixels the published model discarded, on ≥ 3 of 5 | the discarded share barely moves on LoveDA and rises on UAVid and DLRSD; a guess |

Reported for every cell: the 3 × 3 table (published outcome × FT outcome), the four terms of the change in correct
pixels (discarded→correct, wrong→correct, correct→wrong, correct→discarded), catch-all pixels newly given a class,
per-draw shares, and the rerun's distance to the record.

## 5. Use

- The paper's fine-tuning paragraph says what fine-tuning changes (abstention vs class confusions), from the
  scorecard, with the LoveDA catch-all effect (full mIoU −1.00 at 5 tiles) explained by the catch-all row.
- G-rerun becomes the same-seed spread of FT in DECISIONS B7.

## 6. Cost

n25: 15 units × 300 scored tiles (~0.7-1.3 s) ≈ 1.3 h. n5: 15 × (250 steps at 1.3-3.1 s + 305 passes) ≈ 2.7-4.5 h.
About 4-6 GPU-hours, after the region run.

## 7. Limits stated now

- n5 describes a same-seed retrain, not the recorded model; n25 the recorded weights rounded to bf16.
- Labelled pixels only; one draw-pooled point estimate per cell, no intervals.

No gate, rule or prediction is changed after the run. A failed prediction is reported as failed.
