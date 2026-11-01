# ConInfer at its published batch, and LoveDA priced with train-split labels — scored 1 Nov 2026

`prereg/predict_coninfer_b50_loveda_trainsplit.md` (`41f891e`, before either run), runner
`scripts/run_b50_trainsplit.sh`, scorer `scripts/b50_trainsplit_score.py`, results `41d7150`
(`results/fair_b50/`, `results/loveda_trainsplit/loveda.json`, `results/b50_trainsplit/SCORECARD.md`).
Both answer points from the external reviews (Gemini: batch 50; Gemini and ChatGPT: in-split calibration).

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| A0 / A1 | rule check; batch-50 draws = the batch-8 record's draws | both ✅, no OOM fallback needed | ✅ |
| C1 | LoveDA mIoU at batch 50 ≥ 38.16 | **39.79** (published 39.33) | ✅ |
| C2 ⭐ | equal calibration (rung C, land): ConInfer-b50 − SegEarth-OV ≤ +0.3 on both | LoveDA **+0.13**, Potsdam **+1.60** | ⛔ |
| C3 | published-setting full mIoU moves ≥ 0.5 on one dataset | LoveDA **+2.80**, Potsdam **+3.19** | ✅ |
| T0 / V2 | every evaluation cache reproduces its record; identical labels | all 0.00 | ✅ |
| T1 ⭐ | median reachable LoveDA price rises with train-split labels | **5.1** vs in-split 4.1 | ✅ |
| T2 | ≥ 3 of 5 positive steps still ≤ 200 train tiles | **5 of 5** | ✅ |
| T3 | backbone control stays > 200 | > 200 | ✅ |

**Branches: C1 ✅ → the reproduction gap was the batch. C2 ⛔ → the challenger claim is restated for ConInfer at its
published batch. T1 ✅ T2 ✅ → prices are dearer with out-of-split labels but small steps stay cheap.**

## Part A — ConInfer at batch 50

| | full mIoU, batch 8 | **batch 50** | published | land A / C, b8 | land A / C, b50 |
|---|---|---|---|---|---|
| LoveDA | 36.99 | **39.79** | 39.33 | 39.11 / 41.09 | 41.74 / 44.60 |
| Potsdam | 47.32 | **50.52** | 49.99 | 53.33 / 57.33 | 56.08 / 60.71 |

ConInfer − SegEarth-OV on the same three draws (land cover; full mIoU in brackets):

| | at A, b8 | at A, b50 | at C, b8 | **at C, b50** | per draw at C, b50 |
|---|---|---|---|---|---|
| LoveDA | +0.94 | +3.57 | −3.38 | **+0.13** (full +0.53) | +0.09, +0.18, +0.13 |
| Potsdam | −0.05 | +2.70 | −1.79 | **+1.60** (full +3.17) | +1.16, +2.39, +1.24 |

Per class at C, b50 − SegEarth-OV, mean of draws: Potsdam impervious +3.18, building +2.32, low vegetation +3.64,
**tree −2.31**, car +1.15, `clutter` +11.00; LoveDA building +7.03, water +5.19, barren +2.66, **road −8.22**,
**forest −4.84**, agricultural −1.01, `background` +2.92.

1. ⭐ **The 2.34-point LoveDA reproduction gap was the batch.** Run as published (50 tiles per GMM fit), ConInfer
   reproduces, slightly above, its published LoveDA and Potsdam numbers. Every earlier ConInfer number in the
   project was at batch 8.
2. ⭐ **The batch size alone is worth +2.8 / +3.2 mIoU**, more than most published method steps (Table II), and it is
   a dataloader setting. ConInfer's paper states it ("after processing every 50 images, we apply the iterative
   correction procedure"), so it is a documented part of the method, not hidden; what is unreported is that the
   score depends on it this much, and which 50 tiles share a fit (the dataloader's order).
3. ⛔ **C2 fails on Potsdam: at its published batch ConInfer keeps a land-cover lead of +1.60 after equal
   calibration**, on all three draws (+1.16 to +2.39), about 59% of its +2.70 lead at the published setting. On
   LoveDA the lead is absorbed (+3.57 → +0.13). So "no challenger keeps a land-cover lead" was a batch-8 statement.
   Whether +1.60 is a *resolved* lead (scene interval above 0, the wave-2 rule) is amendment A1, pending.
4. ConInfer still loses `tree` on Potsdam and `road`/`forest` on LoveDA after calibration; its Potsdam full-mIoU lead
   (+3.17) is a third `clutter` (+11.00 IoU on the catch-all).

## Part B — LoveDA priced with calibration from the train split

| step | LEV in-split | **LEV train** | per draw (train) |
|---|---|---|---|
| MaskCLIP → SCLIP | 8 | **11** | 10, 11, 14 |
| SCLIP → GEM | 4 | **5** | 7, 6, 4 |
| GEM → ClearCLIP | < 1 | **< 1** | |
| NACLIP → SegEarth-OV | 17 | **24** | 21, 28, 31 |
| SegEarth-OV → ConInfer *(batch 8)* | 2 | **3** | 4, 3, 3 |
| control SegEarth-OV → SegEarth-OV3 | > 200 | **> 200** | |
| lineage MaskCLIP → SegEarth-OV | > 200 | **> 200** | |

Evaluation here is all 1669 val tiles (no tile excluded for calibration); in-split prices are on the recorded
draws' evaluation tiles. ProC-SAM3 was not cached (its step is not positive).

1. ⭐ **Labels from another split cost a little more and nothing changes in kind**: every positive step is 1–7
   tiles dearer (median 4 → 5), every reachable step stays reachable, and the backbone stays > 200.
2. The train split is not a domain shift for these pipelines here: SegEarth-OV3's train discard is 14.54%, exactly
   WEEK3 §9b's figure, against 29.68% on val, yet the prices barely move. (§9b's −0.12 was a single fit at the
   published τ level for SAM 3; this is the price of a whole curve.)
3. ⚠️ Lever 1 only and LoveDA only; Potsdam and DLRSD have no separate labelled split in our data.

## What changes in the paper
- ConInfer rows report batch 50 beside batch 8; the reproduction gap is explained; the batch effect (+2.8 / +3.2)
  joins the batch section as a priced choice.
- The challenger claim becomes: three of four 2026 challenger pairs keep no land-cover lead under equal calibration;
  ConInfer at its published batch keeps +1.60 on Potsdam (scene interval: amendment A1).
- Table II's LoveDA rows gain the train-split price; the in-split caveat in Limitations is replaced by the measurement.
- The SegEarth-OV → ConInfer step must be re-priced at batch 50 (A1): its gap at A is now +3.57 (LoveDA) and +2.70
  (Potsdam, where at batch 8 it was not a positive step).

## Amendment A1 — scene intervals and prices at batch 50 (scored 1 Nov, `f469406`)

| | A (published) | C (both levers) | scene interval at C | scenes |
|---|---|---|---|---|
| LoveDA ConInfer-b50 − SegEarth-OV | +3.65 [+1.79, +5.50] | **+0.13** | [−1.33, +1.59] | 17 |
| Potsdam ConInfer-b50 − SegEarth-OV | +2.74 [+0.73, +4.75] | **+1.60** | ⛔ **[−0.28, +3.47]** | 14 |
| LoveDA batch 50 − batch 8 | +2.71 [+1.98, +3.44] | +3.51 [+2.68, +4.34] | | 17 |
| Potsdam batch 50 − batch 8 | +2.85 [+1.99, +3.71] | +3.38 [+2.37, +4.40] | | 14 |

1. ⭐ **The Potsdam lead is in every draw but NOT resolved at the scene unit** ([−0.28, +3.47], 14 source images): by
   the wave-2 rule applied to every pair, no 2026 challenger keeps a resolved land-cover lead. C2 still failed as
   written (point estimate +1.60 > +0.3). It is the one candidate a larger benchmark could confirm.
2. ⭐ **The batch effect is resolved on both datasets** (+2.7 to +3.5, every interval above zero).
3. **Prices at batch 50:** LoveDA SegEarth-OV → ConInfer **10** tiles [5, > 200] (was 2 at batch 8); Potsdam's
   step is now positive (+2.70) and costs **74** [9, > 200] (draws 25, > 200, 10). Equal budget (lever 1, n = 200):
   LoveDA **+1.61** [+0.78, +2.49], Potsdam **+2.18** [+1.20, +3.07]. ⭐ The batch-8 reversal (−1.71) is gone.
4. **Pooled headline with ConInfer at its published batch: 17 of 22 positive steps ≤ 200 tiles, median 5**
   (batch 8: 16 of 21, median 4); same-split median 17; 19 of 22 ahead at equal budget, none reverses.
   Table II and Fig. 1 now price ConInfer at batch 50 (`make_price_macros.py`, `fig_price_list.py`).
