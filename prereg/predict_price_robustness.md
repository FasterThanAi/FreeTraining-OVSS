# Pre-registration: how robust are the prices? (intervals, grid, equal budget, threshold firing, units)

**Written 1 Nov 2026, before any number below is computed.** Committed first. Prompted by two external reviews
(ChatGPT, Gemini) and our own review of `paper_audit/`. Extends `predict_label_value.md`, `predict_label_value_v2.md`
and `predict_price_list.md`; their scores stand as scored and nothing in them is re-scored.

## 1. What is added (no new inference; recorded caches only)

For every cell of `results/label_value/*.json` (21 positive steps, 8 non-positive, 5 controls, 5 lineages) and every
priced item of `results/price_list/` (P-ctx, V-ctx, U-word), with the SAME fits, draws, subsets and grid:

1. **Scene-bootstrap interval.** Resample each draw's evaluation SCENES with replacement (B = 400; the same resample
   for every method, so comparisons are paired), recompute the older method's mean curve and the newer method's
   published-setting score, and re-read LEV. Scene units are those of the resolvability study: LoveDA id blocks of
   100, Potsdam source image, Vaihingen area, UAVid flight, DLRSD image. 95% interval = 2.5th–97.5th percentile.
   ⚠️ This is evaluation (benchmark) uncertainty given the three recorded calibration draws; the spread over draws is
   reported beside it (`lev_per_draw`, already recorded).
2. **Grid bracket.** The two grid points between which LEV is interpolated: the price can be no lower than the lower
   point and no higher than the upper one, whatever the interpolation rule.
3. **Equal-budget gap.** newer(n) − older(n) with BOTH methods calibrated on the same n tiles, at every grid n, with
   the same bootstrap. The price is one-sided (only the older method gets labels); this is the other side.
   ⚠️ Known in principle before this run: the n = 0 and n = 200 values are the recorded fair-eval A_land and B_land
   of each method, and the CLIP ranking survives equal calibration (Kendall +0.81 to +1.00). They were not
   tabulated per step before this file.
4. **Does the published threshold fire?** For every method, the fraction of evaluation pixels its published τ sends
   to the catch-all that the argmax had given a real class.
5. **Units.** Mean labelled pixels per calibration tile, and ground area where the GSD is fixed (LoveDA 0.3 m,
   Potsdam 0.05 m, Vaihingen 0.09 m, DLRSD 0.3 m; UAVid is oblique video and gets pixels only).

## 2. Gates
- **R0** with the identity resample, every curve and every LEV equals the recorded value exactly (|Δ| ≤ 1e-9 on
  curves). The V0–V2 and G1–G3 gates of the original runs are re-checked by the same code path.

## 3. Predictions
- **B1 ⭐** the 97.5th percentile of the pooled median LEV (over the 21 positive steps, five datasets) is ≤ 50 tiles.
- **B2** the median, over the 16 steps priced ≤ 200, of the UPPER grid bracket is ≤ 25 tiles.
- **B3 ⭐** at n = 200, the newer method is still ahead (equal-budget gap > 0 with its 95% interval above 0) on at
  least half of the 21 positive steps: most cheap steps are real, they are just small.
- **B4** each of the three free choices has its 2.5th-percentile price > 200 tiles.
- **B5** on Vaihingen and Potsdam (6 classes, published τ = 0.1), every CLIP-family method's published threshold
  fires on < 1% of evaluation pixels.

## 4. Branches
| outcome | written |
|---|---|
| B1 and B3 hold | headline unchanged; every price printed with its interval and the equal-budget gap beside it |
| B1 fails | the median is stated with its interval and the word "handful" is dropped from title and text |
| B3 fails | the paper says plainly that most cheap steps do not survive equal calibration, and the price is reframed as the size of the step, not its reality |
| B4 fails for an item | that item is reported with its interval as "about 200 or more", not "> 200" |
| B5 holds | the Vaihingen/Potsdam CLIP prices are marked: there the published threshold is inert, so lever 1 starts from an un-thresholded argmax |

## 5. Not added
- A denser n-grid (the bracket bounds any interpolation choice).
- Annotation hours (no data exist; pixels and area are reported instead).
- Lever 2 prices (still upper bounds by lever 1 only).

## 6. Amendments
(none)
