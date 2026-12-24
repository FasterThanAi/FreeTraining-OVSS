# Pre-registration: the price list — unreported choices priced in labelled tiles

**Written 31 Oct 2026, before the script exists and before any number below is computed.** Committed first.
Extends `prereg/predict_label_value.md` (scored: published method steps cost a median of 12 labelled tiles) to the
choices nobody reports. Same quantity, same fit, same draws.

## 1. The question

`LABEL_VALUE_RESULTS.md` priced published method steps in labelled calibration tiles. This prices three label-free
choices made around SAM 3 (SegEarth-OV3) on the same axis:

| item | dataset | base (published) | the free choice | recorded on all tiles |
|---|---|---|---|---|
| **P-ctx** | Potsdam | each 512² tile alone | the tile inside its real 1024² orthophoto window, only the tile scored | full mIoU 57.87 → 62.07 |
| **V-ctx** | Vaihingen | each tile alone | the same | 60.75 → 63.54 |
| **U-word** | UAVid | prompt `vegetation` | prompt `low vegetation` (one line, same arity) | 56.86 → 60.39 |

**PRICE(item)** = the smallest number of labelled calibration tiles *n* such that SegEarth-OV3 at the base setting,
with its per-class threshold fitted on *n* tiles (lever 1), reaches the free choice's land-cover mIoU at the published
threshold, on the same evaluation tiles. Read exactly as LEV: 0 if already there, > 200 if the fair-eval budget does
not get there, log-linear in between.

## 2. What is measured

- **Base curve:** SegEarth-OV3's recorded fair-eval cache and draws (Potsdam: same cache, group split; Vaihingen and
  UAVid: calibration from the recorded train cache, evaluation on all val tiles). n = 0, 5, 10, 25, 50, 100, 200,
  20 random subsets per n of each draw's 200 calibration tiles, 3 draws. Lever 1 only, as in LEV.
- **Target:** the free choice's cache, at the published threshold, on each draw's evaluation tiles (matched by tile
  name), on the same grid; mean of the three draws.
  - Potsdam: `~/outputs/potsdam_ctx_full/cache`; Vaihingen: `~/outputs/vaihingen_ctx_full/cache`;
    UAVid: `~/outputs/uavid_val_lowveg/cache`. A target cache that is absent is reported absent.
- The free choice gets **no labels at all**; the base curve gets up to 200.

### Gates
- **G1** the base curve reproduces the recorded A_land (n = 0) and B_land (n = 200) of every draw within 0.05, and the
  draws reproduce their recorded digests.
- **G2** every evaluation tile of the target cache has exactly the same per-class labelled pixel counts as the base
  cache on the evaluation grid (the context window's labelled pixels are the tile's own pixels). One differing tile is
  fatal.
- **G3** the target cache's all-tile full mIoU at the published threshold is within 0.2 of its recorded value above
  (the grid subsamples pixels, so not exact).

## 3. Predictions

- **Q1 ⭐** PRICE(P-ctx) > 200 tiles.
- **Q2** PRICE(V-ctx) > 200 tiles.
- **Q3** PRICE(U-word) > 200 tiles.
- **Q4** every priced item costs more than the most expensive positive published method step measured so far that
  is ≤ 200 (Potsdam GEM → ClearCLIP, 116 tiles).

## 4. Branches

| outcome | what is written |
|---|---|
| Q1–Q3 hold | headline: "a published method step is worth a median of 12 labelled tiles; giving the model its real neighbourhood, or fixing one word, is worth more than 200" |
| one or two hold | reported item by item; the headline names only the items that hold |
| none holds | the free choices are worth less than the fair-eval budget; reported as such, no headline |

## 5. Not claimed
- Lever 2 (both levers would raise the base curve and lower every price).
- That context or the word is available for every benchmark: context needs the source orthophoto; the word fix was
  found by us on UAVid and fails on Potsdam (−2.71, `VOCABULARY_RESULTS.md`).

## 6. Amendments

**A1 (1 Nov 2026, after P-ctx and U-word were scored and V-ctx stopped at G2; before any V-ctx price was
computed).** V-ctx failed G2 on 34 of 398 evaluation tiles. Cause, read from `context_pad.py` `window()`: near an
image edge the 1024 window is shifted to stay inside the orthophoto, so the tile can sit at an ODD pixel offset
inside it, and the stride-2 context cache then samples the tile on the other pixel phase. (Potsdam images are 6000
px, so every offset is even there and G2 passed exactly.) Not a label difference. Change, V-ctx only:
- for each tile that fails the count check, the base (a stride-1 cache) is re-read at the pixel phase (row, col ∈
  {0, 1}) whose labels **equal the target's labelled block pixel for pixel**; exactly one phase must match, or the
  run stops. Only label geometry is used to choose it, never a prediction.
- G1 is still checked on the recorded fair-eval grid first; the price is then read with the base re-phased on those
  tiles, so base and target score identical pixels on all 398 tiles, and G2 is re-checked on all of them.
- **Sensitivity, reported beside it:** the same price on only the tiles that needed no re-phasing.
- Q2's bar (> 200) is unchanged.
