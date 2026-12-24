# GID — real 4 m Gaofen-2 imagery: the published SAM 3 → CLIP reversal survives equal calibration (scored 2 Nov 2026)

`prereg/predict_gid.md` (`30a04af`, before any download), runner `scripts/run_gid.sh`, scorer `scripts/gid_score.py`,
results `results/gid/` (`SCORECARD.md`, `pair_SegEarthOV3_vs_SegEarthOV.json`, `runs/`). 30 test images cut by
SegEarth-OV3's own converter (1680 tiles of 1024²), calibration from 30 other GID images (every 4th non-test,
1680 tiles), 200 tiles × 3 draws, jackknife over the 30 test images. Vocabulary `background, built-up, farmland,
forest, meadow, water` for both pipelines (theirs is unreleased: no reproduction gate).

## Gates

| | | |
|---|---|---|
| P0 | our tiles == SegEarth-OV3's converter (bands, windows, masks), both splits | ✅ |
| P1–P3 | 30 test images, 1680 + 1680 tiles, every real class ≥ 0.5% (meadow 1.29%) | ✅ |
| G0 | eqcal rung A = caching run: SAM 3 32.81 / 32.81, SegEarth-OV 42.48 / 42.45 | ✅ |
| G1 | identical tiles, draws, labels | ✅ (pair ran) |

Test shares: unlabeled 32.84%, built-up 17.06%, farmland 25.68%, forest 6.18%, meadow 1.29%, water 16.96%.

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| H1 | SegEarth-OV − SegEarth-OV3 full mIoU at A > 0 | **+9.67** (42.48 vs 32.81; published 46.3 vs 42.2) | ✅ |
| ⭐ H2 | SegEarth-OV3 − SegEarth-OV land at C > 0, interval > 0 | **−5.82** [−9.21, −2.43]; draws −6.81, −5.55, −5.10 | ⛔ |
| H3 | lever 1 (land B − A) larger for SAM 3 | +6.69 vs +3.58 | ✅ |
| H4 | CLIP τ 0.1 fires on < 1% | 0.00% | ✅ |

**Pre-registered branch: H1 ✅ H2 ⛔ → the reversal survives equal calibration on real 4 m imagery; with the
simulation, the cause is sensor, region or labels, not resolution alone.**

## Per class (IoU, mean of draws; SAM 3 − SegEarth-OV)

| class | SAM 3 A → C | SegEarth-OV A → C | gap at A | **gap at C** |
|---|---|---|---|---|
| `built-up` | **7.88 → 59.58** | 45.30 → 57.35 | −37.42 | **+2.23** |
| `farmland` | 44.76 → 46.15 | 59.28 → 60.65 | −14.52 | **−14.50** |
| `forest` | 54.80 → 58.13 | 59.40 → 63.53 | −4.60 | −5.40 |
| `meadow` | 1.95 → 12.31 | 21.69 → 25.19 | −19.74 | −12.88 |
| `water` | 64.37 → 65.82 | 63.68 → 64.36 | +0.69 | +1.46 |
| catch-all | 23.07 → 20.25 | 5.50 → 33.45 | +17.57 | −13.20 |

Land cover: gap −15.12 [−19.96, −10.28] at A → −5.82 at C. SAM 3's levers +13.65 (lever 1 +6.69, lever 2 +6.95);
SegEarth-OV's +4.35.

## Reading

1. ⭐ **The one published SAM 3 loss is real on real imagery and only partly a threshold.** Calibration absorbs 62%
   of the land-cover gap; what is absorbed is mostly `built-up`, which SAM 3's published decision nearly never
   assigns (IoU 7.88: τ 0.1 sends it to the catch-all; fitted τ 0.005 and scale 2.5 take it to 59.58).
2. ⛔ **What survives is `farmland` (−14.5, unmoved by calibration) and `meadow` (−12.9)**: agricultural and
   grassland texture at 4 m, where SAM 3's scores do not separate the classes. The simulated coarsening of
   LoveDA (28% agricultural) did not show this, so the real sensor/region differs from blurred 0.3 m imagery.
3. ⚠️ **Vocabulary caveat**: both pipelines score below their published GID numbers with our words, SAM 3 by 9.4
   and SegEarth-OV by 3.8, so their unreleased `cls_gid.txt` may favour SAM 3 more. Untestable; no second
   vocabulary is tried (prereg §4).
4. ⚠️ Sensor, region and label set stay confounded (one sensor, one country). Tiles overlap at the image edges
   exactly as in their protocol.

## In the paper
Sec. GSD gains "On real 4 m imagery the reversal survives calibration"; Table I row, abstract, failed-predictions
paragraph and conclusion updated (macros `\gid*` in `numbers_audit.tex`, sourced to `results/gid/`).
