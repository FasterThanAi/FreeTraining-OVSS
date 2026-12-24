# Prices with calibration-draw uncertainty, and LoveDA with spatial units — scored 2 Nov 2026

`prereg/predict_calibration_draws.md` (`fe794b9`, amendment A1 `acdb6ed`, both before any arm ran), runner
`scripts/run_calibration_draws.sh`, scorer `scripts/calib_draws_score.py`, results `59cc3b3`
(`results/calib_draws/`, `SCORECARD.md`). CPU only, recorded caches. Answers concerns 1 and 3 of the second
external review (ChatGPT v2).

## Scorecard (final, after amendment A2; `970ea50`)

| | prediction | measured | |
|---|---|---|---|
| ⭐ N1 | pooled median over all positive steps: point ≤ 15, nested 97.5th ≤ 50 | point **12**, nested 97.5th **22** (all 22 steps) | ✅ |
| N2 | ≥ 15 steps ≤ 200 tiles | **17 of 22** | ✅ |
| N3 | nested intervals ≥ 1.2× the conditional ones (median width ratio) | **1.51** (13 finite intervals) | ✅ |
| N4 | newer ahead at n = 200 with nested interval > 0, ≥ 15 | **19 of 22** | ✅ |
| ⭐ S1 | LoveDA over spatial 4×4 blocks: ≥ 4 of 5 steps ≤ 200, median ≤ 2× arm N | **5 of 5**, median 8 (arm N 9) | ✅ |
| S2 | LoveDA over whole regions: ≥ 3 of 5 ≤ 200 | **2 of 5** | ⛔ |
| S3 | LoveDA DEFF of SegEarth-OV3 over spatial blocks ≥ 2 | **4.62** (id blocks 8.24; 175 blocks) | ✅ |
| S4 | tile- but not scene-significant LoveDA steps, spatial vs id: \|diff\| ≤ 2 | **1 vs 1** | ✅ |
| P1 (A1) | LoveDA pair verdicts unchanged under spatial blocks | 4 of 4 | ✅ |

**Branches fired: N1 ✅ → nested intervals replace the conditional ones, headline wording stands; S1 ✅ → LoveDA
prices stand, the split is described as tile-random with S-block as the spatial check; S3/S4 → LoveDA DEFF and
resolvability are replaced by the spatial-block numbers.**

## Both gaps closed (amendment A2)

LoveDA's ConInfer caches (batch 50 and batch 8) had been deleted before the first run.
1. ✅ **S4 / arm R.** The batch-8 step is re-scored from the stored eqcal runs (`scripts/resolve_from_runs.py`,
   per-tile rung-A confusions). Gate: over id blocks it reproduces the recorded cell exactly (+0.94, scene
   [−0.84, +2.72]). Over spatial blocks: tile [+0.15, +1.72], scene **[−0.28, +2.16]**, still not scene-significant.
   All 7 LoveDA steps keep their verdicts; pooled count stays **7 of 26 (27%)**.
2. ✅ **Arm N / S-block / S-comp.** ConInfer at batch 50 re-cached histogram-only (`scripts/run_calib_draws_coninfer.sh`);
   label_value's V1 gate is exact on the three recorded draws (0.00 at n = 0 and n = 200). LoveDA SegEarth-OV →
   ConInfer: **14 [7, 111]** (was 10 [5, >200] on 3 draws, conditional), equal-budget gap +1.54 [+0.99, +2.13];
   S-block 13 [7, 49]; S-comp **>200 [14, >200]**.

## What changed in the paper

| | before (3 draws, conditional; LoveDA id blocks) | now |
|---|---|---|
| steps ≤ 200 | 17 of 22 | 17 of 22 |
| reachable median | 5 | 5 |
| pooled median / 97.5th | 9 / 29 | 12 / 22 |
| LoveDA SegEarth-OV → ConInfer (b50) | 10 [5, >200] | 14 [7, 111] |
| ahead at equal budget | 19 of 22 | 19 of 22 |
| Potsdam SegEarth-OV3 → ProC-SAM3 | 111 [48, >200] | **62 [34, 165]** |
| Potsdam SegEarth-OV → ConInfer | 74 [9, >200] | 56 [9, >200] |
| LoveDA DEFF (SegEarth-OV3) | 8.24 (id blocks) | **4.62** (175 spatial blocks) |
| tile-significant steps losing significance | 7 of 26 (27%) | **7 of 26 (27%)**, the same with spatial blocks |

Every headline count survives. Point prices move a little because they are now means over ten draws, and step sizes
move by ≤ 0.2 because each draw has its own evaluation tiles.

## ⛔ S2: labels from another region of LoveDA buy much less

| step | tile-random (arm N) | spatial blocks (S-block) | whole regions (S-comp) |
|---|---|---|---|
| MaskCLIP → SCLIP | 9 [6, 14] | 8 [6, 10] | **>200 [11, >200]** |
| SCLIP → GEM | 5 [4, 6] | 5 [4, 6] | 15 [4, >200] |
| GEM → ClearCLIP | <1 | <1 | <1 [<1, 4] |
| NACLIP → SegEarth-OV | 18 [11, 30] | 20 [13, 65] | **>200 [76, >200]** |
| SegEarth-OV → ConInfer (b50) | 14 [7, 111] | 13 [7, 49] | **>200 [14, >200]** |

S-comp calibrates on whole reassembled regions (11 hold val tiles) and evaluates on the others (1016–1384 tiles per
draw). Three of five steps leave the budget. Read: the leak S1 tested (adjacent tiles on both sides) is not what makes
LoveDA labels cheap; **calibrating on another region is** what makes them dear. It is the "calibrate on the
distribution you evaluate on" limit (WEEK3 §9b/§9e, train → val −0.12, urban ↔ rural) inside one benchmark. The
paper states it as a failed prediction and as a limit on what a price means.

## Files

- `scripts/price_cells.py`: one loader for Table II, Fig. 1 and the supplement (ten-draw nested cells; falls back to
  the three-draw records).
- `scripts/make_price_macros.py`, `scripts/fig_price_list.py`, `scripts/make_supp_tables.py`: read it.
- `paper_audit/numbers_audit.tex`: `\auDeffLove` 4.62, `\auSeSceneLove` 1.11, `\auSteps*` 29/26/7/27% (unchanged), id-block DEFF
  as `\auDeffLoveId`; `\cd*` for S-block/S-comp.
- Supplement: Table S-redraw (S-block, S-comp), ten-draw price tables, LoveDA resolvability over spatial blocks.
