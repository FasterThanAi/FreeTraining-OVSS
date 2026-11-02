# Prices with calibration-draw uncertainty, and LoveDA with spatial units — scored 2 Nov 2026

`prereg/predict_calibration_draws.md` (`fe794b9`, amendment A1 `acdb6ed`, both before any arm ran), runner
`scripts/run_calibration_draws.sh`, scorer `scripts/calib_draws_score.py`, results `59cc3b3`
(`results/calib_draws/`, `SCORECARD.md`). CPU only, recorded caches. Answers concerns 1 and 3 of the second
external review (ChatGPT v2).

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| ⭐ N1 | pooled median over all positive steps: point ≤ 15, nested 97.5th ≤ 50 | point **9**, nested 97.5th **24** (21 steps) | ✅ |
| N2 | ≥ 15 steps ≤ 200 tiles | **16 of 21** | ✅ |
| N3 | nested intervals ≥ 1.2× the conditional ones (median width ratio) | **1.48** (12 finite intervals) | ✅ |
| N4 | newer ahead at n = 200 with nested interval > 0, ≥ 15 | **18 of 21** | ✅ |
| ⭐ S1 | LoveDA over spatial 4×4 blocks: ≥ 4 of 5 steps ≤ 200, median ≤ 2× arm N | **4 of 4**, median 6 (arm N 7) | ✅ |
| S2 | LoveDA over whole regions: ≥ 3 of 5 ≤ 200 | **2 of 4** | ⛔ |
| S3 | LoveDA DEFF of SegEarth-OV3 over spatial blocks ≥ 2 | **4.62** (id blocks 8.24; 175 blocks) | ✅ |
| S4 | tile- but not scene-significant LoveDA steps, spatial vs id: \|diff\| ≤ 2 | 0 vs 1 | ✅ *(see gaps)* |
| P1 (A1) | LoveDA pair verdicts unchanged under spatial blocks | 4 of 4 | ✅ |

**Branches fired: N1 ✅ → nested intervals replace the conditional ones, headline wording stands; S1 ✅ → LoveDA
prices stand, the split is described as tile-random with S-block as the spatial check; S3/S4 → LoveDA DEFF and
resolvability are replaced by the spatial-block numbers.**

## Two gaps, stated before anything else

1. ⚠️ **LoveDA's ConInfer caches were no longer on the workstation**, both batch 50 and batch 8. So:
   - arm N priced **21** steps, not Table II's 22. LoveDA SegEarth-OV → ConInfer (batch 50) keeps its recorded
     three-draw price, 10 [5, >200], with the conditional interval, marked ‡ in Table II;
   - S4 compares 0 flips over 6 steps (spatial) with 1 over 7 (id blocks). **The one LoveDA step that flipped over
     id blocks (batch-8 ConInfer) is the one that could not be re-scored.** On the 6 steps scored both ways the
     verdicts are identical. S4 passes on its bar but is not a full test.
2. The S-block / S-comp tables list 4 steps, not the prereg's 5, for the same reason (ConInfer absent).

## What changed in the paper

| | before (3 draws, conditional; LoveDA id blocks) | now |
|---|---|---|
| steps ≤ 200 | 17 of 22 | 17 of 22 (16 of 21 nested + the ‡ step) |
| reachable median | 5 | 5 |
| pooled median / 97.5th | 9 / 29 | 9 / 23 (nested-only: 9 / 24) |
| ahead at equal budget | 19 of 22 | 19 of 22 |
| Potsdam SegEarth-OV3 → ProC-SAM3 | 111 [48, >200] | **62 [34, 165]** |
| Potsdam SegEarth-OV → ConInfer | 74 [9, >200] | 56 [9, >200] |
| LoveDA DEFF (SegEarth-OV3) | 8.24 (id blocks) | **4.62** (175 spatial blocks) |
| tile-significant steps losing significance | 7 of 26 (27%) | **6 of 25 (24%)**; recorded figure kept as sensitivity, P2b was scored on it |

Every headline count survives. Point prices move a little because they are now means over ten draws, and step sizes
move by ≤ 0.2 because each draw has its own evaluation tiles.

## ⛔ S2: labels from another region of LoveDA buy much less

| step | tile-random (arm N) | spatial blocks (S-block) | whole regions (S-comp) |
|---|---|---|---|
| MaskCLIP → SCLIP | 9 [6, 14] | 8 [6, 10] | **>200 [11, >200]** |
| SCLIP → GEM | 5 [4, 6] | 5 [4, 6] | 15 [4, >200] |
| GEM → ClearCLIP | <1 | <1 | <1 [<1, 4] |
| NACLIP → SegEarth-OV | 18 [11, 30] | 20 [13, 65] | **>200 [76, >200]** |

S-comp calibrates on whole reassembled regions (11 hold val tiles) and evaluates on the others (1016–1384 tiles per
draw). Two of four steps leave the budget. Read: the leak S1 tested (adjacent tiles on both sides) is not what makes
LoveDA labels cheap; **calibrating on another region is**. It is the "calibrate on the distribution you evaluate on"
limit (WEEK3 §9b/§9e, train → val −0.12, urban ↔ rural) inside one benchmark. The paper states it as a failed
prediction and as a limit on what a price means: it holds for calibration drawn from the evaluated distribution.

## Files

- `scripts/price_cells.py`: one loader for Table II, Fig. 1 and the supplement (ten-draw nested cells; falls back to
  the three-draw records).
- `scripts/make_price_macros.py`, `scripts/fig_price_list.py`, `scripts/make_supp_tables.py`: read it.
- `paper_audit/numbers_audit.tex`: `\auDeffLove` 4.62, `\auSeSceneLove` 1.11, `\auSteps*` 28/25/6/24%, recorded values
  as `\auDeffLoveId`, `\auSteps*Rec`; `\cd*` for S-block/S-comp.
- Supplement: Table S-redraw (S-block, S-comp), ten-draw price tables, LoveDA resolvability over spatial blocks.
