# Pre-registration: the deeper fine-tune fused with the small network at 25 tiles (FTES)

**Written 4 Dec 2026, before any FTES unit exists and before the code change.** The commit hash is the timestamp.
User's request 4 Dec ("do all fixes from 1 to 7", item 2; GPU queue approved 4 Dec, ~50-65 h in all;
`docs/SUBMISSION_PLAN.md` step 1).

## 1. Why

The equal-label paper recommends, from 25 tiles, FTS: SAM 3 fine-tuned after its encoders on each half of the tiles,
fused with small networks trained on the same halves (`results/sam3ft/SCORECARD_fuse.md`, A1-1 ✅ A1-2 ✅). The
deeper fine-tune FTE (the top 8 ViT blocks also trained) beat FT on 5 of 5 at 25 tiles (F7, `SCORECARD.md`: +0.50 to
+5.55) and is above FTS on two datasets. The paper's limitation "the deeper fine-tune was not fused" leaves the
recommended arm below an arm we ran. FTES answers it: FTS with one change, the halves are fine-tuned as FTE.

| choice | why | alternative not taken, and its status |
|---|---|---|
| FTES = `scripts/sam3ft_fuse.py run --unit E25`: FTS's tiles, halves, seeds (`ft_seed`), students (Stage C's recipe and seeds), fusion fit (Stage C's pixels, six alphas) and test rule, with each half fine-tuned by `unit_spec('E25')` (top 8 ViT blocks, SAM 3's layer-wise lr decay) | one change against FTS, so FTES − FTS is the depth of the fine-tune inside the fused arm | fine-tuning all 32 blocks: not run at any budget here; memory (argued) |
| the weights snapshot and restore cover the trained set of the unit (`param_groups(sam, spec['top'])`) | FTS restored only the parameters after the encoders; with the top blocks trained, restoring only those would leave the ViT changed for the second half (a silent fault). G-restore checks the published outputs return exactly | – |
| n = 25 only, three recorded draws, EV300 tiles (UAVid 70 frames), scene bootstrap draw-paired | the budget the paper recommends; 200 would pass a day (FTS at 200 took ~22 h) | 200 tiles: not run (stated as a limitation) |
| bars from the records, not rerun: FTS (`FTS_*_n25.npz`), FTE (`F_*_E25.npz`), FT, FS, SS, P_C, P_A | the same EV tiles and draws; gates below tie this run to them | – |

## 2. Closed results that could predict failure

1. **A1-1 passed on 3 of 5 only:** the network adds little to FT on UAVid (mostly halves − full) and DLRSD (α = 0 on
   3 of 3). This predicts FTES − FTE fails on those two (E2 needs 3 of 5).
2. **Halving the tiles costs the fine-tune 2.3-2.8 on LoveDA and Potsdam** (`FUSE_READING.md`). The deeper arm trains
   3.7× the parameters (151.8M vs 40.5M) on 12-13 tiles per half and may lose more from halving, which works against E1.
3. **Averaging two fine-tuned copies did not add** (E-run, failed prediction). FTES's test score is the mean of two
   halves, as in FTS; this does not predict E1 either way, because FTS has the same mean.
Two closed results lean against E2, one against E1. The run is the paper's recommended arm and answers a named
limitation, so it is run.

## 3. Gates (hard stops)

- **G-self:** `sam3ft_fuse.py selftest` passes (new checks: unit → file prefix and log name; `E25` trains the top
  blocks; the default unit `n25` writes the same file names as before).
- **G-init / G-restore:** published outputs reproduced exactly (agreement 1.00000, max |Δ| 0) before the first half
  and after each half's restore.
- **G-sub:** halves and evaluation tiles equal Stage C's (as in FTS).
- **G-rep′:** the published scores fused with the retrained students at Stage C's recorded alpha reproduce Stage C's
  FS within 1.0 (as in FTS).
- **G-loss:** each half's training loss falls.
- **Budget:** the runner stops at 26 h.

## 4. Predictions (land-cover mIoU, mean of three draws, 95 % scene-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| E1 | ⭐ | the deeper fine-tune helps inside the fused arm: FTES − FTS > 0 with interval > 0 on ≥ 3 of 5 |
| E2 | | the network still adds to the deeper fine-tune: FTES − FTE > 0 with interval > 0 on ≥ 3 of 5 |
| E3 | | FTES has the highest mean among P_A, P_C, SS, FS, FT, FTE, FTS, FTES on ≥ 4 of 5 |

**Recommendation rule, fixed now:** the paper's recommended 25-tile arm is the one of FT, FTE, FTS, FTES with the
highest land-cover mean on the most datasets; a tie goes to the cheaper arm (FT < FTE < FTS < FTES). Full mIoU is
reported next to it. If FTES is not that arm, the paper says which arm is and by how much, and the limitation
"the deeper fine-tune was not fused" is replaced by the measured result.

## 5. Files

`scripts/sam3ft_fuse.py` (new `--unit`, default unchanged), `scripts/sam3ft_ftes.py` (scorecard, self-test),
runner `scripts/run_sam3ft_ftes.sh`, log `~/logs/sam3ft_ftes.log`, outputs `~/fable_outputs/sam3ft/FTES_*_n25.npz`,
results `results/sam3ft/SCORECARD_ftes.md`, `sam3ft_ftes.json`.
