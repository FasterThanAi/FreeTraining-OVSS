# Pre-registration: LoRA fused with the small network at 25 tiles (LRS)

**Written 5 Dec 2026, before any LRS unit exists.** The commit hash is the timestamp. User's request 5 Dec ("add LoRA
after that", answering the proposal to run LoRA fused with the network after OpenEarthMap). Written after the LoRA
and FTES scorecards were read, so the bars below are known; no LRS number exists.

## 1. Why

LoRA (adapters in all 32 encoder blocks and the transformer, `results/sam3ft/SCORECARD_lora.md`) beat the full
fine-tune on 4 of 5 datasets at 25 tiles (L1 ⛔) and became the recommended single fine-tune by the rule fixed in
advance. The fused arms (FTS, FTES) were built on FT/FTE. A reader's first question is whether LoRA fused with the
network is better still. LRS answers it: FTS/FTES with one change, the halves are fine-tuned with LoRA.

| choice | why | alternative not taken, and its status |
|---|---|---|
| LRS = `scripts/sam3ft_lora.py run-fuse` = `sam3ft_fuse.py run --unit L25` with the LoRA adapters installed: FTS's tiles, halves, seeds (`ft_seed`), students (Stage C's recipe and seeds), fusion fit (Stage C's pixels, six alphas) and test rule; each half trained with LoRA exactly as the L25 records (r 16, α 16, lr 2e-4, same loop) | one change against FTS/FTES, so LRS − FTES is the fine-tune inside the fused arm | LoRA at the hindsight learning rate (×4 was better on draw 0 of 4 datasets): not used, chosen after the fact |
| snapshot and restore cover the adapters (`param_groups_lora`); restore returns B to 0 and A to its initial value (amendment A0 of the LoRA pre-registration), so both halves and all draws start from the same adapters | G-restore checks the published outputs return exactly | – |
| n = 25 only, three recorded draws, EV300 tiles (UAVid 70 frames), scene bootstrap draw-paired; five datasets (not OpenEarthMap: no LoRA record there) | the budget the paper recommends; the same tiles as every other arm | OpenEarthMap: not run (stated) |
| bars from the records, not rerun: LR (`sam3ft_lora/F_*_L25.npz`), FTES, FTS, FTE, FT, FS, SS, P_C, P_A | the same EV tiles and draws; gates below tie this run to them | – |

## 2. Closed results that could predict failure

1. **E2 ⛔ (FTES): the network added to the deeper fine-tune on 2 of 5 only**, because each half sees 12-13 tiles and
   halving cost more than the network gave back on LoveDA (+3.56) and DLRSD (+2.62, α = 0 on 3 of 3)
   (`FTES_FAIL_CAUSE.md`). LoRA adapts more of the encoder than FTE and may lose more from halving. This predicts R1
   fails on LoveDA and DLRSD.
2. **A1-2 ✅ (FTS): the network adds to the shallow fine-tune's halves on 5 of 5.** This supports R1.
3. **LR is already above FTES on 4 of 5** (LoveDA +0.33, Potsdam +0.88, Vaihingen +0.82, DLRSD +6.54; UAVid −3.21).
   LRS can beat FTES (R2) even if the network adds little.
One closed result leans against R1 on two datasets. The run answers the paper's most obvious missing cell, so it is run.

## 3. Gates (hard stops)

- **G-self:** `sam3ft_fuse.py`, `sam3ft_lora.py` and `sam3ft_lrs.py` self-tests pass (new checks: unit L25 → file
  prefix `LRS_`, log `lrs_`, done word `LRS`; the L25 unit stops unless the LoRA adapters are installed; the card
  pairs LRS with LR from the LoRA folder).
- **G-init / G-restore:** published outputs reproduced exactly with the adapters attached at B = 0, before the first
  half and after each half's restore.
- **G-hook:** every adapter fires in each half's training (the LoRA wrapper's check).
- **G-sub:** halves and evaluation tiles equal Stage C's (as in FTS).
- **G-rep′:** the published scores fused with the retrained students at Stage C's recorded alpha reproduce Stage C's
  FS within 1.0 (as in FTS and FTES).
- **G-loss:** each half's training loss falls.
- **Budget:** the runner stops at 24 h (FTES took 15.2 h; LoRA steps are 0.5-1 s slower).

## 4. Predictions (land-cover mIoU, mean of three draws, 95 % scene-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| R1 | ⭐ | the network adds to LoRA: LRS − LR > 0 with interval > 0 on ≥ 3 of 5 |
| R2 | | LoRA is the better fine-tune inside the fused arm: LRS − FTES > 0 with interval > 0 on ≥ 3 of 5 |
| R3 | | LRS has the highest mean among P_A, P_C, SS, FS, FT, FTE, LR, FTS, FTES, LRS on ≥ 3 of 5 |

**Recommendation rule, fixed now (it replaces the FTES and LoRA rules for the paper's single recommendation, which
were each over a subset of these arms):** the paper's recommended 25-tile arm is the one of LR, FT, FTE, LRS, FTS,
FTES with the highest land-cover mean on the most datasets; a tie goes to the cheaper arm in that order (single
fine-tunes before fused ones; fewer trained parameters first). The paper reports, for every dataset where the
recommended arm is not best, which arm is and by how much. Full mIoU is reported next to it. Whatever the outcome, the
limitation "LoRA was not fused" is replaced by the measured result.

## 5. Files

`scripts/sam3ft_fuse.py` (unit `L25`, done word per unit; n25 and E25 unchanged), `scripts/sam3ft_lora.py`
(`run-fuse`), `scripts/sam3ft_lrs.py` (scorecard, self-test), runner `scripts/run_sam3ft_lrs.sh` (waits for the
OpenEarthMap runner, then for any compute process), log `~/logs/sam3ft_lrs.log`, outputs
`~/fable_outputs/sam3ft_lora/LRS_*` (records are only read), results `results/sam3ft/SCORECARD_lrs.md`,
`sam3ft_lrs.json`.
