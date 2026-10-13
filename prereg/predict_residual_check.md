# Pre-registration: do the published CLIP baselines keep the last block's residual?

**Written 13 Oct 2026, after phase 1 of `predict_realistic_eval.md` and before this check is run.**
Commit hash is the timestamp.

## Why

In phase 1, SegEarth-OV's reimplementations of four baselines failed gate G0, all in the same
direction: **above** their published numbers (Potsdam SCLIP +5.48, GEM +4.38, MaskCLIP +3.19, vanilla
CLIP +18.28; LoveDA SCLIP +1.29, vanilla +13.39), while ClearCLIP (−0.02 / −0.89) and SegEarth-OV
(+0.03 / +0.02) matched. SegEarth-OV's `base_config.py` sets `ignore_residual=True` for every model
type: the last block's residual and FFN are dropped, which is **ClearCLIP's** contribution. If the
published baselines were run without it, the published table's gaps between SegEarth-OV and SCLIP /
GEM / MaskCLIP include a component neither of those methods proposed.

## What is run (`scripts/run_residual_check.sh`, rung A only, no fitting)

The phase-1 configuration with one change, `model.ignore_residual=False`, for vanilla, MaskCLIP,
SCLIP, GEM and (as a control) ClearCLIP, on LoveDA and Potsdam. The `eval` mIoU over all tiles is
compared with SegEarth-OV's Table 1 (`configs/fair/published.json`).

## Predictions

| | prediction | bar |
|---|---|---|
| **Q1** ⭐ | with the residual kept, vanilla, MaskCLIP, SCLIP and GEM reproduce their published numbers | within ±1.0 in **≥ 6 of 8** (method, dataset) cells |
| **Q2** | the control moves the other way: ClearCLIP with the residual kept falls **below** its published number | by ≥ 1.0 on both datasets |
| **Q3** | keeping the residual lowers every one of the four baselines | 8 of 8 cells below their phase-1 rung A |

## Branches, fixed now

- **Q1 and Q2 hold** → the published baselines kept the residual; the setting is identified. Reported as a
  hidden factor (a shared component worth up to the measured amount moves the published gaps), and
  phase 1 is **re-run with these faithful settings** for the four baselines, scored with the **same
  R1/R2 bars** as a robustness check. That re-run does not replace the phase-1 verdict; both are reported.
- **Q1 fails** → the published setting is not identified by this one flag; the four stay labelled
  *reimplementations*; no re-run, no further search for the setting.
- ⛔ No other flag (`feature_up`, `cls_token_lambda`, window size) is tried after seeing the result.

## Outcome — 13 Oct 2026 — ✅ Q1, Q2 and Q3 all hold: the published baselines kept the residual

`run_residual_check.sh`, rung A, full mIoU over all tiles, against SegEarth-OV's Table 1.

| residual kept | LoveDA ours | published | Δ | Potsdam ours | published | Δ |
|---|---|---|---|---|---|---|
| vanilla | 12.39 | 12.4 | −0.01 | 14.53 | 14.5 | +0.03 |
| MaskCLIP | 27.74 | 27.8 | −0.06 | 31.69 | 31.7 | −0.01 |
| SCLIP | 30.40 | 30.4 | +0.00 | 36.64 | 36.6 | +0.04 |
| GEM | 31.63 | 31.6 | +0.03 | 36.51 | 36.5 | +0.01 |
| *ClearCLIP (control)* | *26.77* | *32.4* | *−5.63* | *28.79* | *40.9* | *−12.11* |

| | bar | measured | |
|---|---|---|---|
| **Q1** ⭐ | ≥ 6 of 8 cells within ±1.0 | **8 of 8, largest gap 0.06** | ✅ |
| **Q2** | ClearCLIP with the residual kept falls ≥ 1.0 below published, both | −5.63, −12.11 | ✅ |
| **Q3** | 8 of 8 below their phase-1 rung A | 8 of 8 | ✅ |

**Branch reached: Q1 and Q2 hold.** The setting is identified to within 0.06 mIoU in every cell: the
published vanilla / MaskCLIP / SCLIP / GEM rows keep the last block's residual and FFN, ClearCLIP's and
SegEarth-OV's rows remove it. Phase 1 is re-run with these four faithful settings (`-pub` in
`run_fair_eval.sh`, family `CLIP-published`), scored with the same R1/R2 bars, and reported **beside**
the phase-1 verdict, not instead of it.

What it means, stated carefully (the reading below is post hoc, not a prediction):
- ⚠️ **The published table is not wrong.** Each baseline was run as its own paper defines it, and
  removing the residual *is* ClearCLIP's contribution; SegEarth-OV inherits it and says so. The check
  identifies a setting; it does not find a fault.
- ⭐ **What it adds is a decomposition.** Removing the residual alone is worth, in full mIoU at rung A:
  vanilla +13.40 LoveDA / +18.25 Potsdam, SCLIP +1.29 / +5.44, GEM — / +4.37, MaskCLIP — / +3.20,
  ClearCLIP +4.74 / +12.09 (phase-1 rung A minus the residual-kept row; LoveDA GEM and MaskCLIP phase-1
  values are in `results/fair/`). With it given to every method, the four attention variants (SCLIP,
  GEM, ClearCLIP, NACLIP) sit within ~1.6 mIoU of each other on both datasets, and **ClearCLIP's
  attention change adds nothing over SCLIP's once both have the residual removed** (LoveDA −0.18,
  Potsdam −1.20). SegEarth-OV's published Potsdam lead over SCLIP (+10.5) is about half residual
  removal (+5.05 remains when SCLIP gets it too).

## Faithful re-run (the branch above) — 13 Oct 2026 — the phase-1 verdict holds

`CLIP_METHODS=vanilla-pub,MaskCLIP-pub,SCLIP-pub,GEM-pub`, same draws, same bars. G1 ✅ on all 7 new caches
(largest gap 0.01); G0 now passes for every faithful row (largest gap 0.06). ⚠️ Potsdam `GEM-pub` hit CUDA OOM
(another job held 13 GB) and is not yet scored, so the Potsdam faithful family has 5 members, not 6.

| family `CLIP-published` | Kendall τ(A, C) | spread A → C (excl. vanilla) | R1 (τ ≤ 0.5) | R2 (ratio ≤ 0.5) |
|---|---|---|---|---|
| LoveDA (6 methods) | **+0.96** | 11.41 → 10.65 (0.93) | ⛔ | ⛔ |
| Potsdam (5 methods) | **+1.00** | 16.74 → 11.29 (0.67) | ⛔ | ⛔ |

**Same verdict as phase 1, on the faithful baselines:** the published CLIP ordering survives an equal 200-tile
calibration; the spread shrinks by a third on Potsdam and barely on LoveDA. Reported beside phase 1, not instead.

Observation, not a prediction — **does residual removal survive calibration?** Land cover, each method against its
own faithful version, at A and at C:

| | LoveDA A | LoveDA C | Potsdam A | Potsdam C |
|---|---|---|---|---|
| SCLIP − SCLIP-pub | +3.01 | +2.55 | +5.75 | +2.68 |
| GEM − GEM-pub | +1.06 | **+0.07** | ⏳ | ⏳ |
| MaskCLIP − MaskCLIP-pub | +1.79 | +1.44 | +3.55 | +2.02 |
| vanilla − vanilla-pub | +17.76 | +18.26 | +21.77 | +21.94 |

Residual removal keeps most of its value on vanilla CLIP and SCLIP, and calibration absorbs about half of it on
Potsdam (and all of it for GEM on LoveDA). ⚠️ **Vaihingen does not fit the residual story cleanly**: there the
residual-REMOVED MaskCLIP (24.76) and SCLIP (27.63) already match the published 24.7 / 28.4, while GEM (+3.36) and
vanilla (+11.71) do not. Q1 was scored on LoveDA and Potsdam only; the Vaihingen `-pub` rows (phase 2) decide
whether the published table used one setting for all datasets. Not to be claimed as general until they land.

✅ **Resolved the same day — the Vaihingen `-pub` rows landed and the setting holds on a THIRD dataset.**

| residual kept, Vaihingen | ours | published | Δ |
|---|---|---|---|
| vanilla-pub | 10.26 | 10.3 | −0.04 |
| MaskCLIP-pub | 24.70 | 24.7 | +0.00 |
| SCLIP-pub | 28.36 | 28.4 | −0.04 |
| GEM-pub | 24.64 | 24.7 | −0.06 |

**12 of 12 cells within 0.06 across three datasets.** The earlier "matches" of the residual-removed MaskCLIP
(24.76) and SCLIP (27.63) were coincidences: on Vaihingen removing the residual moves MaskCLIP by only +0.06 and
SCLIP by −0.73 at rung A (GEM +3.42, vanilla +11.75), so both settings land near the published value for those two.
The published table used one setting, residual kept, on every dataset tested.
