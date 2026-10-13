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
