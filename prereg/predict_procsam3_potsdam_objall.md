# Pre-registration: can calibration reach ProC-SAM3's catch-all gain on Potsdam?

**Written 4 Oct 2026. This is BEFORE any `--objective all` run on these caches.** `git log` is the timestamp. This file is not edited afterwards.

## Why

`prereg/predict_procsam3_potsdam.md` measured that ProC-SAM3's full-mIoU lead after calibration (+0.68) is **entirely `clutter`**: +5.41 IoU, worth +0.90 mIoU. On land cover the lead is −0.27.

Both arms were fitted with `--objective real`, which **does not score the catch-all**. So that test could not absorb a catch-all difference, and its silence on `clutter` is a blind spot of ours, not a finding about ProC-SAM3.

This arm closes the blind spot. It refits **both** arms with `--objective all`, which scores `clutter`, so the per-class scale **can** move it.

## Protocol, fixed now

- Identical to the Potsdam arm except for `--objective all`. Commands: `argmax_reorder.py --tau 0.1 --folds 5 --seed 0 --objective all --json`, default scale range 0.40–2.50.
- Caches: `~/outputs/potsdam_full/cache` (SegEarth-OV3) and `~/outputs/procsam3_potsdam/cache` (ProC-SAM3).
- Compared with `audit_compare.py --allow-renamed`. That flag is justified because gate G3 of the Potsdam arm found identical ground truth on all 2016 tiles.
- ⚠️ Under `all` the objective no longer separates by class (SEPARABILITY_RESULTS), so the threshold fit is coordinate ascent rather than exact. This is accepted and stated.

## Gate

- **H0.** Rung A per fold is unchanged from the `real` runs. It does not depend on the objective:
  - SegEarth-OV3: 58.33 / 58.00 / 57.35 / 57.88 / 57.65;
  - ProC-SAM3: 58.81 / 58.07 / 59.02 / 59.11 / 58.94.

## Predictions

Notation: Δ = ProC-SAM3 − SegEarth-OV3, paired, at rung C under `all`.

| | prediction |
|---|---|
| **Q1** ⭐ *main* | **The catch-all gap halves:** `clutter` Δ at C ≤ **+2.7 IoU** (from +5.41 under `real`) |
| Q2 | full-mIoU \|Δ_C\| ≤ **0.5** |
| Q3 | land-cover (catch-all-excluded) \|Δ_C\| stays ≤ **0.5** |
| Q4 | the WEEK3 §9b trade, in **each** arm: under `all` compared with `real`, full mIoU at C is **higher** and land-cover mIoU at C is **lower** |

Point estimates: `clutter` Δ +3.0, full Δ_C +0.4. So Q1 is a genuine coin-flip, and I expect Q2 to hold narrowly.

## Branches, decided now

| outcome | reading |
|---|---|
| H0 fails | stop: the folds or the caches changed |
| **Q1 and Q2 hold** | ProC-SAM3's catch-all gain is also reachable by calibration. **On Potsdam it is absorbed on every metric** once the catch-all is calibrated |
| **`clutter` Δ ≥ +4.0** | ProC-SAM3's catch-all words (`mixed`, `scattered`) are **genuine evidence** that calibration cannot reproduce. Reported as its one surviving contribution, on the catch-all class only |
| `clutter` Δ between +2.7 and +4.0 | partly absorbed. Both numbers are reported; no verdict on that class |
| Q3 fails | calibrating the catch-all trades away land cover differently in the two arms. Both metrics are reported and the land-cover comparison under `real` stays the headline |

⛔ **Not allowed after seeing a result:**
- changing the scale range, the folds, τ, or the seed;
- choosing between `real` and `all` per arm;
- quoting `all` alone.

Both objectives are reported side by side.

---

## Outcome — 4 Oct 2026

- **H0 ✅** in both arms. Rung A per fold is identical to the `real` runs (SegEarth-OV3 58.33 / 58.00 / 57.35 / 57.88 / 57.65; ProC-SAM3 58.81 / 58.07 / 59.02 / 59.11 / 58.94).
- **Q1 ⛔** `clutter` Δ at C = **+3.72** (from +5.41 under `real`). It shrank by 31%, not by half.
- **Q2 ⛔** narrowly: full Δ_C = **+0.60 ± 0.88**, 4/5 folds (mean − 2sd −1.16).
- **Q3 ✅** land-cover Δ_C = **−0.02 ± 0.69**.
- **Q4 ⛔** holds for SegEarth-OV3 (full 63.30 → 63.56, land cover 73.08 → 72.94) but **not** for ProC-SAM3: its full mIoU rises (63.98 → 64.17) and its land cover rises too (72.81 → 72.93).

**Branch: `clutter` Δ between +2.7 and +4.0 → partly absorbed; no verdict on that class.** Both objectives are reported. Q3 holds, so the land-cover comparison stays the headline: absorbed under either objective.

Full record: `AUDIT_PROCSAM3_RESULTS.md`.
