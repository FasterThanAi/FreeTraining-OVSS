# Pre-registration: ProC-SAM3 on Potsdam, the dataset where its published lead could survive

**Written 4 Oct 2026. This is BEFORE the ProC-SAM3 Potsdam cache exists.** `git log` is the timestamp. This file is not edited afterwards.

The protocol is identical to `prereg/predict_procsam3_absorption.md`. The LoveDA arm held all five predictions. Here, ProC-SAM3 is published at **58.8** against SegEarth-OV3's **57.8** (+1.0).

## Why this is the hard case

Potsdam's error left after both levers is mostly one pair, `grass`↔`tree`, worth +7.96 if fixed by peeking at labels (ERROR_CEILINGS_RESULTS). On that pair a better decision rule is closed: lever 2's ratio is within 0.006 of the best ratio rule possible. Any further gain needs **new evidence**.

ProC-SAM3's Potsdam prompt pool, recorded before any run:

| class | SegEarth-OV3 | ProC-SAM3 pool |
|---|---|---|
| road | `road` | `road`, `path`, `sidewalk` |
| building | `building` | `building` |
| grass | `grass` | ⭐ `grass`, `grey grassland`, `lawn` |
| tree | `tree` | `tree` |
| car | `car` | `car` |
| clutter *(catch-all)* | `clutter` | `clutter`, `mixed`, `scattered` |

Other settings, compared with ours:
- `prob_thd` 0.1 in both.
- `bg_idx` 5 in both.
- Decoder threshold (`confidence_threshold`): **0.4 for ProC-SAM3, 0.2 for ours.**
- Same class order.

## Protocol

Both arms are run through `argmax_reorder.py` with `--folds 5 --seed 0 --objective real --tau 0.1`, the default scale range, and `--json`:

| arm | cache |
|---|---|
| SegEarth-OV3 | `~/outputs/potsdam_full/cache` |
| ProC-SAM3 | `~/outputs/procsam3_potsdam/cache` (full resolution) |

Then `audit_compare.py` produces the paired comparison.

## Gates

- **G0.** ProC-SAM3's `eval.py` mIoU on our 2016 tiles is within **0.5 of 58.8**, and the cache's published-τ row equals it within 0.15.
- **G1.** The rule check passes: ≥ 99.99% of pixels agree.
- **G2.** The SegEarth-OV3 rerun's rung A per fold is **58.33 / 58.00 / 57.35 / 57.88 / 57.65** within 0.02 (the partition recorded on 6 and 18 Sep).
  - If this does not hold, the partition has moved. The arm is then read **paired only**, and G2 is recorded as failed. This rule is fixed now, not after the result.
- **G3.** The two caches hold **the same 2016 tile names** and **identical `gt` arrays** on every tile. If not, the folds do not pair and nothing is compared.

## Predictions

Notation: Δ_X = ProC-SAM3 − SegEarth-OV3 at rung X.

| | prediction |
|---|---|
| **P1** ⭐ *main* | **Absorbed:** \|Δ_C\| ≤ 0.5 (full). Point estimate −0.2 |
| P2 | the published-point lead does not survive: **Δ_C ≤ Δ_A − 0.5** |
| P3 | the same correction: the fitted `tree`:`grass` scale ratio agrees between the arms **within 30%** |
| P4 | ProC-SAM3 does not repair `tree`: its `tree` Δ at C is **≤ +2.0 IoU** |
| P5 | catch-all-excluded \|Δ_C\| ≤ 0.5 |

## Branches, decided now

| outcome | reading |
|---|---|
| any gate fails | stop, nothing interpreted |
| **P1 holds** | absorbed on both datasets: ProC-SAM3's changes are calibration in disguise |
| **Δ_C > +0.5** | ⭐ its prompts are **new evidence on the one pair a decision rule cannot reach**. Reported as such; it **composes** with our levers, and the audit's taxonomy gets its first "evidence" entry |
| Δ_C < −0.5 | worse evidence once calibrated, as `barren` was on LoveDA |

⛔ **Not allowed after seeing a result:**
- changing the folds, the objective, the scale range, τ, the decoder threshold of either arm, or the pool;
- dropping a class;
- regenerating the pool.

## Known limits, stated now

- The decoder threshold differs (0.4 vs 0.2). Each arm keeps its own, as part of "the method".
- Our `sam3.pt` is used in both arms.
- One dataset per data point. Vaihingen is the obvious third: same prompts as Potsdam, and ProC-SAM3 publishes it.

---

## Outcome — 4 Oct 2026

- Gates G0–G3 all pass.
- **P1 ⛔** +0.68, all of it catch-all: `clutter` +5.41, i.e. +0.90 of full mIoU.
- **P5 ✅** catch-all-excluded −0.27 ± 0.44.
- P2 ⛔, P3 ⛔, P4 ✅ (`tree` −1.28).
- The Δ_C > +0.5 branch fired. **Its stated mechanism (`grass`↔`tree`) is refuted.** The surviving lead lives in the catch-all, which `--objective real` never calibrates.

Full record: `AUDIT_PROCSAM3_RESULTS.md`.
