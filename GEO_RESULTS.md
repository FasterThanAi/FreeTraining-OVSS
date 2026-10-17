# Direction G pilot: per-region performance on OpenEarthMap — ⛔ CLOSED (no detectable region effect)

**17 Oct 2026.** `prereg/predict_geo_disparity.md` (+ amendment A1, committed before any outcome), code
`scripts/geo_pilot.py`, synthetic gate `scripts/test_geo_pilot.py` (false positives 0.03, class mix alone
0.00, power 1.00). Results `06e37ba` (`results/geo/pilot_oem.{md,json}`). SAM 3 (SegEarth-OV3) at the
published τ 0.1, the 384 cached OEM val tiles.

## Gates

| | | |
|---|---|---|
| G0 | all-tile mIoU 44.16 vs recorded 44.16 | ✅ |
| G1 | 75 regions (73 in the original prereg was my counting error; A1, file names only) | ✅ |

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| ⭐ **P0** *(gate)* | region effect beyond class mix and tile noise, p < 0.05 | S **6.37** vs null median 6.06 / p95 6.81, **p 0.269** | ⛔ |
| P1 | worst quarter of regions ≤ −5.0 | −9.50 | *numerically met, uninterpretable: see below* |
| P2 | ρ(effect, catch-all share) < 0 | −0.269 | *sign as predicted; descriptive* |

**Pre-registered branch: P0 ⛔ → direction G closes.** Not reopened with a different statistic.

## What the null says, which is the useful part

- **Tile sampling alone produces region "effects" with a spread of ~6 IoU points** (null median 6.06) at
  OpenEarthMap val's 1–14 tiles per region. The observed spread, 6.37, is inside that.
- Read as variance components (descriptive, not pre-registered): a true between-region spread of at most
  about √(6.37² − 6.06²) ≈ **2 IoU points** is consistent with these data. Whatever geographic disparity SAM 3
  has on OEM, it is small next to the noise of a per-region score.
- ⛔ **So P1's −9.50 is not a finding**: a worst quarter that bad is what reshuffled tiles produce too. Any
  per-region or per-country OEM val number is mostly sampling noise, which is the same lesson as direction B
  (scenes are few, tiles inside them are not independent).

## Why not re-run on the 3000-tile train split

The branch table says the direction closes. A train-split run would be a new pre-registration, and the
pilot gives no reason to spend it: an effect of ≤ ~2 points sd, if real, would be a small result about one
model on one benchmark, below the size of the effects this project already reports with stronger designs.

## What was learned on the way

- ⭐ **A raw per-region IoU is confounded by class mix** (synthetic: flags class mix alone in 100% of
  draws). Direct standardisation fixes it (0%). Any future per-region evaluation needs this.
- ⛔ My expected region count (73) came from a note, not from the rule. Caught by G1 before any outcome.
