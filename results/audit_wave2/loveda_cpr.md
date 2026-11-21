# CPR-SAM3 vs SegEarth-OV3 — loveda (prereg/predict_audit_wave2.md)

1669 evaluation tiles; published family `evidence_max_schema_route`; land cover = catch-all excluded.

## Gates

- G0-C: CPR's `official` map agrees with SegEarth-OV3 rung A on 99.910% of labelled grid px; full mIoU 47.38 vs 47.37 → ✅
- G1-C: final prediction = stored family map → ✅
- G2-C: CPR-pub full mIoU, all tiles: **49.62**
- G3-C: ground truth identical on every tile ✅

## Pairs (land cover, mean of draws, 95% scene interval)

| a − b | Δ | interval | per draw | survives (≥ +0.5, CI > 0) |
|---|---|---|---|---|
| CPR-pub − SegEarth-OV3 A | +2.49 | [+1.76, +3.22] | +2.52, +2.38, +2.56 | ✅ |
| CPR-pub − SegEarth-OV3 C | +0.29 | [-0.27, +0.84] | +0.30, +0.27, +0.29 | — |
| CPR-cal − SegEarth-OV3 A | +2.49 | [+1.76, +3.22] | +2.52, +2.38, +2.56 | ✅ |
| CPR-cal − SegEarth-OV3 C | +0.29 | [-0.27, +0.84] | +0.30, +0.27, +0.29 | — |
| CPR-cal − CPR-pub | +0.00 | [+0.00, +0.00] | +0.00, +0.00, +0.00 | — |
| SegEarth-OV3 C − A (both levers) | +2.20 | [+1.09, +3.32] | +2.22, +2.11, +2.28 | ✅ |

## Per draw

| seed | family chosen on calibration | base A | base C | CPR-pub | CPR-cal | (full: A / C / pub / cal) |
|---|---|---|---|---|---|---|
| 0 | `evidence_max_schema_route` | 47.88 | 50.10 | 50.40 | 50.40 | 47.58 / 48.77 / 49.84 / 49.84 |
| 1 | `evidence_max_schema_route` | 47.84 | 49.95 | 50.23 | 50.23 | 47.47 / 49.35 / 49.61 / 49.61 |
| 2 | `evidence_max_schema_route` | 47.33 | 49.61 | 49.89 | 49.89 | 47.14 / 48.87 / 49.43 / 49.43 |

## Per class IoU (draw 0)

| class | base A | base C | CPR-pub | CPR-cal |
|---|---|---|---|---|
| background *(catch-all)* | 45.79 | 40.79 | 46.47 | 46.47 |
| building | 63.89 | 64.80 | 64.16 | 64.16 |
| road | 53.75 | 53.85 | 54.79 | 54.79 |
| water | 51.44 | 62.80 | 59.37 | 59.37 |
| barren | 35.89 | 36.55 | 37.68 | 37.68 |
| forest | 33.82 | 36.55 | 36.84 | 36.84 |
| agricultural | 48.46 | 46.06 | 49.55 | 49.55 |

## Transduction (published family, all tiles)

own-half bank 49.74 vs other-half bank 49.81 land cover: **-0.07** [-0.26, +0.11] over 17 scenes (full 49.21 vs 49.28).
