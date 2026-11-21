# CPR-SAM3 vs SegEarth-OV3 — potsdam (prereg/predict_audit_wave2.md)

2016 evaluation tiles; published family `evidence_max_presence_vote`; land cover = catch-all excluded.

## Gates

- G0-C: CPR's `official` map agrees with SegEarth-OV3 rung A on 99.957% of labelled grid px; full mIoU 57.87 vs 57.87 → ✅
- G1-C: final prediction = stored family map → ✅
- G2-C: CPR-pub full mIoU, all tiles: **60.18**
- G3-C: ground truth identical on every tile ✅

## Pairs (land cover, mean of draws, 95% scene interval)

| a − b | Δ | interval | per draw | survives (≥ +0.5, CI > 0) |
|---|---|---|---|---|
| CPR-pub − SegEarth-OV3 A | +2.24 | [+1.80, +2.68] | +2.18, +2.18, +2.36 | ✅ |
| CPR-pub − SegEarth-OV3 C | -4.07 | [-5.11, -3.03] | -3.76, -3.83, -4.63 | — |
| CPR-cal − SegEarth-OV3 A | +2.22 | [+1.78, +2.65] | +2.18, +2.11, +2.36 | ✅ |
| CPR-cal − SegEarth-OV3 C | -4.10 | [-5.13, -3.06] | -3.76, -3.90, -4.63 | — |
| CPR-cal − CPR-pub | -0.02 | [-0.04, -0.00] | +0.00, -0.07, +0.00 | — |
| SegEarth-OV3 C − A (both levers) | +6.31 | [+5.35, +7.27] | +5.94, +6.01, +6.99 | ✅ |

## Per draw

| seed | family chosen on calibration | base A | base C | CPR-pub | CPR-cal | (full: A / C / pub / cal) |
|---|---|---|---|---|---|---|
| 0 | `evidence_max_presence_vote` | 66.00 | 71.94 | 68.18 | 68.18 | 57.89 / 62.33 / 60.15 / 60.15 |
| 1 | `evidence_max_direct_vote` | 66.29 | 72.30 | 68.47 | 68.40 | 58.20 / 62.79 / 60.38 / 60.14 |
| 2 | `evidence_max_presence_vote` | 65.66 | 72.65 | 68.02 | 68.02 | 57.33 / 62.84 / 59.69 / 59.69 |

## Per class IoU (draw 0)

| class | base A | base C | CPR-pub | CPR-cal |
|---|---|---|---|---|
| road | 73.68 | 75.20 | 76.63 | 76.63 |
| building | 84.11 | 81.17 | 85.62 | 85.62 |
| grass | 57.51 | 62.24 | 59.40 | 59.40 |
| tree | 37.01 | 57.59 | 39.79 | 39.79 |
| car | 77.69 | 83.49 | 79.47 | 79.47 |
| clutter *(catch-all)* | 17.35 | 14.26 | 20.01 | 20.01 |

## Transduction (published family, all tiles)

own-half bank 68.71 vs other-half bank 68.81 land cover: **-0.10** [-0.41, +0.20] over 14 scenes (full 60.51 vs 60.60).
