# CPR-SAM3 vs SegEarth-OV3 — vaihingen (prereg/predict_audit_wave2.md)

398 evaluation tiles; published family `evidence_max_direct_vote`; land cover = catch-all excluded.

## Gates

- G0-C: CPR's `official` map agrees with SegEarth-OV3 rung A on 99.963% of labelled grid px; full mIoU 60.76 vs 60.75 → ✅
- G1-C: final prediction = stored family map → ✅
- G2-C: CPR-pub full mIoU, all tiles: **62.95**
- G3-C: ground truth identical on every tile ✅

## Pairs (land cover, mean of draws, 95% scene interval)

| a − b | Δ | interval | per draw | survives (≥ +0.5, CI > 0) |
|---|---|---|---|---|
| CPR-pub − SegEarth-OV3 A | +1.62 | [+0.87, +2.38] | +1.62, +1.62, +1.62 | ✅ |
| CPR-pub − SegEarth-OV3 C | -0.90 | [-2.42, +0.63] | -0.48, -1.02, -1.20 | — |
| CPR-cal − SegEarth-OV3 A | +1.62 | [+0.87, +2.38] | +1.62, +1.62, +1.62 | ✅ |
| CPR-cal − SegEarth-OV3 C | -0.90 | [-2.42, +0.63] | -0.48, -1.02, -1.20 | — |
| CPR-cal − CPR-pub | +0.00 | [+0.00, +0.00] | +0.00, +0.00, +0.00 | — |
| SegEarth-OV3 C − A (both levers) | +2.52 | [+1.26, +3.78] | +2.10, +2.64, +2.82 | ✅ |

## Per draw

| seed | family chosen on calibration | base A | base C | CPR-pub | CPR-cal | (full: A / C / pub / cal) |
|---|---|---|---|---|---|---|
| 0 | `evidence_max_direct_vote` | 71.62 | 73.73 | 73.25 | 73.25 | 60.75 / 62.35 / 62.95 / 62.95 |
| 1 | `evidence_max_direct_vote` | 71.62 | 74.27 | 73.25 | 73.25 | 60.75 / 63.22 / 62.95 / 62.95 |
| 2 | `evidence_max_direct_vote` | 71.62 | 74.45 | 73.25 | 73.25 | 60.75 / 62.84 / 62.95 / 62.95 |

## Per class IoU (draw 0)

| class | base A | base C | CPR-pub | CPR-cal |
|---|---|---|---|---|
| road | 76.00 | 78.45 | 78.24 | 78.24 |
| building | 87.21 | 87.41 | 87.30 | 87.30 |
| grass | 52.09 | 57.04 | 56.38 | 56.38 |
| tree | 74.16 | 74.12 | 75.68 | 75.68 |
| car | 68.67 | 71.62 | 68.63 | 68.63 |
| clutter *(catch-all)* | 6.38 | 5.46 | 11.46 | 11.46 |

## Transduction (published family, all tiles)

own-half bank 73.17 vs other-half bank 73.28 land cover: **-0.11** [-0.49, +0.27] over 17 scenes (full 62.77 vs 62.70).
