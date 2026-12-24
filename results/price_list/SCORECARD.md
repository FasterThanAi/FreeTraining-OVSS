# The price list — scorecard (prereg/predict_price_list.md)

PRICE = labelled calibration tiles SegEarth-OV3 needs (lever 1) to match a label-free choice on the same tiles.

| item | dataset | gain of the free choice (land cover) | lever 1 with 200 tiles | PRICE | per draw |
|---|---|---|---|---|---|
| P-ctx | potsdam | +5.04 | +0.73 | **>200** | >200, >200, >200 |
| V-ctx | vaihingen | +3.51 | +2.16 | **>200** | >200, >200, >200 |
| U-word | uavid | +4.30 | +1.02 | **>200** | >200, >200, >200 |

## Predictions

| | prediction | |
|---|---|---|
| Q1 ⭐ | PRICE(P-ctx) > 200 | ✅ |
| Q2 | PRICE(V-ctx) > 200 | ✅ |
| Q3 | PRICE(U-word) > 200 | ✅ |
| Q4 | every priced item > 116 (dearest positive published step ≤ 200) | ✅ 3 of 3 scored |

**Branch:** Q1–Q3 hold → headline: a published method step is worth a median of 12 labelled tiles; the free choices are each worth more than 200.
