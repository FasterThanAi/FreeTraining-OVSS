# Prototype head, end-to-end deployment: vaihingen

Fitted on 344 calibration tiles (6880000 subsampled px); scored tiles: 300.

- alpha = **16**
- C  (both levers):  w [1.76, 0.586, 2.617, 2.114, 0.419, 0.419]  tau [0.0, 0.25, 0.005, 0.15, 0.54, 0.01]
- C' (head + levers): w [0.914, 0.761, 2.285, 0.997, 0.366, 1.727]  tau [0.0, 0.245, 0.0, 0.035, 0.785, 0.0]

## Predicted from the cache (all cached pixels of the scored tiles, stride 2)

| rung | mIoU | catch-all-excluded |
|---|---|---|
| A published tau | 60.91 | 71.82 |
| C both levers | 62.77 | 74.36 |
| C' head + both levers | 65.16 | 75.18 |

**Predicted C' − C = +2.39** (catch-all-excluded +0.82)

| class | A | C | C' | C' − C |
|---|---|---|---|---|
| road | 75.72 | 78.15 | 79.66 | +1.51 |
| building | 87.17 | 87.23 | 87.76 | +0.54 |
| grass | 51.54 | 56.72 | 60.21 | +3.48 |
| tree | 74.74 | 74.55 | 74.26 | -0.29 |
| car | 69.92 | 75.15 | 74.00 | -1.15 |
| clutter | 6.35 | 4.80 | 15.07 | +10.27 |

## Run, in ~/SegEarth-OV-3 (after copying the patched segmentor)

    python eval.py ./configs/cfg_vaihingen_proto_A.py   # predicted 60.91
    python eval.py ./configs/cfg_vaihingen_proto_C.py   # predicted 62.77
    python eval.py ./configs/cfg_vaihingen_proto_Cp.py   # predicted 65.16
