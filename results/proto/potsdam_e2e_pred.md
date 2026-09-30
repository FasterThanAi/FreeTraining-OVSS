# Prototype head, end-to-end deployment: potsdam

Fitted on 200 calibration tiles (4000000 subsampled px); scored tiles: 300.

- alpha = **64**
- C  (both levers):  w [0.593, 0.608, 0.691, 3.706, 0.422, 2.569]  tau [0.085, 0.13, 0.06, 0.055, 0.49, 0.06]
- C' (head + levers): w [0.456, 0.949, 0.547, 4.693, 0.456, 1.975]  tau [0.085, 0.07, 0.005, 0.01, 0.49, 0.03]

## Predicted from the cache (all cached pixels of the scored tiles, stride 2)

| rung | mIoU | catch-all-excluded |
|---|---|---|
| A published tau | 58.70 | 66.45 |
| C both levers | 64.27 | 73.80 |
| C' head + both levers | 64.35 | 73.68 |

**Predicted C' − C = +0.08** (catch-all-excluded -0.12)

| class | A | C | C' | C' − C |
|---|---|---|---|---|
| road | 74.44 | 75.46 | 75.64 | +0.18 |
| building | 84.13 | 84.32 | 82.53 | -1.79 |
| grass | 58.34 | 64.26 | 65.17 | +0.91 |
| tree | 38.49 | 62.53 | 63.60 | +1.07 |
| car | 76.84 | 82.41 | 81.46 | -0.95 |
| clutter | 19.96 | 16.63 | 17.70 | +1.07 |

## Run, in ~/SegEarth-OV-3 (after copying the patched segmentor)

    python eval.py ./configs/cfg_potsdam_proto_A.py   # predicted 58.70
    python eval.py ./configs/cfg_potsdam_proto_C.py   # predicted 64.27
    python eval.py ./configs/cfg_potsdam_proto_Cp.py   # predicted 64.35
