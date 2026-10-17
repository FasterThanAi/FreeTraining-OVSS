# Certification kill test — uavid_sam3

`/home/priyanshu/outputs/uavid_train_full/cache` · 200 tiles · 20 scenes · hold out 4 scenes × 200 splits · α=0.1 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **56.48** (expected 56.48) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.346 | ε=0.1 | 6 | 1.00 | 0.570 |
| PIX, random-tile split | pooled precision | 0.266 | ε=0.1 | 6 | | |
| PIX vs scene claim | per new scene | 0.343 | δ+ε=0.30 | 6 | | |
| TILE | per new tile | 0.159 | δ+ε=0.30 | 6 | 1.00 | 0.360 |
| SCENE | per new scene | 0.119 | δ+ε=0.30 | 6 | 0.73 | 0.015 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| building | 0.255 | 0.045 | 0.489 | 0.167 | 0.071 | 1.00/1.00/1.00 | 0.971/0.948/0.725 | 0.000 / 0.113 / 0.957 |
| road | 0.405 | 0.435 | 0.310 | 0.157 | 0.020 | 1.00/1.00/1.00 | 0.731/0.423/0.029 | 0.700 / 0.525 / 0.824 |
| car | 0.520 | 0.420 | 0.569 | 0.159 | 0.293 | 1.00/1.00/0.20 | 0.613/0.555/0.000 | 1.000 / 0.925 / 0.675 |
| tree | 0.400 | 0.315 | 0.485 | 0.164 | 0.250 | 1.00/1.00/0.20 | 0.526/0.259/0.000 | 0.200 / 0.400 / 0.544 |
| vegetation | 0.385 | 0.380 | 0.115 | 0.169 | 0.028 | 1.00/1.00/1.00 | 0.000/0.001/0.000 | 1.000 / 1.000 / 0.907 |
| human | 0.110 | 0.000 | 0.092 | 0.138 | 0.054 | 1.00/1.00/1.00 | 0.304/0.298/0.065 | 0.100 / 0.062 / 0.323 |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
