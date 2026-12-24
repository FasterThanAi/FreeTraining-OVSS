# Certification kill test — uavid_sam3

`/home/priyanshu/outputs/uavid_train_full/cache` · 200 tiles · 20 scenes · hold out 4 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **56.48** (expected 56.48) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.162 | ε=0.1 | 6 | 1.00 | 0.604 |
| PIX, random-tile split | pooled precision | 0.142 | ε=0.1 | 6 | | |
| PIX vs scene claim | per new scene | 0.148 | δ+ε=0.30 | 6 | | |
| TILE | per new tile | 0.140 | δ+ε=0.30 | 6 | 1.00 | 0.554 |
| SCENE | per new scene | 0.047 | δ+ε=0.30 | 6 | 1.00 | 0.304 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| building | 0.000 | 0.000 | 0.056 | 0.103 | 0.056 | 1.00/1.00/1.00 | 0.971/0.971/0.950 | — / — / — |
| road | 0.410 | 0.470 | 0.338 | 0.155 | 0.043 | 1.00/1.00/1.00 | 0.869/0.582/0.035 | — / — / — |
| car | 0.065 | 0.000 | 0.237 | 0.155 | 0.055 | 1.00/1.00/1.00 | 0.682/0.659/0.582 | — / — / — |
| tree | 0.000 | 0.000 | 0.049 | 0.132 | 0.049 | 1.00/1.00/1.00 | 0.526/0.526/0.525 | — / — / — |
| vegetation | 0.385 | 0.380 | 0.115 | 0.169 | 0.028 | 1.00/1.00/1.00 | 0.000/0.001/0.000 | — / — / — |
| human | 0.110 | 0.000 | 0.092 | 0.128 | 0.051 | 1.00/1.00/1.00 | 0.304/0.304/0.083 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
