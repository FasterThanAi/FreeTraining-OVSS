# Certification kill test — potsdam_sam3

`/home/priyanshu/outputs/potsdam_full/cache` · 2016 tiles · 14 scenes · hold out 3 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **57.87** (expected 57.87) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.297 | ε=0.1 | 5 | 1.00 | 0.911 |
| PIX, random-tile split | pooled precision | 0.282 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.308 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.159 | δ+ε=0.30 | 5 | 1.00 | 0.717 |
| SCENE | per new scene | 0.042 | δ+ε=0.30 | 5 | 1.00 | 0.498 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| road | 0.515 | 0.475 | 0.387 | 0.185 | 0.070 | 1.00/1.00/1.00 | 0.911/0.717/0.498 | — / — / — |
| building | 0.000 | 0.000 | 0.000 | 0.151 | 0.000 | 1.00/1.00/1.00 | 0.932/0.932/0.932 | — / — / — |
| grass | 0.555 | 0.495 | 0.612 | 0.181 | 0.003 | 1.00/1.00/1.00 | 0.406/0.387/0.295 | — / — / — |
| tree | 0.000 | 0.000 | 0.058 | 0.093 | 0.058 | 1.00/1.00/1.00 | 0.394/0.394/0.283 | — / — / — |
| car | 0.415 | 0.440 | 0.485 | 0.187 | 0.077 | 1.00/1.00/1.00 | 0.964/0.944/0.882 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
