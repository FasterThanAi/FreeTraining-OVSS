# Certification kill test — potsdam_sam3

`/home/priyanshu/outputs/potsdam_full/cache` · 2016 tiles · 14 scenes · hold out 3 scenes × 200 splits · α=0.1 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **57.87** (expected 57.87) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.445 | ε=0.1 | 5 | 1.00 | 0.626 |
| PIX, random-tile split | pooled precision | 0.416 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.405 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.179 | δ+ε=0.30 | 5 | 1.00 | 0.572 |
| SCENE | per new scene | 0.104 | δ+ε=0.30 | 5 | 0.85 | 0.022 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| road | 0.465 | 0.545 | 0.385 | 0.186 | 0.008 | 1.00/1.00/1.00 | 0.626/0.572/0.011 | 1.000 / 0.883 / 0.898 |
| building | 0.495 | 0.470 | 0.452 | 0.183 | 0.075 | 1.00/1.00/1.00 | 0.931/0.914/0.879 | 0.200 / 0.233 / 0.927 |
| grass | 0.465 | 0.500 | 0.557 | 0.181 | 0.033 | 1.00/1.00/1.00 | 0.222/0.306/0.022 | 1.000 / 1.000 / 0.858 |
| tree | 0.275 | 0.055 | 0.263 | 0.159 | 0.072 | 1.00/1.00/1.00 | 0.394/0.394/0.136 | 0.300 / 0.167 / 0.418 |
| car | 0.525 | 0.510 | 0.367 | 0.188 | 0.333 | 1.00/1.00/0.27 | 0.849/0.916/0.000 | 0.900 / 0.817 / 0.932 |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
