# Certification kill test — potsdam_coninfer

`/home/priyanshu/outputs/coninfer_potsdam_full/cache` · 2016 tiles · 14 scenes · hold out 3 scenes × 200 splits · α=0.1 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **47.32** (expected 47.31) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.133 | ε=0.1 | 5 | 1.00 | 0.395 |
| PIX, random-tile split | pooled precision | 0.120 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.186 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.143 | δ+ε=0.30 | 5 | 1.00 | 0.442 |
| SCENE | per new scene | 0.019 | δ+ε=0.30 | 5 | 1.00 | 0.000 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| impervious_surface | 0.355 | 0.380 | 0.312 | 0.167 | 0.017 | 1.00/1.00/1.00 | 0.425/0.442/0.000 | 1.000 / 1.000 / 0.812 |
| building | 0.110 | 0.000 | 0.212 | 0.186 | 0.063 | 1.00/1.00/1.00 | 0.630/0.617/0.485 | 0.100 / 0.217 / 0.637 |
| low_vegetation | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | 1.000 / 1.000 / 0.771 |
| tree | 0.015 | 0.005 | 0.123 | 0.187 | 0.013 | 1.00/1.00/1.00 | 0.126/0.321/0.000 | 1.000 / 1.000 / 0.494 |
| car | 0.185 | 0.215 | 0.283 | 0.174 | 0.000 | 1.00/1.00/1.00 | 0.395/0.564/0.000 | 1.000 / 1.000 / 0.782 |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
