# Certification kill test — potsdam_coninfer

`/home/priyanshu/outputs/coninfer_potsdam_full/cache` · 2016 tiles · 14 scenes · hold out 3 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **47.32** (expected 47.31) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.256 | ε=0.1 | 5 | 1.00 | 0.630 |
| PIX, random-tile split | pooled precision | 0.271 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.283 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.141 | δ+ε=0.30 | 5 | 1.00 | 0.560 |
| SCENE | per new scene | 0.053 | δ+ε=0.30 | 5 | 1.00 | 0.000 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| impervious_surface | 0.435 | 0.470 | 0.425 | 0.184 | 0.070 | 1.00/1.00/1.00 | 0.776/0.560/0.000 | — / — / — |
| building | 0.000 | 0.000 | 0.058 | 0.118 | 0.058 | 1.00/1.00/1.00 | 0.630/0.630/0.628 | — / — / — |
| low_vegetation | 0.065 | 0.005 | 0.058 | 0.032 | 0.000 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| tree | 0.475 | 0.425 | 0.492 | 0.189 | 0.063 | 1.00/1.00/1.00 | 0.377/0.405/0.000 | — / — / — |
| car | 0.305 | 0.455 | 0.382 | 0.183 | 0.075 | 1.00/1.00/1.00 | 0.693/0.744/0.000 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
