# Certification kill test — vaihingen_sam3

`/home/priyanshu/outputs/vaihingen_full/cache` · 398 tiles · 17 scenes · hold out 3 scenes × 200 splits · α=0.1 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **60.75** (expected 60.75) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.411 | ε=0.1 | 5 | 1.00 | 0.800 |
| PIX, random-tile split | pooled precision | 0.393 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.373 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.175 | δ+ε=0.30 | 5 | 1.00 | 0.774 |
| SCENE | per new scene | 0.066 | δ+ε=0.30 | 4 | 0.80 | 0.002 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| road | 0.370 | 0.455 | 0.267 | 0.177 | 0.062 | 1.00/1.00/1.00 | 0.843/0.807/0.714 | 0.500 / 0.250 / 0.867 |
| building | 0.520 | 0.445 | 0.600 | 0.181 | 0.065 | 1.00/1.00/1.00 | 0.970/0.917/0.809 | 0.000 / 0.117 / 0.953 |
| grass | 0.205 | 0.155 | 0.127 | 0.177 | 0.073 | 1.00/1.00/1.00 | 0.000/0.238/0.000 | 1.000 / 0.933 / 0.640 |
| tree | 0.450 | 0.475 | 0.357 | 0.166 | 0.063 | 1.00/1.00/1.00 | 0.688/0.286/0.002 | 1.000 / 0.800 / 0.886 |
| car | 0.510 | 0.435 | 0.517 | 0.172 | — | 1.00/1.00/0.00 | 0.800/0.774/0.000 | 0.800 / 0.533 / 0.882 |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
