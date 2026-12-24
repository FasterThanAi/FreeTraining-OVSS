# Certification kill test — vaihingen_sam3

`/home/priyanshu/outputs/vaihingen_full/cache` · 398 tiles · 17 scenes · hold out 3 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **60.75** (expected 60.75) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.257 | ε=0.1 | 5 | 1.00 | 0.904 |
| PIX, random-tile split | pooled precision | 0.195 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.252 | δ+ε=0.30 | 5 | | |
| TILE | per new tile | 0.167 | δ+ε=0.30 | 5 | 1.00 | 0.854 |
| SCENE | per new scene | 0.070 | δ+ε=0.30 | 4 | 0.80 | 0.002 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| road | 0.130 | 0.000 | 0.125 | 0.140 | 0.077 | 1.00/1.00/1.00 | 0.854/0.854/0.754 | — / — / — |
| building | 0.015 | 0.000 | 0.127 | 0.177 | 0.063 | 1.00/1.00/1.00 | 0.975/0.971/0.968 | — / — / — |
| grass | 0.115 | 0.040 | 0.105 | 0.171 | 0.073 | 1.00/1.00/1.00 | 0.000/0.448/0.000 | — / — / — |
| tree | 0.445 | 0.480 | 0.393 | 0.175 | 0.068 | 1.00/1.00/1.00 | 0.904/0.616/0.002 | — / — / — |
| car | 0.580 | 0.455 | 0.512 | 0.172 | 0.667 | 1.00/1.00/0.01 | 0.921/0.862/0.000 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
