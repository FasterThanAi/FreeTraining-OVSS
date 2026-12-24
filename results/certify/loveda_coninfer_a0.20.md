# Certification kill test — loveda_coninfer

`/home/priyanshu/outputs/coninfer_loveda_full/cache` · 1669 tiles · 17 scenes · hold out 3 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **37.00** (expected 36.99) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.153 | ε=0.1 | 6 | 1.00 | 0.000 |
| PIX, random-tile split | pooled precision | 0.147 | ε=0.1 | 6 | | |
| PIX vs scene claim | per new scene | 0.153 | δ+ε=0.30 | 6 | | |
| TILE | per new tile | 0.078 | δ+ε=0.30 | 6 | 1.00 | 0.075 |
| SCENE | per new scene | 0.015 | δ+ε=0.30 | 6 | 1.00 | 0.000 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| building | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| road | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| water | 0.500 | 0.415 | 0.567 | 0.188 | 0.063 | 1.00/1.00/1.00 | 0.681/0.557/0.549 | — / — / — |
| barren | 0.000 | 0.000 | 0.000 | 0.152 | 0.000 | 1.00/1.00/1.00 | 0.000/0.150/0.000 | — / — / — |
| forest | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| agricultural | 0.420 | 0.465 | 0.353 | 0.127 | 0.027 | 1.00/1.00/1.00 | 0.428/0.313/0.000 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
