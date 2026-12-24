# Certification kill test — loveda_sam3

`/home/priyanshu/outputs/loveda_full_all/cache` · 1669 tiles · 17 scenes · hold out 3 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **47.37** (expected 47.37) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.498 | ε=0.1 | 6 | 0.87 | 0.247 |
| PIX, random-tile split | pooled precision | 0.359 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.435 | δ+ε=0.30 | 6 | | |
| TILE | per new tile | 0.180 | δ+ε=0.30 | 6 | 1.00 | 0.418 |
| SCENE | per new scene | 0.029 | δ+ε=0.30 | 5 | 0.83 | 0.001 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| building | 1.000 | 1.000 | 0.684 | 0.177 | — | 0.20/1.00/0.00 | 0.000/0.434/0.000 | — / — / — |
| road | 0.560 | 0.550 | 0.567 | 0.179 | 0.007 | 1.00/1.00/1.00 | 0.486/0.402/0.005 | — / — / — |
| water | 0.545 | 0.465 | 0.492 | 0.182 | 0.000 | 1.00/1.00/1.00 | 0.659/0.542/0.005 | — / — / — |
| barren | 0.245 | 0.195 | 0.162 | 0.183 | 0.080 | 1.00/1.00/1.00 | 0.007/0.218/0.000 | — / — / — |
| forest | 0.275 | 0.200 | 0.335 | 0.180 | 0.000 | 1.00/1.00/1.00 | 0.003/0.044/0.000 | — / — / — |
| agricultural | 0.365 | 0.385 | 0.370 | 0.181 | 0.057 | 1.00/1.00/1.00 | 0.494/0.542/0.002 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
