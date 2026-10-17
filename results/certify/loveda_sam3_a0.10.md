# Certification kill test — loveda_sam3

`/home/priyanshu/outputs/loveda_full_all/cache` · 1669 tiles · 17 scenes · hold out 3 scenes × 200 splits · α=0.1 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **47.37** (expected 47.37) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.342 | ε=0.1 | 6 | 0.87 | 0.006 |
| PIX, random-tile split | pooled precision | 0.214 | ε=0.1 | 5 | | |
| PIX vs scene claim | per new scene | 0.268 | δ+ε=0.30 | 6 | | |
| TILE | per new tile | 0.178 | δ+ε=0.30 | 6 | 1.00 | 0.210 |
| SCENE | per new scene | 0.099 | δ+ε=0.30 | 5 | 0.69 | 0.000 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| building | 1.000 | 1.000 | 0.684 | 0.169 | — | 0.20/1.00/0.00 | 0.000/0.154/0.000 | 1.000 / 1.000 / 0.816 |
| road | 0.175 | 0.205 | 0.152 | 0.175 | 0.357 | 1.00/1.00/0.14 | 0.016/0.231/0.000 | 1.000 / 1.000 / 0.693 |
| water | 0.085 | 0.035 | 0.053 | 0.182 | 0.000 | 1.00/1.00/1.00 | 0.005/0.428/0.005 | 1.000 / 0.783 / 0.662 |
| barren | 0.285 | 0.325 | 0.175 | 0.182 | 0.080 | 1.00/1.00/1.00 | 0.007/0.190/0.000 | 1.000 / 1.000 / 0.578 |
| forest | 0.275 | 0.200 | 0.335 | 0.182 | 0.000 | 1.00/1.00/1.00 | 0.003/0.035/0.000 | 1.000 / 1.000 / 0.426 |
| agricultural | 0.235 | 0.305 | 0.210 | 0.177 | 0.058 | 1.00/1.00/1.00 | 0.333/0.471/0.000 | 1.000 / 1.000 / 0.602 |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
