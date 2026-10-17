# Certification kill test — dlrsd_sam3

`/home/priyanshu/outputs/dlrsd_full/cache` · 2100 tiles · 2100 scenes · hold out 420 scenes × 200 splits · α=0.2 δ=0.2 ε=0.1 · seed 0

G2 published-τ mIoU from the cache: **37.89** (expected 37.89) → ✅

## Cache-level rates (mean over rated classes)

| arm | claim | measured miss rate | nominal | classes rated | certified frac | median held-out recall |
|---|---|---|---|---|---|---|
| PIX, scene split | pooled precision | 0.337 | ε=0.1 | 17 | 1.00 | 0.175 |
| PIX, random-tile split | pooled precision | 0.329 | ε=0.1 | 17 | | |
| PIX vs scene claim | per new scene | 0.058 | δ+ε=0.30 | 17 | | |
| TILE | per new tile | 0.110 | δ+ε=0.30 | 17 | 1.00 | 0.484 |
| SCENE | per new scene | 0.110 | δ+ε=0.30 | 17 | 1.00 | 0.484 |

## Per class

| class | PIX V_pool | PIX rnd V_pool | PIX V_scene | TILE V_tile | SCENE V_scene | cert PIX/TILE/SCENE | recall PIX/TILE/SCENE | lever-1 V_pool / V_scene / recall |
|---|---|---|---|---|---|---|---|---|
| airplane | 0.455 | 0.490 | 0.021 | 0.045 | 0.045 | 1.00/1.00/1.00 | 0.942/0.975/0.975 | — / — / — |
| bare soil | 0.370 | 0.430 | 0.005 | 0.185 | 0.185 | 1.00/1.00/1.00 | 0.005/0.204/0.204 | — / — / — |
| buildings | 0.295 | 0.260 | 0.013 | 0.185 | 0.185 | 1.00/1.00/1.00 | 0.002/0.865/0.865 | — / — / — |
| cars | 0.440 | 0.470 | 0.227 | 0.186 | 0.186 | 1.00/1.00/1.00 | 0.768/0.715/0.715 | — / — / — |
| chaparral | 0.000 | 0.000 | 0.001 | 0.001 | 0.001 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| court | 0.460 | 0.460 | 0.019 | 0.024 | 0.024 | 1.00/1.00/1.00 | 0.473/0.473/0.473 | — / — / — |
| dock | 0.405 | 0.420 | 0.012 | 0.040 | 0.040 | 1.00/1.00/1.00 | 0.690/0.771/0.771 | — / — / — |
| field | 0.395 | 0.395 | 0.005 | 0.187 | 0.187 | 1.00/1.00/1.00 | 0.000/0.096/0.096 | — / — / — |
| grass | 0.440 | 0.455 | 0.218 | 0.188 | 0.188 | 1.00/1.00/1.00 | 0.286/0.255/0.255 | — / — / — |
| mobile home | 0.000 | 0.000 | 0.013 | 0.013 | 0.013 | 1.00/1.00/1.00 | 0.000/0.000/0.000 | — / — / — |
| pavement | 0.470 | 0.435 | 0.275 | 0.185 | 0.185 | 1.00/1.00/1.00 | 0.878/0.753/0.753 | — / — / — |
| sand | 0.515 | 0.440 | 0.026 | 0.080 | 0.080 | 1.00/1.00/1.00 | 0.454/0.548/0.548 | — / — / — |
| sea | 0.175 | 0.170 | 0.001 | 0.048 | 0.048 | 1.00/1.00/1.00 | 0.000/0.540/0.540 | — / — / — |
| ship | 0.000 | 0.000 | 0.002 | 0.002 | 0.002 | 1.00/1.00/1.00 | 0.171/0.171/0.171 | — / — / — |
| tanks | 0.525 | 0.415 | 0.008 | 0.123 | 0.123 | 1.00/1.00/1.00 | 0.264/0.484/0.484 | — / — / — |
| trees | 0.410 | 0.390 | 0.128 | 0.186 | 0.186 | 1.00/1.00/1.00 | 0.175/0.313/0.313 | — / — / — |
| water | 0.370 | 0.370 | 0.005 | 0.187 | 0.187 | 1.00/1.00/1.00 | 0.045/0.732/0.732 | — / — / — |

A class is *rated* in an arm when that arm certifies it in ≥ 20 of 200 splits. The scorecard across caches is `scripts/certify_score.py`.
