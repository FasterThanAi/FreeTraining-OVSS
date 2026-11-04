# Price interpolation sensitivity (review v5, point 2)

Gate: every recorded price recomputed from its stored curve with `label_value.lev` (exact).

| rule | positive steps | <= 200 | median of reachable | in [0, 5) | below 1 |
|---|---|---|---|---|---|
| recorded: linear on [0, 5], log-linear after | 22 | 17 | 4.6 | 9 | 2 |
| linear in n everywhere | 22 | 17 | 4.6 | 9 | 2 |
| linear in log(1 + n) everywhere | 22 | 17 | 4.2 | 9 | 3 |
| no interpolation (upper bracket) | 22 | 17 | 5.0 | 0 | 0 |

Prices in the first interval [0, 5): 9. Largest change of a reachable price: linear in n everywhere 4.0, linear in log(1 + n) everywhere 1.1, no interpolation (upper bracket) 89.3 tiles.

| dataset | step | recorded | linear | log(1+n) | upper bracket |
|---|---|---|---|---|---|
| loveda | MaskCLIP-pub -> SCLIP-pub | 8.6 | 8.9 | 8.7 | 10.0 |
| loveda | SCLIP-pub -> GEM-pub | 4.6 | 4.6 | 4.2 | 5.0 |
| loveda | GEM-pub -> ClearCLIP | 0.5 | 0.5 | 0.2 | 5.0 |
| loveda | NACLIP -> SegEarth-OV | 18.3 | 19.9 | 18.4 | 25.0 |
| loveda | SegEarth-OV -> ConInfer | 14.4 | 16.0 | 14.5 | 25.0 |
| potsdam | MaskCLIP-pub -> SCLIP-pub | >200 | >200 | >200 | >200 |
| potsdam | GEM-pub -> ClearCLIP | 110.7 | 114.7 | 110.7 | 200.0 |
| potsdam | NACLIP -> SegEarth-OV | >200 | >200 | >200 | >200 |
| potsdam | SegEarth-OV -> ConInfer | 56.0 | 58.1 | 56.0 | 100.0 |
| potsdam | SegEarth-OV3 -> ProC-SAM3 | 61.9 | 65.4 | 62.0 | 100.0 |
| vaihingen | MaskCLIP-pub -> SCLIP-pub | 3.5 | 3.5 | 2.5 | 5.0 |
| vaihingen | GEM-pub -> ClearCLIP | 2.7 | 2.7 | 1.7 | 5.0 |
| vaihingen | ClearCLIP -> NACLIP | 2.2 | 2.2 | 1.2 | 5.0 |
| vaihingen | NACLIP -> SegEarth-OV | 0.9 | 0.9 | 0.4 | 5.0 |
| uavid | MaskCLIP-pub -> SCLIP-pub | 3.4 | 3.4 | 2.4 | 5.0 |
| uavid | SCLIP-pub -> GEM-pub | 4.5 | 4.5 | 4.1 | 5.0 |
| uavid | GEM-pub -> ClearCLIP | 6.9 | 7.4 | 7.0 | 10.0 |
| uavid | ClearCLIP -> NACLIP | 1.6 | 1.6 | 0.7 | 5.0 |
| uavid | NACLIP -> SegEarth-OV | >200 | >200 | >200 | >200 |
| dlrsd | MaskCLIP -> SCLIP | >200 | >200 | >200 | >200 |
| dlrsd | SCLIP -> GEM | 42.1 | 43.8 | 42.1 | 50.0 |
| dlrsd | NACLIP -> SegEarth-OV | >200 | >200 | >200 | >200 |
