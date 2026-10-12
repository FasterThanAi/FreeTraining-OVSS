# Which LoveDA classes exist in the source datasets

Map: `configs/crossdata_loveda.json`. Shares are of each dataset's labelled pixels. Tile frequency: % of tiles with ≥1 pixel of the class (and with ≥5% of the tile).

## The datasets

| dataset | tiles | labelled pixels | ignored (ambiguous) | ground size of a pixel |
|---|---|---|---|---|
| potsdam | 2016 | 490,655,997 | 22.22% | 0.050 m on the cache grid (0.05 m native) |
| vaihingen | 742 | 176,543,274 | 22.00% | 0.090 m on the cache grid (0.09 m native) |
| dlrsd | 2100 | 137,625,600 | 24.10% | 0.305 m on the cache grid (0.3048 m native) |
| uavid | 270 | 143,424,000 | 15.98% | 0.200 m on the cache grid (0.05 m native) |

## Each LoveDA class in each source

Cell: present? · pixel share · tile frequency (≥5% of tile) · from which source classes.

| LoveDA class | potsdam | vaihingen | dlrsd | uavid | all sources | in how many |
|---|---|---|---|---|---|---|
| **background** | ✅ 4.29% · 72.9% (16.1%) · clutter | ✅ 0.81% · 9.8% (3.4%) · clutter | ✅ 0.33% · 4.8% (2.1%) · airplane | ✅ 17.31% · 100.0% (91.9%) · background | 47,731,862 px · 6.41% of training px | 4 of 4 |
| **building** | ✅ 24.91% · 75.2% (64.4%) · building | ✅ 26.61% · 97.2% (91.8%) · building | ✅ 11.98% · 38.8% (33.5%) · buildings, mobile home | ✅ 29.84% · 99.6% (95.6%) · building | 228,481,503 px · 30.70% of training px | 4 of 4 |
| **road** | ✅ 31.38% · 95.1% (86.2%) · road | ✅ 27.77% · 97.8% (92.5%) · road | ✅ 24.87% · 63.4% (58.0%) · pavement | ✅ 11.94% · 99.6% (77.0%) · road | 254,357,236 px · 34.17% of training px | 4 of 4 |
| **water** | ⛔ absent | ⛔ absent | ✅ 7.14% · 14.7% (14.6%) · sea, water | ⛔ absent | 9,826,455 px · 1.32% of training px | 1 of 4 |
| **barren** | ⛔ absent | ⛔ absent | ✅ 14.14% · 47.3% (43.2%) · bare soil, sand | ⛔ absent | 19,463,783 px · 2.61% of training px | 1 of 4 |
| **forest** | ✅ 17.20% · 85.0% (65.6%) · tree | ✅ 22.82% · 99.1% (86.5%) · tree | ✅ 12.78% · 48.6% (40.3%) · trees | ✅ 24.93% · 100.0% (99.6%) · tree | 178,051,201 px · 23.92% of training px | 4 of 4 |
| **agricultural** | ⛔ absent | ⛔ absent | ✅ 4.65% · 4.9% (4.9%) · field | ⛔ absent | 6,406,008 px · 0.86% of training px | 1 of 4 |

"% of training px" is the share among all pixels that are used for training (ignored pixels excluded), before the per-dataset balancing in the sampler.

⚠️ Approximate mappings: `road`: Potsdam/Vaihingen 'road' is ISPRS 'impervious surfaces': roads AND car parks, pavements; `pavement`: DLRSD 'pavement' includes car parks and paved yards, not only roads; `sand`: beach sand; LoveDA 'barren' is bare soil and unpaved ground; `mobile home`: trailer parks; small buildings; `tree`: single trees and tree rows at 5-9 cm, where LoveDA 'forest' is wooded areas at 0.3 m; `airplane`: aircraft on airport aprons; LoveDA has no airport class

## Each source's own classes

**potsdam**

| class | → LoveDA | pixels | share | tile frequency |
|---|---|---|---|---|
| road | road | 153,976,142 | 31.38% | 95.1% |
| building | building | 122,225,020 | 24.91% | 75.2% |
| grass | ignore | 101,226,664 | 20.63% | 90.3% |
| tree | forest | 84,406,481 | 17.20% | 85.0% |
| car | ignore | 7,785,415 | 1.59% | 57.3% |
| clutter | background | 21,036,275 | 4.29% | 72.9% |

**vaihingen**

| class | → LoveDA | pixels | share | tile frequency |
|---|---|---|---|---|
| road | road | 49,020,907 | 27.77% | 97.8% |
| building | building | 46,973,167 | 26.61% | 97.2% |
| grass | ignore | 37,190,554 | 21.07% | 98.2% |
| tree | forest | 40,293,813 | 22.82% | 99.1% |
| car | ignore | 1,642,754 | 0.93% | 73.0% |
| clutter | background | 1,422,079 | 0.81% | 9.8% |

**dlrsd**

| class | → LoveDA | pixels | share | tile frequency |
|---|---|---|---|---|
| airplane | background | 448,066 | 0.33% | 4.8% |
| bare soil | barren | 14,957,125 | 10.87% | 35.9% |
| buildings | building | 13,979,440 | 10.16% | 34.0% |
| cars | ignore | 3,650,472 | 2.65% | 42.7% |
| chaparral | ignore | 3,026,039 | 2.20% | 5.5% |
| court | ignore | 1,789,456 | 1.30% | 5.0% |
| dock | ignore | 908,702 | 0.66% | 4.8% |
| field | agricultural | 6,406,008 | 4.65% | 4.9% |
| grass | ignore | 20,581,511 | 14.95% | 46.5% |
| mobile home | building | 2,507,209 | 1.82% | 4.9% |
| pavement | road | 34,230,567 | 24.87% | 63.4% |
| sand | barren | 4,506,658 | 3.27% | 13.9% |
| sea | water | 4,225,935 | 3.07% | 4.8% |
| ship | ignore | 2,015,667 | 1.46% | 4.9% |
| tanks | ignore | 1,201,537 | 0.87% | 4.8% |
| trees | forest | 17,590,688 | 12.78% | 48.6% |
| water | water | 5,600,520 | 4.07% | 9.9% |

**uavid**

| class | → LoveDA | pixels | share | tile frequency |
|---|---|---|---|---|
| background | background | 24,825,442 | 17.31% | 100.0% |
| building | building | 42,796,667 | 29.84% | 99.6% |
| road | road | 17,129,620 | 11.94% | 99.6% |
| car | ignore | 2,892,347 | 2.02% | 97.0% |
| tree | forest | 35,760,219 | 24.93% | 100.0% |
| low vegetation | ignore | 19,834,155 | 13.83% | 100.0% |
| human | ignore | 185,550 | 0.13% | 86.7% |

## LoveDA itself — a description of the TEST set, never used for training or fitting

| class | pixel share | tile frequency (≥5% of tile) |
|---|---|---|
| background | 36.10% | 98.7% (88.6%) |
| building | 7.21% | 65.2% (36.4%) |
| road | 4.67% | 75.4% (32.0%) |
| water | 11.71% | 84.8% (48.5%) |
| barren | 4.36% | 43.2% (25.0%) |
| forest | 7.37% | 71.5% (41.3%) |
| agricultural | 28.58% | 76.8% (67.4%) |

✅ Every LoveDA class has training pixels in at least one source.
⚠️ Present in only ONE source: water, barren, agricultural (dlrsd, dlrsd, dlrsd). What the student learns about these comes from a single sensor and region.
