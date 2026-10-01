# Where does context act inside SAM 3? Presence vs dense evidence

2016 tiles, τ 0.1, catch-all `clutter`; scored on the stride-2 grid of each tile (132,120,576 px).

## Gates

- ground truth, tile cache vs context cache: **0** disagreeing px
- recombining the tile run's own parts: **433** argmax changes of 132,120,576 (0.000%)
- every arm scores all **122,664,354** labelled px (asserted)
- tiles skipped for an odd offset: 0; class maps with S_pres = 0: 0

## The four arms

| arm | dense from | presence from | mIoU | catch-all-excluded |
|---|---|---|---|---|
| a | tile | tile | 57.87 | 66.05 |
| P1 | tile | ctx | 52.62 | 60.08 |
| P2 | ctx | tile | 59.48 | 68.14 |
| c | ctx | ctx | 62.07 | 71.10 |

## Decomposition of c − a

| | added first | added second | **Shapley** | share |
|---|---|---|---|---|
| presence | -5.25 (P1 − a) | +2.59 (c − P2) | **-1.33** | -32% |
| dense evidence | +1.61 (P2 − a) | +9.45 (c − P1) | **+5.53** | 132% |
| interaction | | | +7.84 | |
| **total c − a** | | | **+4.20** | |

## Per class IoU

| class | a | P1 | P2 | c | presence (Shapley) | dense (Shapley) |
|---|---|---|---|---|---|---|
| road | 73.70 | 71.98 | 69.92 | 73.81 | +1.08 | -0.98 |
| building | 84.84 | 80.44 | 87.82 | 88.91 | -1.65 | +5.73 |
| grass | 57.27 | 56.73 | 61.02 | 63.90 | +1.17 | +5.46 |
| tree | 37.62 | 41.13 | 42.40 | 47.95 | +4.53 | +5.80 |
| car | 76.83 | 50.12 | 79.54 | 80.95 | -12.65 | +16.77 |
| clutter | 16.97 | 15.34 | 16.18 | 16.91 | -0.45 | +0.39 |

## Presence itself: tile vs context window

Mean S_pres over tiles, split by whether the class is in the tile's ground truth.

| class | present: tile | present: context | absent: tile | absent: context |
|---|---|---|---|---|
| road | 0.595 | 0.751 | 0.157 | 0.549 |
| building | 0.500 | 0.697 | 0.039 | 0.275 |
| grass | 0.683 | 0.874 | 0.171 | 0.542 |
| tree | 0.482 | 0.746 | 0.067 | 0.401 |
| car | 0.942 | 0.995 | 0.164 | 0.635 |
| clutter | 0.100 | 0.135 | 0.043 | 0.069 |
