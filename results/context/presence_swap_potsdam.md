# ⛔ VOID -- do not quote. Superseded by the re-run.

This report was produced by a version of `scripts/presence_swap.py` that RESET its confusion tables
on every tile, so each arm scored only the LAST tile (gate G2 failed: arm a read 32.46 against
57.87). Fixed in the commit that adds this note; the test now fails on the old code.

---

# Where does context act inside SAM 3? Presence vs dense evidence

2016 tiles, τ 0.1, catch-all `clutter`; scored on the stride-2 grid of each tile (132,120,576 px).

## Gates

- ground truth, tile cache vs context cache: **0** disagreeing px
- recombining the tile run's own parts: **433** argmax changes of 132,120,576 (0.000%)
- tiles skipped for an odd offset: 0; class maps with S_pres = 0: 0

## The four arms

| arm | dense from | presence from | mIoU | catch-all-excluded |
|---|---|---|---|---|
| a | tile | tile | 32.46 | 35.65 |
| P1 | tile | ctx | 35.69 | 37.03 |
| P2 | ctx | tile | 45.39 | 52.97 |
| c | ctx | ctx | 49.25 | 57.08 |

## Decomposition of c − a

| | added first | added second | **Shapley** | share |
|---|---|---|---|---|
| presence | +3.23 (P1 − a) | +3.86 (c − P2) | **+3.54** | 21% |
| dense evidence | +12.93 (P2 − a) | +13.56 (c − P1) | **+13.24** | 79% |
| interaction | | | +0.63 | |
| **total c − a** | | | **+16.78** | |

## Per class IoU

| class | a | P1 | P2 | c | presence (Shapley) | dense (Shapley) |
|---|---|---|---|---|---|---|
| road | 83.43 | 87.38 | 82.34 | 83.61 | +2.61 | -2.43 |
| building | 0.00 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 |
| grass | 0.00 | 0.00 | nan | nan | +nan | +nan |
| tree | 1.84 | 4.84 | 30.01 | 45.19 | +9.09 | +34.26 |
| car | 92.96 | 92.95 | 99.54 | 99.54 | -0.01 | +6.58 |
| clutter | 16.56 | 29.00 | 15.08 | 17.91 | +7.63 | -6.28 |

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
