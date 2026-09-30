# Context padding: ctx_potsdam

14 source images, window 1024, box order xy, catch-all ['clutter'].

| arm | mIoU | catch-all-excluded |
|---|---|---|
| a  the tile (published) | 57.87 | 66.05 |
| b  tile, mirror-padded | 54.12 | 62.29 |
| c  real context | 62.07 | 71.11 |

| comparison | Δ mIoU | Δ excluded | 95% CI (bootstrap over source images) | images where it wins |
|---|---|---|---|---|
| c − a | **+4.20** | +5.05 | [+3.49, +4.95] | 14/14 |
| c − b | **+7.95** | +8.82 | [+6.89, +9.05] | 14/14 |
| b − a | **-3.75** | -3.76 | [-4.96, -2.69] | 0/14 |

| class | a | b | c | c − a | c − b | b − a |
|---|---|---|---|---|---|---|
| road | 73.70 | 63.61 | 73.81 | +0.11 | +10.20 | -10.09 |
| building | 84.84 | 78.82 | 88.91 | +4.07 | +10.09 | -6.02 |
| grass | 57.27 | 54.57 | 63.90 | +6.64 | +9.33 | -2.69 |
| tree | 37.62 | 37.30 | 47.96 | +10.33 | +10.66 | -0.32 |
| car | 76.83 | 77.14 | 80.95 | +4.12 | +3.81 | +0.31 |
| clutter | 16.96 | 13.28 | 16.91 | -0.05 | +3.63 | -3.68 |
