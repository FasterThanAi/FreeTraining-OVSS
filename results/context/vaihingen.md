# Context padding: ctx_vaihingen

17 source images, window 1024, box order xy, catch-all ['clutter'].

| arm | mIoU | catch-all-excluded |
|---|---|---|
| a  the tile (published) | 60.75 | 71.62 |
| b  tile, mirror-padded | 57.40 | 67.92 |
| c  real context | 63.54 | 75.13 |

| comparison | Δ mIoU | Δ excluded | 95% CI (bootstrap over source images) | images where it wins |
|---|---|---|---|---|
| c − a | **+2.79** | +3.51 | [+1.16, +4.20] | 15/17 |
| c − b | **+6.14** | +7.21 | [+4.76, +7.47] | 17/17 |
| b − a | **-3.35** | -3.70 | [-4.89, -1.98] | 3/17 |

| class | a | b | c | c − a | c − b | b − a |
|---|---|---|---|---|---|---|
| road | 75.99 | 69.76 | 77.80 | +1.80 | +8.04 | -6.23 |
| building | 87.21 | 83.68 | 90.34 | +3.12 | +6.65 | -3.53 |
| grass | 52.09 | 46.41 | 59.32 | +7.23 | +12.91 | -5.68 |
| tree | 74.16 | 72.84 | 77.05 | +2.89 | +4.21 | -1.32 |
| car | 68.67 | 66.93 | 71.16 | +2.49 | +4.23 | -1.74 |
| clutter | 6.37 | 4.78 | 5.59 | -0.79 | +0.81 | -1.60 |
