# LoveDA reassembly by edge matching (context feasibility)

Target `/home/priyanshu/data/loveda/img_dir/val`: 1669 tiles; pool (other splits, context only): 2522 tiles.
Accept rule: mutual best match AND best/second-best < ratio; operating ratio = largest with precision ≥ 0.99 on every control. Feasible iff ≥ 50% of target tiles lie in a complete 2×2 block and ≥ 99% of closed squares are consistent (fixed in the script before this run).

## Control 1 — 400 target tiles cut into 2×2 quadrants, shuffled (scored on the internal seams, whose partner is known)

| ratio | accepted | correct | precision | recall |
|---|---|---|---|---|
| 0.2 | 1295 | 1295 | 1.000 | 0.809 |
| 0.3 | 1468 | 1468 | 1.000 | 0.917 |
| 0.4 | 1528 | 1528 | 1.000 | 0.955 |
| 0.5 | 1548 | 1548 | 1.000 | 0.968 |
| 0.6 | 1555 | 1555 | 1.000 | 0.972 |
| 0.7 | 1565 | 1565 | 1.000 | 0.978 |
| 0.8 | 1568 | 1568 | 1.000 | 0.980 |
| 0.9 | 1570 | 1570 | 1.000 | 0.981 |

## Control 2 — `/home/priyanshu/data/potsdam/img_dir/val`: 2016 tiles, 3360 true abutments (box order xy)

| ratio | accepted | correct | precision | recall |
|---|---|---|---|---|
| 0.2 | 2978 | 2788 | 0.936 | 0.830 |
| 0.3 | 3383 | 3167 | 0.936 | 0.943 |
| 0.4 | 3508 | 3287 | 0.937 | 0.978 |
| 0.5 | 3544 | 3319 | 0.937 | 0.988 |
| 0.6 | 3558 | 3329 | 0.936 | 0.991 |
| 0.7 | 3567 | 3338 | 0.936 | 0.993 |
| 0.8 | 3578 | 3346 | 0.935 | 0.996 |
| 0.9 | 3585 | 3350 | 0.934 | 0.997 |

⛔ **No ratio reaches precision 0.99 on every control. Edge matching is not reliable here; stop.**
