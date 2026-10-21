# LoveDA reassembly by edge matching (context feasibility)

Target `/home/priyanshu/data/loveda/img_dir/val`: 1669 tiles; pool (other splits, context only): 2522 tiles.
Accept rule: mutual best match AND best/second-best < ratio; operating ratio = largest with precision ≥ 0.99 on every control (and ≤ 1% implausible unscored links). Feasible iff ≥ 50% of target tiles lie in a complete 2×2 block and ≥ 99% of closed squares are consistent (fixed in the script before this run).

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

## Control 2 — `/home/priyanshu/data/potsdam/img_dir/val`: 2016 tiles, 3360 true abutments (box order xy); scored on the edges whose partner the names give

| ratio | accepted | correct | precision | recall | other links: plausible cross-image | other links: elsewhere |
|---|---|---|---|---|---|---|
| 0.2 | 2788 | 2788 | 1.000 | 0.830 | 190 | 0 |
| 0.3 | 3167 | 3167 | 1.000 | 0.943 | 216 | 0 |
| 0.4 | 3287 | 3287 | 1.000 | 0.978 | 221 | 0 |
| 0.5 | 3319 | 3319 | 1.000 | 0.988 | 225 | 0 |
| 0.6 | 3329 | 3329 | 1.000 | 0.991 | 227 | 2 |
| 0.7 | 3338 | 3338 | 1.000 | 0.993 | 227 | 2 |
| 0.8 | 3346 | 3346 | 1.000 | 0.996 | 228 | 4 |
| 0.9 | 3350 | 3350 | 1.000 | 0.997 | 228 | 7 |

Potsdam's source images are neighbouring patches of one mosaic, so a border tile may truly continue into another image; those links cannot be scored from the names and are counted apart. Many "elsewhere" links would mean false matches the precision column cannot see.

**Operating ratio: 0.9**

## The real tiles — 4191 loaded (1669 target), tile shape (1024, 1024, 3)

- links accepted: 3814 horizontal, 3719 vertical
- target tiles by number of side links: 0: 3, 1: 15, 2: 151, 3: 276, 4: 1224
- ⭐ target tiles inside a complete 2×2 block (a 2× window fits, shifted inward): **1546 / 1669 (92.6%)**
- target tiles with all 4 side links: 1224 (73.3%)
- target tiles with a full 3×3 neighbourhood (needed for a 3072 window; a 2048 window centred on the tile needs it too): **1252 (75.0%)**
- closed 2×2 squares: 3368 consistent, 0 conflicting (100.0%); placement collisions 0
- components: 28; largest [637, 605, 336, 320, 320, 320, 315, 305]
- id difference of horizontal links (B − A): +55 ×11, -288 ×8, -226 ×8, -183 ×8, -160 ×8
- id difference of vertical links: -361 ×8, -121 ×8, -24 ×8, +4 ×8, +82 ×8

## Verdict

✅ FEASIBLE: 93% of target tiles sit in a complete 2×2 block, squares 100% consistent.

⚠️ Look at the mosaics before trusting this: a wrong but self-consistent assembly is possible in repetitive terrain (fields, water).
Mosaics of the 4 largest components (magenta = no tile): `/home/priyanshu/FreeTraining-OVSS/results/context_check/loveda_mosaics`

(218 s)
