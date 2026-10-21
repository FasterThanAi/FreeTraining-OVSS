# LoveDA reassembly by edge matching (context feasibility)

Target `/home/priyanshu/data/loveda/img_dir/val`: 1669 tiles; pool (other splits, context only): 2522 tiles.
Accept rule: mutual best match AND best/second-best < ratio; operating ratio = largest with precision ≥ 0.99 on every control (and ≤ 1% implausible unscored links). Feasible iff ≥ 50% of target tiles lie in a complete 2×2 block and ≥ 99% of closed squares are consistent (fixed in the script before this run).

## Control 1 — 400 target tiles cut into 2×2 quadrants, shuffled (scored on the internal seams, whose partner is known)

| ratio | accepted | correct | precision | recall |
|---|---|---|---|---|
| 0.2 | 1280 | 1280 | 1.000 | 0.800 |
| 0.3 | 1452 | 1452 | 1.000 | 0.907 |
| 0.4 | 1512 | 1512 | 1.000 | 0.945 |
| 0.5 | 1532 | 1532 | 1.000 | 0.958 |
| 0.6 | 1539 | 1539 | 1.000 | 0.962 |
| 0.7 | 1549 | 1549 | 1.000 | 0.968 |
| 0.8 | 1552 | 1552 | 1.000 | 0.970 |
| 0.9 | 1554 | 1554 | 1.000 | 0.971 |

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

- links accepted: 3799 horizontal, 3718 vertical
- target tiles by number of side links: 0: 5, 1: 17, 2: 151, 3: 272, 4: 1224
- ⭐ target tiles inside a complete 2×2 block (a 2× window fits, shifted inward): **1530 / 1669 (91.7%)**
- target tiles with all 4 side links: 1224 (73.3%)
- target tiles with a full 3×3 neighbourhood (needed for a 3072 window; a 2048 window centred on the tile needs it too): **1245 (74.6%)**
- closed 2×2 squares: 3361 consistent, 0 conflicting (100.0%); placement collisions 0
- components: 30; largest [637, 336, 320, 320, 319, 304, 304, 300]
- links between a target tile and a pool tile: 1; components mixing both (target, pool): [(621, 16)]
- edges refused as no-data or flat: 626 of 16764
- id difference of horizontal links (B − A): +55 ×11, -288 ×8, -226 ×8, -183 ×8, -160 ×8
- id difference of vertical links: -361 ×8, -121 ×8, -24 ×8, +4 ×8, +82 ×8

## Verdict

✅ FEASIBLE: 92% of target tiles sit in a complete 2×2 block, squares 100% consistent.

⚠️ Look at the mosaics before trusting this: a wrong but self-consistent assembly is possible in repetitive terrain (fields, water).
Mosaics of the 4 largest components (magenta = no tile): `/home/priyanshu/FreeTraining-OVSS/results/context_check/loveda_mosaics`

(197 s)
