# The price list — scored 1 Nov 2026: Q1 ✅ Q2 ✅ Q3 ✅ Q4 ✅

`prereg/predict_price_list.md` (+ A1, committed before any Vaihingen price), `scripts/price_list.py`
(+ `test_price_list.py`, PRICE-LIST-SELFTEST PASS), `scripts/run_price_list.sh`; context caches rebuilt with
`scripts/rebuild_ctx_caches.sh`. Results `results/price_list/`. Figure `docs/fig_price_list.{png,pdf}`
(`scripts/fig_price_list.py`, prints every plotted number).

**PRICE** = labelled calibration tiles SegEarth-OV3 needs (lever 1, the fair-eval fit) to reach the land-cover mIoU
that a label-free choice gives at the published threshold, on the same evaluation tiles. Read exactly as LEV
(`LABEL_VALUE_RESULTS.md`).

## Gates

| | P-ctx (Potsdam) | V-ctx (Vaihingen) | U-word (UAVid) |
|---|---|---|---|
| G1 base reproduces A_land / B_land | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 |
| G2 identical labelled pixels | ✅ 2016 tiles | ✅ 398 tiles (34 re-phased under A1, labels equal pixel for pixel) | ✅ 70 frames |
| G3 target = recorded run | 62.07 vs 62.07 | 63.54 vs 63.54 | 60.40 vs 60.39 |

⚠️ Two caches needed repairs before they could be read: the Potsdam/Vaihingen context caches had been deleted (rebuilt
at exactly their recorded mIoU), and the UAVid `low vegetation` cache carried no stride (G2 refused it; fixed with
`set_cache_stride.py`, stride 4).

## Result

| free choice (no labels) | dataset | its gain, land cover | lever 1 with all 200 tiles | **PRICE** |
|---|---|---|---|---|
| the tile's real neighbourhood | Potsdam | **+5.04** | +0.73 | **> 200** (3/3 draws) |
| the tile's real neighbourhood | Vaihingen | **+3.51** | +2.16 | **> 200** (3/3) |
| one word, `low vegetation` | UAVid | **+4.30** | +1.02 | **> 200** (3/3) |

A1 sensitivity, Vaihingen on the 364 tiles that needed no re-phasing: +3.49 against +2.21, PRICE > 200. Unchanged.

**Pre-registered branch: Q1–Q3 hold → a published method step is worth a median of 12 labelled tiles; each of the
three unreported choices is worth more than 200.** Q4: every item is dearer than the dearest positive published step
that 200 tiles can buy (116).

## Reading

1. ⭐ **The inversion.** On one axis, labelled tiles: typical published steps cost ~12 tiles (8 of 12 positive steps
   ≤ 200), the SAM 3 backbone > 200, and three label-free choices that papers do not report also > 200.
2. **Not "calibration is useless".** On Potsdam, 200 tiles of threshold calibration buy +0.73 for SAM 3; the
   neighbourhood buys +5.04. The curves saturate by ~50–100 tiles, so "> 200" here means "not reachable by this
   lever at any budget we can measure", not "201".
3. Each free choice carries its own scope, stated in its own section: the neighbourhood needs the source orthophoto
   (Lim et al. 2026 use context inside the benchmark image; ours is outside it); the word fix was ours on UAVid and
   the same rule costs −2.71 on Potsdam.

## Limits
- Lever 1 only (both levers would raise the base and lower the prices; the context + both-levers results in
  `CONTEXT_PADDING_RESULTS.md` §8–9 show context still adds +2.52 / +1.88 on top of both levers).
- SAM 3 only, three datasets, one word.
