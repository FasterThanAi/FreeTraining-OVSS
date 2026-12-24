# Are LoveDA's id blocks spatial units? — pre-registration (2 Nov 2026)

**Why.** Every LoveDA number with a scene-unit interval, and every LoveDA calibration draw, uses blocks of 100
consecutive tile ids as the "scene" (LoveDA ships no scene labels). The second external review (ChatGPT, v2,
concern 3) asks for evidence that the id order is spatial. The edge-matching reassembly
(`results/context_check/loveda_map.json`, built 22 Oct for the context experiment, 1664 of 1669 val tiles placed
in a grid, 3361 closed 2×2 squares, 0 conflicting) gives each val tile a component and a grid position, so the
question can be answered on CPU without new inference.

**Seen before writing this.** `results/context_check/loveda.md` (component sizes) and the count of val tiles per
component (11 components hold val tiles; four hold 621, 320, 304 and 285). Nothing about ids versus positions
has been computed.

## Definitions (fixed now)

- **Val tile**: `split == "target"` in the map. Ids 2522–4190; block = id // 100 (17 blocks), exactly as
  `fair_eval.py --group-block 100`.
- **Adjacent pair**: two placed val tiles in the same component with |Δgx| + |Δgy| = 1.
- **Null**: the same 17 block sizes assigned to tiles at random (1000 permutations, seed 0).
- **Draws**: the three recorded fair-eval draws, reproduced with `fair_eval.draw_split` (seeds 0–2) and checked
  against the recorded calibration and evaluation digests in `results/fair/loveda_SegEarth-OV3.json`.
- **Border**: an evaluation tile 4-adjacent to a calibration tile.

## Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **B1** | id blocks are spatially local: share of adjacent pairs inside one block | ≥ 0.70, and above the null's maximum |
| B2 | each block lies mostly in one component: median share of a block's placed tiles in its largest component | ≥ 0.80 |
| ⭐ **B3** | in every draw, the share of evaluation tiles on the border is small | ≤ 0.10 in all 3 draws |
| B4 | border share is far below a random 200-tile split's (same tiles, 1000 draws) | ≤ ½ of its mean in all 3 draws |
| B5 | calibration and evaluation share a reassembled component in every draw | yes, 3 of 3 *(i.e. blocks are not region-disjoint)* |

## Branches

- **B1 and B3 hold** → the id block is a spatial unit; the paper says so with the numbers, and adds that
  calibration and evaluation still come from the same large regions (B5) and touch along block borders (B3).
- **B1 fails** → ids are not spatial; every LoveDA scene-unit interval is a tile-unit interval in disguise; the
  paper re-labels them and the LoveDA DEFF is reported as unvalidated.
- **B3 fails** → the split leaks along borders; LoveDA prices are reported as possibly optimistic and a
  component-disjoint re-draw is pre-registered separately.

Nothing in the paper's numbers changes under any branch; this checks a stated assumption.

Script: `scripts/loveda_block_check.py`. Output: `results/loveda_blocks/{check.md,check.json}`.
