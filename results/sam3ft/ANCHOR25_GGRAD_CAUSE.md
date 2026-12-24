# Anchor25: the G-grad stop on DLRSD draw 1 (3 Dec 2026, 14:02)

**What stopped.** The second launch (`~/logs/sam3ft_anchor25_r2.log`) stopped in FT_U25, DLRSD draw 1, before its first optimiser step:

`⛔ G-grad: no finite, nonzero gradient reaches ['transformer', 'segmentation_head', 'neck'] (backbone leaves 0)`. Every block had 0 nonzero gradients, and all were finite.

At that point 13 of 15 FT_U25 units were finished (LoveDA, Potsdam, Vaihingen, UAVid × 3 draws; DLRSD draw 0).

**Cause (CPU, over the 15 draws; recorded tiles, seeds and order, U25 unit).** The tiles with no labelled pixel left once the never-labelled classes are ignored:

| dataset | draw 0 | draw 1 | draw 2 |
|---|---|---|---|
| LoveDA, Potsdam, Vaihingen, UAVid | 0 of 25 | 0 of 25 | 0 of 25 |
| DLRSD (6 of 17 classes never labelled) | 1 of 25 (10 of 250 steps; step 0 has labels) | 2 of 25 (20 of 250 steps; **step 0 empty**) | 2 of 25 (20 of 250 steps; **step 0 empty**) |

FT_U25 gives such a step no loss, which is the arm's definition (as at 200 tiles). DLRSD draw 0 already ran 10 such steps without issue. G-grad in `sam3_finetune.train_ft` checked only step 0, so it assumed a labelled first tile. This is a fault in our gate logic, not in training or in the experiment's design. The negatives and anchor arms give every tile a loss, so they cannot meet it.

**Fix and its checks** (amendment A3):
- G-grad checks the first step with a labelled pixel; a run with none stops; `empty_steps` is recorded.
- Old (`73ffab5`) vs new `train_ft` on the toy SAM: equal weights bit for bit for 6 settings.
- New self-tests: an empty first step leaves the weights unchanged; no labelled step at all stops at G-grad.
- `sam3_finetune`, `sam3ft_anchor`, `sam3ft_neg` and `sam3ft_anchor25` self-tests pass; injected-bug check 10 of 10.

**Kept.** The 13 finished FT_U25 units had a labelled first step, so the old and new code run the same path for them.
