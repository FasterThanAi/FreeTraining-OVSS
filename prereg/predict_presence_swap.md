# Pre-registration: where does context act inside SAM 3? (presence swap)

**Written 1 Oct 2026, BEFORE the swap is computed on real caches.** `git log` is the timestamp.
Script `scripts/presence_swap.py`; synthetic tests `scripts/test_presence_swap.py` pass (a pure
presence effect is attributed 100% to presence, a pure dense effect 100% to dense, both gates 0).

## The hypothesis

SegEarth-OV3 scores a class as `P_final = P_fused(pixel) × S_pres(image)`. `S_pres` is one
number per class for the whole image: SAM 3's presence head asks "is this concept anywhere
here?". **Hypothesis: the presence head is effectively a scene classifier, and a 512² tile is too
small a scene for it. Context helps mainly by giving the presence gate a real scene.**

This would unify earlier results: the catastrophic LoveDA tiles (presence collapse, WEEK1 §9.2),
the sliding-window loss and the gate's job of suppressing out-of-view classes
(`SLIDING_WINDOW_RESULTS.md`), and the +4.20 of context.

## The test (CPU, existing caches, Potsdam)

`P_fused = logits / S_pres` (exact with one prompt per class, which Potsdam has). Four arms on
the same pixels (each tile's stride-2 grid):

| arm | dense from | presence from |
|---|---|---|
| a | tile | tile |
| P1 | tile | context window |
| P2 | context window | tile |
| c | context window | context window |

Presence effect = (P1 − a + c − P2)/2, dense effect = (P2 − a + c − P1)/2 (Shapley; they sum to
c − a exactly).

## Gates (a failure stops interpretation)

- **G0.** Ground truth from the two caches agrees on every sampled pixel (alignment).
- **G1.** Recombining the tile run's own parts changes < 0.1% of argmax decisions (float16).
- **G2.** Arms a and c land within **0.4** of 57.87 and 62.07 (they are sampled on a stride-2
  grid, so not exact).

## Predictions

| | prediction | point |
|---|---|---|
| ⭐ **S1** | presence carries **≥ 50%** of c − a (Shapley share) | 60% |
| **S2** | presence share is larger for `tree` + `grass` than for `building` + `road` (scene-type classes vs border-cut objects, matching the arm e / arm f split) | |
| **S3** | for classes **present** in a tile, mean `S_pres` is higher with context than without, for `tree` and `grass` (the gate is under-confident on small views) | |
| **S4** | for classes **absent** from a tile, context does not raise mean `S_pres` by more than 0.05 (it does not simply open the gate for everything) | |

## Branches, fixed now

| outcome | reading, and what it means for Step 2 (retrieved context) |
|---|---|
| **S1 holds (≥ 50%)** | ⭐ The mechanism is the presence gate. Step 2 is worth building, and a cheaper variant is opened: take **presence** from a wider/retrieved view and the dense maps from the tile. |
| **presence 25–50%** | Mixed. Report the split per class; Step 2 only for the classes where presence dominates. |
| **presence < 25%** | ⛔ Hypothesis refuted: context acts through the dense evidence. Step 2 would have to supply pixel context; its case rests only on the vegetation "any scene" effect. Reported as a refuted hypothesis. |

⛔ No other split, weighting or dataset is substituted after seeing the result. Vaihingen is
not included (its cache for the tile run is val/train-split specific); Potsdam only.
