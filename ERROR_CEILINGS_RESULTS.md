# What is left after both levers, and what fixing it would be worth

**26 Sep 2026.** Scripts:

- `scripts/error_ceilings.py` (CPU, seconds), from the explainer exports whose SELF-CHECKs
  reproduced every recorded deployment;
- a pair-separability check on `results/explainer/pairs_*.npz`.

This file puts in the repository the "fix every wrong-class pixel" ceiling, which until now
existed only in conversation, and it prices **B, competitive scoring for confused pairs**, before
any code is written (the `DROP_CATCHALL_RESULTS` rule).

All numbers are at **rung C**, the method as deployed with both levers, on the **evaluation**
tiles.

## 1. Where the remaining error is

| dataset | real px, wrong CLASS | real px, DISCARDED | top confused pairs (% of real px) |
|---|---|---|---|
| LoveDA | 11.3% | **22.6%** | barren↔agricultural 3.4, forest↔agricultural 3.3, water↔agricultural 1.8 |
| Potsdam | **12.8%** | 4.2% | ⭐ **grass↔tree 6.1**, road↔grass 2.3, road↔building 2.1 |
| DLRSD | **23.6%** | 10.6% *(sink)* | bare soil↔pavement 2.3, bare soil↔grass 2.2, bare soil↔sand 1.9 |
| UAVid | 7.1% | 5.9% | ⭐ **tree↔vegetation 4.5**, building↔tree 1.2, road↔tree 0.6 |
| UAVid low-veg | 6.9% | 6.2% | tree↔low vegetation 4.3, building↔tree 1.3 |
| Vaihingen | **12.2%** | 3.2% | ⭐ **grass↔tree 5.5**, road↔grass 2.7, road↔building 1.5 |

⭐ **After both levers, wrong-class error dominates everywhere except LoveDA.** LoveDA is the one
dataset whose remaining error is still mostly silence (the catch-all).

## 2. Oracle ceilings (full mIoU; catch-all-excluded in brackets)

| dataset | C (method) | fix ALL wrong-class | fix ALL discards | fix top-1 pair | fix top-3 pairs |
|---|---|---|---|---|---|
| LoveDA | 49.03 (50.10) | 61.31 **+12.28** | 63.87 **+14.84** | 52.68 **+3.66** | 56.57 **+7.55** |
| Potsdam | 63.30 (72.78) | 80.40 **+17.10** | 69.05 +5.75 | 71.26 ⭐ **+7.96** | 75.78 **+12.48** |
| DLRSD | 44.45 | 84.53 ⭐ **+40.08** | 57.44 +12.99 | 45.53 ⛔ **+1.08** | 49.71 +5.26 |
| UAVid | 63.55 (64.82) | 74.93 +11.38 | 77.90 +14.34 | 68.41 +4.85 | 70.08 +6.53 |
| Vaihingen | 63.01 (74.43) | 80.96 **+17.96** | 69.07 +6.07 | 69.59 ⭐ **+6.59** | 74.36 +11.35 |

Two shapes, and they decide where a pairwise method could live:

- ⭐ **Potsdam and Vaihingen: one pair.** `grass↔tree` alone is worth **+7.96** and **+6.59**, about
  half of all their wrong-class headroom. It is the same green pair lever 2 already works on
  (Potsdam `tree` +21 IoU), and it is still the largest error left.
- ⛔ **DLRSD: diffuse.** Wrong-class error is worth **+40.08**, the largest ceiling in the project,
  but it is spread over 17 classes. The single worst pair is worth only **+1.08**, and the top
  three +5.26. **A pairwise arbiter cannot reach DLRSD's error;** only better evidence for every
  class could.

⚠️ These are **peeking oracles**: every wrong pixel is fixed and no right pixel is broken. A real
arbiter can only do worse.

## 3. ⛔ The decision-side version of B is already closed: lever 2 sits at the score ceiling

Can a better **rule on SAM 3's own scores** (a per-pair ratio, margin or threshold) separate the
confused pair better than lever 2's per-class scale? For 6000 real evaluation pixels per pair
(3000 of each true class), with full score vectors:

| dataset | pair | AUC of the score ratio | balanced acc., w = 1 | **lever 2's fitted ratio** | **best possible ratio** (oracle) |
|---|---|---|---|---|---|
| Potsdam | tree / grass | 0.834 | 0.737 | **0.787** | 0.793 |
| Vaihingen | grass / tree | 0.828 | 0.757 | **0.772** | 0.778 |
| UAVid | tree / vegetation | 0.906 | 0.789 | 0.800 | 0.843 |
| LoveDA | water / background | 0.808 | 0.773 | 0.740 | 0.781 |

> ⭐⭐ **On the two datasets where the pair ceiling is large, lever 2's fitted ratio is within 0.006
> of the best ratio ANY rule could choose.** SAM 3's own scores separate `grass` from `tree` at an
> AUC of only **0.83**, so about a fifth of those pixels are indistinguishable by score. Lever 2
> has already taken what the scores allow.

**So B cannot be a new decision rule. It needs new EVIDENCE**: a second source that separates
`grass` from `tree` where SAM 3 cannot.

- ⚠️ Balanced accuracy on a balanced sample is not the IoU objective, which is why LoveDA's fitted
  ratio can score below w = 1 here. The AUC is objective-free, and it is what bounds every rule.
- ⚠️ UAVid leaves 0.04 on the table, and UAVid's own one-word fix already takes it (`low
  vegetation`, +3.53).

## 4. What this means for B

| version of B | status |
|---|---|
| a pairwise rule on SAM 3 scores | ⛔ **closed by §3**. Lever 2 is at the ceiling where it matters. |
| a pairwise arbiter using **new features** (e.g. DINOv3) on `grass↔tree`, Potsdam + Vaihingen | ⚠️ **open. Ceiling +7.96 / +6.59, one pair, two datasets with identical prompts.** Needs its own screen before anything is built. |
| a pairwise arbiter on DLRSD | ⛔ **not worth it**: its worst pair is worth +1.08 |

⚠️ **The arbiter must stay inside the paper's claim.** Nearest-prototype features computed from the
same ~200 labelled calibration tiles keep "no weights trained". A trained probe does not, and it
would change what the paper is.
