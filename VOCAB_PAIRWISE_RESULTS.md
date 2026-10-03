# The label-free pairwise prompt check, at scale: ⛔ CLOSED (P1 failed)

**3 Oct 2026.** `scripts/vocab_pairwise.py`, pre-registered in `prereg/predict_vocab_pairwise.md`
(`e2be57c`). The run read no real cache before that commit.

## LoveDA: 60 single-word decisions against the published vocabulary

- ✅ **G0 passes.** The sampled `published` vocabulary scores 47.37 against a recorded 47.38. `k1` (40.89 vs 40.90) and `k3` (45.11 vs 45.13) also reproduce.
- **28 of the 60 decisions are scorable** (|ΔmIoU| ≥ 0.2). All 28 are real-class decisions. **None of the 8 catch-all decisions is scorable.**

| | prediction | measured | |
|---|---|---|---|
| **P1** ⭐ kill | real-class agreement ≥ 70%, p < 0.05 | **16/28 = 57%**, p 0.286 | ⛔ |
| P2 | catch-all agreement ≤ 50% | **0 scorable**. The prediction is **vacuous**, not refuted | ⛔ *(vacuous)* |
| P3 | exclusivity ≥ coverage + 15 points | 57% vs **82%** | ⛔ |
| P5 | Spearman(ΔE, ΔmIoU) ≥ 0.5 | +0.309 | ⛔ |
| P6 | one-step label-free vocabulary ≥ published − 0.3 | **39.69** vs 47.37 (**−7.67**) | ⛔ |

⛔ **P1 failed, so the branch table closes the pairwise check too.** The earlier 4 of 4 (`VOCAB_LABELFREE_RESULTS.md`) is reported as small-sample luck. No other statistic, bar or decision family is tried.

## Why it fails: the pre-stated "ceding" failure mode, on real classes

The failure is not the catch-all. It is the first item under *known limits* in the pre-registration. A weaker or narrower word gives up contested pixels to a neighbour, and that neighbour then wins them by a wide margin, so E rises while mIoU falls.

- **`barren` is the clearest case: 0 of 6 scorable decisions agree.** Every single-word replacement raises E and costs 0.5 to 5.2 mIoU. For example, `sand` gives ΔE +0.047 and ΔmIoU −5.16. These are the largest ΔE values in the run, and they are all wrong.
- **`agricultural`: 1 of 5 agree.** Adding `field` or `cropland` raises E and costs about 1.2 to 1.4.
- **Where E agrees, the case is trivial.** Replacing a tuned prompt with a worse single word (`water` → `lake`, `road` → `path`, `building` → `rooftop`) lowers E, coverage and mIoU together. Coverage gets all of these right too.
- **By family:** replacements 15/22, additions **1/5**, removals 0/1.

The one-step selector applies the max-ΔE change per real class: `barren` → `sand`, `agricultural` → `field`, `forest` → `tree`. It loses **7.67 mIoU**. The per-class oracle step, which peeks at the labels, reaches 47.93: only +0.56 above published.

## ⚠️ The coverage control did better, and that is post hoc

Coverage agrees on 23 of 28 real-class decisions (82%). It was pre-registered as a **control, never selected**. Promoting it now would be choosing a statistic after seeing the result, which is exactly what the pre-registration forbids.

It is also not a sound rule on its own terms. Coverage rewards any word that fires more. `VOCAB_LABELFREE_RESULTS` recorded it wrong on 2 of the 4 pair swaps, where the ceding direction is reversed. **Recorded as an observation, not a lead.**

## What the pairwise line established

- **Exclusivity is not a reliable label-free signal for single-word prompt changes.** On LoveDA it agrees no better than a coin (p 0.29), and it is confidently wrong exactly where a word is narrower than its class.
- **The one-class-per-pixel constraint cannot tell "a collision was removed" apart from "a class gave up".** Both raise the winner's margin. That is the bound, and it holds with or without the catch-all.
- **Three label-free lines are now closed in one day:** clicks (K = N(0)), vocabulary search (catch-all), and the pairwise check (ceding).

## Potsdam (out of sample): ⛔ worse than LoveDA

The word cache gates pass at full resolution: `published` 57.87 vs 57.83, and `lowveg` 55.15 vs 55.12. The sampled G0 also passes: 57.87 and 55.16.

| | prediction | measured | |
|---|---|---|---|
| **P4** ⭐ | real-class agreement ≥ 70%, p < 0.05 | **7/18 = 39%**, p 0.88 | ⛔ |
| P4b | `grass` → `low vegetation`: ΔE < 0 | ΔE −0.069, ΔmIoU −2.71 | ✅ |
| P6 | one-step label-free vocabulary ≥ published − 0.3 | 56.47 vs 57.87 (**−1.40**) | ⛔ |

- **Below chance on the unseen dataset.** The agreement rate fell from 57% on LoveDA to 39% here, so it is not a weak signal that generalises.
- **P4b's pass is the one swap the line already knew about.** It was one of the 4 of 4 that motivated the test, so it carries no new weight.
- **The selector loses on both datasets:** −7.67 on LoveDA and −1.40 on Potsdam.
