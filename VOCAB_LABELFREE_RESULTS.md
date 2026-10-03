# Choosing the vocabulary without labels — ⛔ CLOSED as a method; one narrow finding survives

**3 Oct 2026.** `scripts/vocab_labelfree.py`, pre-registered in `prereg/predict_vocab_labelfree.md`
(`704f6d6`) before any real cache was read. CPU only, existing caches.

**The criterion.** E(V) = mean over all pixels of the winning class's margin over the runner-up.
It is computed without reading a label; labels only grade the choice. It is meant to catch prompt
collisions, which SAM 3 cannot see because each prompt is grounded in its own pass.

## Gates — all pass

| | recorded | reproduced on the pixel sample |
|---|---|---|
| LoveDA published vocabulary | 47.38 | 47.37 |
| DLRSD published / v2 | 37.89 / 39.58 | 37.88 / 39.56 |
| UAVid val `vegetation` / `low vegetation` | 56.86 / 60.39 | 56.80 / 60.32 |
| untouched channels, both pairs (G1) | — | max \|Δ\| 0.0000 |

## Scorecard

| | prediction | result | |
|---|---|---|---|
| **V1** ⭐ kill | LoveDA, from bare one-word `k1` (40.89), reach ≥ 44.13 | ⛔ **36.20**, worse than the start | ⛔ |
| **V2** ⭐ kill | pairwise swaps: sign of ΔE matches ΔmIoU on a majority | ✅ **3 of 3** (UAVid val, DLRSD `field`, DLRSD `chaparral`) | ✅ |
| V3 | exclusivity beats coverage on LoveDA | 36.20 vs 45.26 | ⛔ |
| V4 | from the published vocabulary, lose < 0.5 | −11.17 | ⛔ |
| V5 | `mobile home`→`trailer` not scorable | +0.03 | ✅ |
| **S1** | label-free sum-to-one scales ≥ +0.5 on ≥ 3 of 4 | ⛔ 0 of 4 (−0.44 to −8.93) | ⛔ |

⛔ **V1 fails, so the branch table closes the method.** No other statistic, sample, search or start
is tried.

## ⛔ Why the search failed on LoveDA: the catch-all, as predicted in the limits

The search chose `other` for background, `sand` for barren, `woodland` for forest and every
agricultural synonym. Words that fire on LoveDA's background third look *uncontested*, because
the true class there (`background`, median presence 0.022) cannot compete. **Exclusivity rewards
claiming undetectable territory.** This was the first limit listed in the pre-registration.

## ⭐ What survives: as a PAIRWISE check, it was right every time

| swap | ΔE | Δ mIoU | E agrees | coverage agrees |
|---|---|---|---|---|
| UAVid val `vegetation`→`low vegetation` | +0.029 | +3.53 | ✅ | ⛔ |
| UAVid train, same swap *(reported, not counted)* | +0.026 | +4.13 | ✅ | ⛔ |
| DLRSD `field`→`crop field` | +0.027 | +1.86 | ✅ | ✅ |
| DLRSD `chaparral`→`shrubs` | −0.021 | −0.24 | ✅ | ⛔ |
| DLRSD `mobile home`→`trailer` | 0.000 | +0.03 | *(not scorable)* | — |

- **On both pair datasets the criterion chose the label-best combination.**
  - UAVid: 60.32.
  - DLRSD: 39.78. That is better than the corrected vocabulary we report (39.56), because it
    keeps `chaparral` and rejects `shrubs`, the swap measured as net negative.
- **The coverage control got 2 of 4 wrong**, so the competition term is what carries it.
- ⚠️ **Four decisions on two datasets.** Neither has a large catch-all (UAVid 16%, DLRSD 0%). This
  is an observation, not a method: the same statistic, used as a search on a 36%-catch-all
  dataset, was 11 points worse than the published vocabulary.

## ⛔ Sum-to-one scales: closed

Forcing per-pixel scores to sum to one penalises **both** classes of a colliding pair, with nothing
to tell it which prompt is at fault:
- UAVid: `tree` w = 0.000, −48 IoU, because the old `vegetation` overlaps it;
- DLRSD: `sea` w = 0.02, −44 IoU, because `sea` overlaps `water`.

0 of 4 caches gain.

## What would be a new, separately pre-registered claim (NOT run)

"Exclusivity ranks a **pairwise** prompt swap correctly." Its own tests would be:
- every single-word swap in the LoveDA pool (≈ 30 decisions, CPU), with agreement predicted to
  fail where the catch-all is involved;
- one GPU pass of Potsdam `low vegetation`, where the answer is −2.71. The answer is known, but the
  statistic is frozen.
