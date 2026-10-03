# Pre-registration: choosing the vocabulary without labels (kill test)

**Written 3 Oct 2026, BEFORE any real cache is read.** `git log` is the timestamp. Not edited
afterwards. Script: `scripts/vocab_labelfree.py`. Tests: `scripts/test_vocab_labelfree.py` (all
pass on synthetic caches).

## The gap

- The vocabulary is the largest lever we have measured, and it has no rule:
  - UAVid `vegetation` → `low vegetation`: **+3.53**;
  - Potsdam `grass` → `low vegetation`: **−2.71**;
  - LoveDA hand-written synonyms over single words: **47.38 vs 40.90**.
- ProC-SAM3 (arXiv 2606.21863) *expands* prompts with an MLLM and filters them with hand-written
  per-category constraints. Nobody has a data-driven, label-free criterion for *which* prompts
  help.
- SAM 3 grounds each prompt in its own pass, and classes meet only at the argmax, so a prompt that
  also describes a neighbour is not penalised inside the model. Segmentation requires one class
  per pixel, so collisions are measurable from outside, without labels.

## The criterion, fixed now

`E(V) = mean over pixels of [s_(1)(x) − s_(2)(x)]`: the winner's margin over the runner-up.
- Scores are the pipeline's own per-class scores, max over a class's words.
- All classes, the catch-all included.
- All sampled pixels, no-data included. No label is read to compute it.
- Sample: 8192 pixels per tile, seed 0 (fixed per tile name).
- Search (word pool): per-class coordinate ascent over every non-empty word subset, strict
  improvements only, at most 3 passes. The catch-all class is searched too.
- Pairs: every combination of the differing class prompts is scored.
- Secondary statistic, a control, never selected: **coverage** `mean s_(1)` (rewards firing, ignores
  collisions).
- Decision rule everywhere: the published τ, no per-class τ, no scale. **No labels anywhere in the
  choice.**

## Caches

| dataset | caches | τ |
|---|---|---|
| LoveDA | `~/outputs/loveda_words/cache` (36 words, stride 4) | 0.5 |
| DLRSD | `~/outputs/dlrsd_full/cache` vs `~/outputs/dlrsd_v2/cache` | 0.1 |
| UAVid val | `uavid_val_full` vs `uavid_val_lowveg` | 0.3 |
| UAVid train | `uavid_train_full` vs `uavid_train_lowveg` (augmented copies excluded) | 0.3 |

Potsdam has no second-vocabulary cache and is the **out-of-sample test** if this passes (one GPU
pass, prediction committed before it).

## Gates

- **G0.** Reference vocabularies reproduce their recorded mIoU within 0.3 on the pixel sample:
  - LoveDA published 47.38;
  - DLRSD 37.89 / 39.58;
  - UAVid val 56.86 / 60.39.
- **G1.** In pair mode, untouched class channels are identical between the two caches (max
  |Δ| < 0.01).

## Predictions

| | prediction |
|---|---|
| **V1** ⭐ *kill line* | LoveDA, starting from the bare one-word vocabulary `k1`, exclusivity reaches **≥ k1 + 50% of (published − k1)** |
| **V2** ⭐ *kill line* | in the pair caches, the sign of ΔE agrees with the sign of ΔmIoU on a **majority of scorable swaps** (\|ΔmIoU\| ≥ 0.2). Expected scorable: UAVid `vegetation`→`low vegetation` (val), DLRSD `field`→`crop field`, DLRSD `chaparral`→`shrubs`. UAVid train is reported, not counted. |
| V3 | on LoveDA, exclusivity beats coverage from `k1` (the competition term matters) |
| V4 | on LoveDA, exclusivity started from the published vocabulary loses < 0.5 mIoU |
| V5 | DLRSD `mobile home`→`trailer` is not scorable (\|ΔmIoU\| < 0.2) |
| **S1** *side arm, low prior* | label-free sum-to-one class scales gain ≥ +0.5 mIoU at the published τ on ≥ 3 of 4 caches (LoveDA `loveda_full_all`, Potsdam `potsdam_full`, UAVid train, DLRSD) |

Point estimate: V1 about 44 mIoU on LoveDA; V2 3 of 3.

## Branches

| outcome | what we do |
|---|---|
| G0 or G1 fails | Stop: wrong caches or a bug. |
| V1 and V2 pass | Potsdam out of sample (GPU, `grass` vs `low vegetation`, prediction committed first); then an MLLM-generated candidate pool on all datasets, compared with ProC-SAM3's selection. |
| V1 fails | ⛔ **Closed.** No other statistic, pixel sample, search or start is tried. |
| V1 passes, V2 fails | Report as a LoveDA-only result; no method claim. |
| S1 | Independent of the above. If it fails it is closed. |

⛔ **Not allowed after seeing a result:** changing the statistic, the sample size, the search, the
start vocabulary, the τ, or dropping a cache or swap.

## Known limits, stated now

- **The catch-all.** A real-class word that fires on true background pixels raises E, because
  the catch-all prompt is too weak to compete (median presence 0.022). This is the most likely
  failure, and it would show on LoveDA.
- **Transductive.** The criterion is computed on the same unlabelled images that are scored.
  Legitimate for a label-free rule, but stated.
- **A sampled metric.** mIoU is computed on the pixel sample, so G0 checks it.

---

## Outcome — 3 Oct 2026: ⛔ CLOSED as a method (V1 failed)

Gates pass. **V1 ⛔** 36.20 against a 44.13 bar (the catch-all, as listed under known limits).
**V2 ✅** 3 of 3 scorable swaps, plus UAVid train; on both pair datasets the criterion picked the
label-best combination. V3 ⛔, V4 ⛔, V5 ✅, **S1 ⛔** 0 of 4. Full record:
`VOCAB_LABELFREE_RESULTS.md`.
