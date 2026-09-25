# Pre-registration — calibrating the VOCABULARY on the same labelled budget as the two levers

**Committed 25 Sep 2026, before the per-word cache exists and before any candidate word below has
been run on any tile.** `git log` is the timestamp. The scripts (`scripts/cache_word_scores.py`,
`scripts/vocab_calibrate.py`) are committed *after* this file.

## Why

The two levers fit `2N` numbers per class on a labelled calibration set. The **words** each class
is prompted with are the one per-class choice that is still made by hand, and they are the largest
lever measured in this project:

- LoveDA: `barren` alone gives 1.17 IoU, `barren,bareland,soil` gives 35.73, which is **+4.94 mIoU**
  (`PROMPT_ENSEMBLE_RESULTS.md`).
- UAVid: one word gives **+3.53** (`VOCABULARY_RESULTS.md`).
- The same rule gives **−2.71** on Potsdam, so no word rule transfers.

`PROMPT_ENSEMBLE_RESULTS §6` named the obvious next step: choose each class's word set from the
data, on the same calibration tiles and objective as the levers. This file fixes that experiment.

## Dataset: LoveDA val, all 1669 tiles

LoveDA, for three reasons:

1. It is the reproduction gate (47.38 against a published 47.4).
2. Its shipped vocabulary is already **hand-tuned with synonyms**. The test is therefore against
   an expert vocabulary, not a careless one like UAVid's.
3. Three eval.py runs on different vocabularies already exist (published **47.38**, `k1`
   **40.90**, `k3` **45.13**). Every word in all three is in the pool below. That gives three
   independent gates that the per-word cache composes exactly.

⚠️ This is **one dataset**. A pass here is a LoveDA result, and the paper says so.

## The candidate pool, fixed here

Rule used to write it:

- every word already in `cls_loveda.txt`, `cls_loveda_k1.txt` and `cls_loveda_k3.txt`;
- plus up to two further words per class, written now before any run, drawn from common
  synonyms or the LoveDA paper's own class name (`agriculture`).

36 words in total:

| class | pool | new here |
|---|---|---|
| background | background, other, unlabeled, clutter, pavement | clutter, pavement |
| building | building, house, rooftop, roof, residential building | roof, residential building |
| road | road, street, highway, path, paved road | path, paved road |
| water | water, river, lake, pond, canal | pond, canal |
| barren | barren, bareland, soil, bare soil, sand, bare ground | sand, bare ground |
| forest | forest, tree, woodland, trees, woods | trees, woods |
| agricultural | agricultural, farmland, cropland, agriculture, field | agriculture, field |

⚠️ `pavement` for `background` uses dataset knowledge: `ANALYSIS §4.4` notes that urban LoveDA
labels pavement as background. A practitioner reading the annotation guide has the same
knowledge, so it is disclosed here rather than hidden.

⛔ **The pool is closed.** Words are not added after any number is seen, whatever it shows.

## What is cached (one GPU pass)

Every word is prompted as its own class, one word per line, so there is no synonym collapse. The
segmentor's per-query score `max(P_sem, P_inst_agg) · S_pres` is stored for every word, at cache
stride 4 (256² per tile, float16).

⭐ **A class's score under any word set is the max over that set's channels.** This is exactly what
the segmentor computes for a comma-separated line (`predict()`, `.max(1)` over the one-hot query
map). Each query is an independent forward pass with its own prompt. The DLRSD vocabulary arm
confirmed this: 560 untouched channels were identical, 0 differed. So **no vocabulary needs its
own GPU run**.

## The procedure

**Search space.** For each class, any non-empty subset of its pool: 31 subsets for a pool of 5, 63
for `barren`.

**Stage 1: vocabulary with lever 1.**

- Start from the published vocabulary.
- Coordinate ascent over the seven classes, `background` included. It is outside the objective,
  but its words change which class wins.
- For each class, try every subset. For each trial, refit per-class τ (`tau_cv.fit`, 3 rounds)
  and score real-class mIoU (`--objective real`) on the calibration pixels.
- Keep a subset only on strict improvement. At most 3 passes; stop early after a pass with no
  change.

**Stage 2: lever 2 on the chosen vocabulary.** `argmax_reorder.fit_scale` with its defaults: grid
0.40–2.50, 11 points, τ refit inside every trial, geometric mean renormalised. The vocabulary is
not revisited after w. That is a fixed two-stage order, not an alternation.

**Protocol P1: 5-fold, the headline.**

- Folds drawn exactly as in `argmax_reorder.py` (`default_rng(0).permutation(T)`, sorted file
  list), so the published-vocabulary rungs are comparable with its recorded LoveDA run.
- Fit on 4 folds, evaluate on the fifth.
- The search uses 10,000 px per tile. **Every reported rung is exact over every cached pixel of
  the held-out fold**, so every tile is scored exactly once.

The rungs:

| rung | vocabulary | τ | w |
|---|---|---|---|
| **A** | published | 0.5 | 1 |
| **B** | published | per-class | 1 |
| **C** | published | per-class | fitted *(the current method)* |
| **V** | **calibrated** | per-class | 1 |
| **VC** | **calibrated** | per-class | fitted |
| **O** | chosen on the **evaluation** fold itself *(peeking ceiling)* | per-class, also peeking | 1 |

**Control R.** For each fold, 20 draws that give every class a random subset of the same size as
the one Stage 1 chose, with τ refit on the calibration pixels. V must beat R's 95th percentile.
This is scored on the held-out subsample and labelled as such.

**Protocol P2: deployment and eval.py.**

- Stage 1 and Stage 2 are fitted on the **same 200 calibration tiles** as the recorded LoveDA
  reorder deployment (`cal_stems` in `results/explainer/loveda.json`), which is the ~200-tile
  budget claim.
- Outputs: a `cls` file, a config (per-class `prob_thd`, `class_scale`), and predictions for the
  1469 held-out tiles.
- Then `eval.py` at full resolution.

## Gates, checked before any prediction is scored

| gate | pass condition |
|---|---|
| **G1** | the published vocabulary at τ = 0.5, all 1669 tiles, stride 4, reproduces **47.37 ± 0.10** |
| **G2** | the `k1` vocabulary reproduces **40.90 ± 0.15** |
| **G3** | the `k3` vocabulary reproduces **45.13 ± 0.15** |
| **G4** | P1 rungs B − A and C − B land within one fold-sd of the recorded +1.16 ± 0.15 and +1.16 ± 0.19 |
| **G5** | subsample and exact rung-B gains agree within 0.15 (the `argmax_reorder` gate) |

⛔ If G1–G3 fail, stop. Composition by max is then not exact, and no vocabulary number is read.

## Predictions

Project gate: `mean − 2·sd > 0` **and** 5/5 folds positive.

| | prediction | branch if wrong |
|---|---|---|
| **V1** ⭐ | **V − B clears the gate.** Point estimate **+0.6**, range +0.2 to +1.5. I expect it to be small, because this vocabulary was hand-tuned. | report the null. The expert vocabulary was already near what 1335 labelled tiles can find |
| **V2** | the ceiling **O − B < +3.0**. Hand-tuning already collected the big word (`barren`). | the hand vocabulary left more than 3 points: a finding about hand-tuning |
| **V3** | `barren`'s chosen set contains `soil` in ≥ 4 of 5 folds | `soil`'s +34 IoU does not survive a search; report it |
| **V4** | **VC − C > 0, but smaller than V − B.** A partial substitution, as on UAVid (the word removed 64% of lever 2). Point estimate: half of V − B. | **VC − C ≥ V − B**: the two add up, as on DLRSD (+7.15 / +7.14) |
| **V5** | V beats the control R's p95 in ≥ 4 of 5 folds | a random subset of the same size does as well. The gain is **arity** (more words acting like a lower threshold), not content |
| **V6** | P2: eval.py within **0.15** of the cache prediction on every rung | the stride-4 cache does not predict the pipeline; nothing from P1 is quoted |

⚠️ **V5 is the prediction that decides what a gain means.** `PROMPT_ENSEMBLE_RESULTS §3` measured
that adding words behaves like lowering a threshold. τ is refit in every trial, which should
absorb most of that, and R tests what remains.

## Closure

If **V1 fails AND VC − C fails the gate**, vocabulary calibration is **not a result on LoveDA**.
It is reported as a bounded negative, with the ceiling O − B as the bound.

⛔ Whatever happens:

- no second candidate pool;
- no alternation of vocabulary and w;
- no second dataset under this pre-registration.

A second dataset gets its own file, written before its cache exists.

## What this cannot claim

- **Only 36 candidate words, on one dataset.** A pass means "searching a small, fixed pool on 1335
  labelled tiles beats an expert vocabulary". It does **not** mean an optimal vocabulary has been
  found.
- **This is not label-free.** It spends the same calibration labels the levers already spend, and
  that is the whole claim.

---

## Amendment 1: a stronger arity control, 25 Sep 2026, still before the cache exists

**Why.** The synthetic test (`scripts/test_vocab_calibrate.py`, case 4) showed that
**control R is too weak**. On a cache where every alternative word is **pure noise**:

- the search still gains **+3.45** (V − B), gated and 5/5 folds;
- V still beats R's p95 in **2 of 5** folds.

**The first effect is the arity effect.** A max over more channels wins argmax ties, and refitting
τ does not remove this. **The second is a flaw in R.** A vocabulary of "published words + noise
words" beats random same-size subsets, because those draws usually **drop** the published words
and lose the real signal they carry. Beating R therefore does not show that the *added* words carry
content.

**Added: control R+.**

- For each class, keep the published set.
- Drop as many published words, chosen at random, as V dropped.
- Add as many non-published pool words, chosen at random, as V added.

The arity change per class is therefore identical and only the choice of words differs. On the
pure-noise cache V beats R+'s p95 in **0 of 5** folds, as it should.

**Added prediction V5+:** V beats R+'s p95 (strictly) in ≥ 4 of 5 folds.

⭐ **V5+, not V5, is what decides whether a V1 pass is about the WORDS.**

| V1 | V5+ | reading |
|---|---|---|
| passes | passes | the calibrated words carry content beyond their count. **A result.** |
| passes | fails | the gain is arity: more words acting as a looser decision. **Reported as such, not as vocabulary calibration.** |
| fails | — | the closure branch above |

Unchanged:

- R is still computed and reported as originally registered.
- The strict "beats" (V > p95) applies to both R and R+.
- Nothing else in this file changes.
