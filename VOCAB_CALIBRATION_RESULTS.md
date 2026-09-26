# Vocabulary calibration on LoveDA: the closure fires, and the words replace the scale

**26 Sep 2026.** Pre-registered in `prereg/predict_vocabulary_calibration.md` (`07508de`, plus
amendment 1 for the R+ control in `3fba4ea`), both committed before the cache existed.

- Scripts: `scripts/cache_word_scores.py`, `scripts/vocab_calibrate.py`, tested by
  `scripts/test_vocab_calibrate.py`.
- Reports: `results/vocab/loveda_vocab_{cv,deploy}.{md,json}`.

## The question

The two levers fit `2N` numbers on labelled calibration tiles. The **words** each class is
prompted with are still chosen by hand, and they are the largest lever measured in this project:

- LoveDA `bareland,soil` is worth +4.94 mIoU.
- UAVid `low vegetation` is worth +3.53.

So: choose each class's word set on the same labelled tiles, jointly with the levers.

## The setup

- **36 candidate words**, 5–6 per class, closed before any run.
- **One GPU pass** caches every word's score map (stride 4, all 1669 tiles).
- **Any word set is the max over its channels.** That is the segmentor's own synonym collapse, so
  no vocabulary needs its own GPU run.
- **The search.** Each class tries every non-empty subset of its pool, with per-class τ refit in
  every trial. Then lever 2 is fitted on top.
- **P1 is 5-fold on 1335 / 334 tiles**, with every rung exact over every cached pixel of the
  held-out fold.
- **P2 fits on the recorded 200 calibration tiles** and is verified end to end with `eval.py` on
  the 1469 held-out tiles.

## 1. ✅ The instrument is exact

Rebuilding the three vocabularies already run, from the per-word cache:

| vocabulary | cache, full resolution | cache, stride 4 | recorded `eval.py` |
|---|---|---|---|
| published | 47.37 | 47.38 | 47.38 |
| `k1` | 40.88 | 40.89 | 40.90 |
| `k3` | 45.11 | 45.12 | 45.13 |

⭐ **Three independent `eval.py` runs are reproduced to 0.02 from one cache.** A class prompted with
a word set *is* the max over its words' channels. So the vocabulary is **arithmetic on a cache**,
and any future word question on LoveDA is CPU work.

## 2. ⛔ P1: V1 fails and the closure fires

| comparison | mean | sd | folds + | mean−2sd | gate | catch-all-excluded |
|---|---|---|---|---|---|---|
| B − A (lever 1) | +1.19 | 0.45 | 5/5 | +0.28 | ✅ | +1.39 |
| C − B (lever 2) | +1.25 | 0.70 | 5/5 | −0.15 | ⛔ | +1.53 |
| ⭐ **V − B** (words, with lever 1) | **+1.00** | 0.79 | **4/5** | −0.58 | ⛔ | **+1.53** |
| **VC − C** (words on top of both levers) | +0.25 | 0.44 | 3/5 | −0.63 | ⛔ | +0.63 |
| VC − A (everything) | +2.68 | 1.19 | 5/5 | +0.30 | ✅ | +3.55 |
| O − B (words and τ chosen on the evaluation fold: ceiling) | +2.26 | 0.81 | 5/5 | +0.63 | — | +2.74 |

⛔ **V1 and VC − C both fail the gate. The pre-registered closure fires**: vocabulary calibration is
**not a result on LoveDA**. Per the pre-registration:

- no second candidate pool;
- no alternating of words and scale;
- no second dataset under this file.

⚠️ **One context line that must travel with the negative.** Under the *same* search setup (stride
4, 10k px per tile), **lever 2 also fails the gate**: C − B is +1.25 ± 0.70, where the recorded
full-resolution run at 40k px per tile gave +1.16 ± 0.19. So this protocol is noisier than the
recorded one:

- The means agree with the record (G4).
- The fold spread does not: 0.70 against 0.19.

**V − B and C − B are the same size here: +1.00 against +1.25 on full mIoU, and +1.53 against
+1.53 excluding the catch-all.** The gate is a fixed bar and it was failed; that stands. What the
table does *not* show is that the words are weaker than the scale.

## 3. ✅ The words carry content, not just arity

| fold | V (held-out subsample) | control R p95 | control R+ p95 |
|---|---|---|---|
| 1 | 50.82 | 49.32 | 49.03 |
| 2 | 48.68 | 45.97 | 47.10 |
| 3 | 50.72 | 50.03 | 49.78 |
| 4 | 48.96 | 47.46 | 47.95 |
| 5 | 49.58 | ⛔ 49.71 | ⛔ 49.78 |

V beats **R+**, the matched-arity control, in **4 of 5** folds. On the synthetic pure-noise cache it
beat it in **0 of 5**. So the chosen words are better words, not just *more* words (V5+ holds).

The choices are stable across five disjoint calibration sets:

| class | published | chosen | folds |
|---|---|---|---|
| barren | barren, bareland, soil | **barren, soil** — drops `bareland`, keeps the +34 IoU word | **5/5** |
| agricultural | agricultural | **farmland** (+ agriculture in 4) | **5/5** |
| background | background | **drops the word `background` itself**, uses `clutter` | **5/5** |
| road | road | **highway** | 4/5 |
| water | water | water, **lake** | 5/5 |
| forest | forest, tree | **woodland, trees** (+ forest in 4) | 5/5 |
| building | building, house | house, **rooftop, residential building** | 5/5 |

⭐ **`background` dropping its own name is the sharpest row.** The median presence of `background`
is 0.022 (`WEEK1 §9.2b`): the model cannot see the word. The search replaced it without being told.

## 4. ⭐⭐ P2: verified end to end, and the words equal the scale to 0.01

200 calibration tiles, 1469 held out, `eval.py` at full resolution:

| rung | predicted (cache) | **`eval.py`** | Δ | aAcc | s/img |
|---|---|---|---|---|---|
| A published | 47.65 | **47.65** | 0.00 | 64.07 | 0.99 |
| B + per-class τ | 47.67 | **47.68** | 0.01 | 62.52 | 0.92 |
| C + per-class scale | 49.05 | **49.03** | 0.02 | 63.69 | 0.86 |
| **V calibrated words + τ** | 49.07 | **49.02** | 0.05 | 63.60 | **1.10** |
| VC words + τ + scale | 49.09 | **49.05** | 0.04 | 63.39 | 1.21 |

✅ **V6 holds: every rung is within 0.05 of its prediction.** That is the **ninth verified chain**
in the project, and the first whose vocabulary was chosen by a fit.

> ⭐⭐ **The pipeline confirms it. Fitting the words (49.02) and fitting the scale (49.03) land in
> the same place, and doing both adds +0.02.** They repair the same errors. The per-class table
> agrees: both concentrate on `water` and `forest`, and the catch-all pays under both.

This is the **fourth substitution measured in the project**:

1. TTA ↔ lever 2 (`TTA_RESULTS`);
2. UAVid's one word ↔ lever 2 (63.55 vs 63.62);
3. DLRSD `court` ↔ lever 2;
4. and now a *fitted* LoveDA vocabulary ↔ lever 2.

⚠️ DLRSD is the counter-example: there the words and the levers *added* (+7.15 / +7.14).
Substitution is common, not universal.

⭐ **And it decides which to deploy. The scale is free at inference; the words are not.** The
calibrated vocabulary prompts 16 queries against 11, costing **1.10 s** per image against 0.86 s
(+28%) for the same mIoU. The pixel accuracy agrees: C 63.69 > V 63.60 > VC 63.39.

## 5. Per class (P1, pooled over the five held-out folds)

| class | B | C | V | VC | V − B | VC − C |
|---|---|---|---|---|---|---|
| ⭐ forest | 34.18 | 37.12 | **38.58** | **39.70** | **+4.40** | +2.59 |
| ⭐ water | 58.06 | **62.63** | 60.91 | **63.30** | +2.85 | +0.67 |
| barren | 36.67 | 37.44 | 37.45 | 37.97 | +0.78 | +0.53 |
| road | 54.02 | 54.14 | 54.65 | 54.58 | +0.63 | +0.44 |
| agricultural | 47.28 | 47.71 | 47.68 | 47.69 | +0.40 | −0.02 |
| building | 64.08 | 64.41 | 63.99 | 63.87 | −0.09 | −0.54 |
| ⛔ background | 45.48 | 45.09 | 43.30 | 43.02 | **−2.18** | −2.07 |

⭐ **`forest` is the one class where the words do more than the scale**: +4.40 against the scale's
+2.94, and still +2.59 on top of it. `forest` is LoveDA's worst class and its most-gated one:

- It takes the lowest γ in lever 4 (`PRESENCE_POWER_RESULTS`).
- `woodland, trees` beats `forest, tree` in every fold.

⛔ The catch-all pays 2.18, which is why the full-mIoU gain (+1.00) is smaller than the real-class
one (+1.53). ⚠️ Report both, per `WEEK3 §9h`.

## 6. Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| G1–G3 | the vocabularies reproduce | 47.37 / 40.88 / 45.11 (≤ 0.02 off) | ✅ |
| G4 | lever means within one recorded sd | B − A +1.19 (rec. +1.16), C − B +1.25 (rec. +1.16) | ✅ means · ⚠️ C − B sd 0.70 vs 0.19 |
| G5 | subsample ≈ exact | max \|Δ\| **0.027** | ✅ |
| **V1** | V − B clears the gate, point +0.6 (range +0.2 to +1.5) | **+1.00 ± 0.79**, 4/5 | ⛔ **FAILS** *(mean inside the predicted range)* |
| V2 | O − B < +3.0 | +2.26 | ✅ |
| V3 | `barren` keeps `soil` ≥ 4/5 | **5/5** | ✅ |
| V4 | 0 < VC − C < V − B | +0.25 < +1.00 | ✅ |
| V5 | beats R p95 ≥ 4/5 | 4/5 | ✅ |
| **V5+** | beats R+ p95 ≥ 4/5 | **4/5** | ✅ |
| V6 | `eval.py` within 0.15 | max **0.05** | ✅ |
| **closure** | V1 and VC − C both fail | both fail | ⛔ **FIRES** |

## 7. What this establishes, and what it does not

| | |
|---|---|
| ✅ **the vocabulary is arithmetic on a cache** | three `eval.py` runs reproduced to 0.02 from one GPU pass, so a word question costs CPU, not GPU |
| ✅ **a fitted vocabulary finds real words** | beats the matched-arity control in 4/5 folds; choices stable across folds; drops the invisible `background` |
| ⭐ **words and scale are substitutes on LoveDA** | 49.02 vs 49.03 in `eval.py`, +0.02 for both |
| ⭐ **the scale is the better deployment** | same mIoU, better aAcc, and free at inference (words +28% time) |
| ⛔ **not a result** | V − B fails the gate (+1.00 ± 0.79, one fold negative); the closure fires |
| ⚠️ **bounded** | even peeking at the evaluation fold buys only **+2.26**: the hand-tuned LoveDA vocabulary left little on the table |

⭐ **The one sentence for the paper:** *on LoveDA, choosing each class's words on the same ~200
labelled tiles reaches the same mIoU as the per-class scale (49.02 vs 49.03, verified by `eval.py`)
and adds nothing on top of it (+0.02). The two correct the same errors, and the scale costs nothing
at inference.*

That supports the paper's locus claim, that the gain lives in the label space and the decision
rather than in the features. It is not a new method.
