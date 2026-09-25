# Everything since the two levers — 5 Sep → 25 Sep 2026

**Read this before a review.** Nine results files, one narrative. Every number here is quoted
from the file named beside it; nothing is restated from memory. Where a claim was later
corrected or retired, **the correction is in this file too** — that is the point of it.

**Where we were on 5 Sep.** Lever 1 (per-class threshold `τ`) and lever 2 (per-class scale `w`)
both worked on LoveDA: **+1.18** and **+1.16**, total **+2.32**. One dataset, one pipeline.
Everything below is the work of turning that into a paper.

⭐ **Rough scorecard: 3 things worked, 6 came back null — and 4 of the nulls are worth more than
the positives**, because they close off what a reviewer would otherwise ask.

| # | block | dates | outcome |
|---|---|---|---|
| ① | closing the lever family (3, 4, 5, class selection) | 10–13 Sep | ⛔ all null, family closed |
| ② | the bridge: does the residual come back? | 12 Sep | ⭐ **+79.2% correct vs 36.6%** |
| ③ | three cheap screens (catch-all drop, sliding window, TTA) | 13 Sep | ⛔/⭐ mixed, one process rule |
| ④ | the vocabulary | 13–16 Sep | ⭐⭐ **bigger than our method** |
| ⑤ | datasets four and five (UAVid, DLRSD) | 14–15 Sep | ✅ both positive, verified |
| ⑥ | the scale search range | 17–18 Sep | ⚠️ a trade, not an upgrade |
| ⑦ | pixel accuracy on four datasets | 17–22 Sep | ⭐ 3 positive, ⛔ LoveDA negative |
| ⑧ | scene-adaptive parameters (the proposal's last objective) | 21–22 Sep | ⛔ closed, ⭐ a vocabulary result survives |
| ⑨ | is the threshold DERIVABLE? | 22–23 Sep | ⭐⭐ a closed-form condition |

---

## ① Closing the lever family — "is there a lever 3, 4, 5?" (10–13 Sep)

**Why.** If we claim two levers are the answer, a reviewer asks why not more. Better to have run
them. @HEAD_FUSION_RESULTS.md, @PRESENCE_POWER_RESULTS.md, @AFFINE_RESULTS.md,
@SEPARABILITY_RESULTS.md.

| lever | changes | acts | result |
|---|---|---|---|
| **1** per-class τ | which label a score earns | **after** the argmax | ✅ **+1.18** |
| **2** per-class scale | which class wins | **at** the argmax | ✅ **+1.16** |
| 3 head fusion | the score itself | **before** the argmax | ⛔ +0.04 / +0.22 |
| 4 presence weight | the score itself | **before** the argmax | ⛔ +0.16 |
| 5 affine `w·s+b` | which class wins | at the argmax | ⛔ −0.07 |

> ⭐ **Everything that reshapes the DECISION works; everything that reshapes the EVIDENCE does
> not.** ⚠️ Post-hoc over five levers, **not a law** — the last post-hoc reading here ("the levers
> substitute") was refuted within a week.

**Lever 3 — per-class head fusion.** SAM 3 has two heads and the baseline hardcodes `max(·,·)`;
we fitted a per-class ratio ρ. Potsdam **+0.04 ± 0.11**, LoveDA **+0.22 ± 0.21** — null on both.
⭐ But the fitted ρ recovered SegEarth-OV3's own things/stuff duality **with no supervision**:
Potsdam `car` 2.33 (wants instance) vs `building` 0.53 (wants semantic).
⛔ **And it corrected a claim we had been repeating since week one.** `ANALYSIS §4.5` was quoted
throughout as *"`building` returns 14 instance masks, `road` returns 2"*, read as the instance
head failing on roads. The fit says `road` wants the instance head **most** (ρ 3.83). The answer
was in §4.5's own table, in the column nobody quoted: road's 2 masks score **0.81–0.85**,
building's 14 score **0.51–0.77**. **The fusion follows the scores, which is what `max` reads —
the counts are never seen downstream.**
⛔ **And object scale does NOT decide it**: `building` takes 0.53 at 5 cm and **0.51 at 30 cm**, a
1.04× ratio across a 6× GSD difference. That was a committed prediction, and it lost.

Then we measured **why** it is null: for 5 of 6 real classes the instance head wins ≤3.3% of
pixels, so `max` *is* the semantic head and ρ can only be a no-op or a uniform rescale — lever 2's
family. ⭐ **`road` is the one class with real room (41.8%), and one class in seven cannot move an
unweighted mean.**

**Lever 4 — per-class presence weight** (`s = P · S_pres^γ`). LoveDA full split:
**+0.16 ± 0.36**, null. ⭐ But the fitted γ was predicted in advance and held:
Spearman(median presence, γ) = **+0.886, exact p = 0.017**. `forest` — the most-gated class and
the worst in the dataset — takes the **lowest** γ, in every fold.

**Lever 5 — affine.** **−0.07 ± 0.18**. ⭐ Its finding: `background` is the only class with a
negative bias, i.e. the fit says *"suppress the catch-all where scores are small"* — and
`WEEK1 §7.7` already showed that addresses only 6% of the mechanism. **The fit found the right
thing to do and there was almost nothing to do it to.**

**"Which classes should we calibrate?"** Four arms on LoveDA: all fitted **48.49**, hand-picked
freeze 48.42, inner-CV selection 48.42, ⭐ **choosing on the evaluation fold itself 48.57**.
**Even cheating is worth +0.08, so there is nothing to select. Fit every class.** That closes the
question by an **upper bound**, which is strictly stronger than another failed rule.

**Separability — the proof underneath all of it.** With the argmax fixed, a pixel predicted `c`
either clears `τ_c` or becomes the catch-all; it can never become another real class. So `TP_c`,
`FP_c`, `FN_c` depend on `τ_c` **alone**, the objective is a sum of one-variable terms, and
coordinate ascent is **exact, not greedy** — measured at **0.000000** on all 19 class-sweeps.
⭐ This is why the fit costs `N×201` instead of `201^N`, and it is the foundation block ⑨ rests on.
⛔ It does **not** hold for `--objective all`; an explicit counterexample exists.

---

## ② The bridge between the motivation and the method (12 Sep) — @DISCARD_AFTER_RESULTS.md

**The gap.** The paper opens with *"323 million real pixels are thrown away"* and closes with
*"our method gains mIoU"* — and **nothing connected them.** Nobody had measured how many of those
pixels come back. Every discard figure in the project is at the **published** τ, before either
lever.

LoveDA, 5-fold held out, with an integer accounting identity verified exactly
(`discard_A − discard_X == recovered − newly discarded`):

| rung | discarded | recovered | **of those, correct** |
|---|---|---|---|
| A published τ | 29.25% | — | — |
| B per-class τ | 26.77% | 3.67% | 77.7% |
| **C + scale** | **25.01%** | 4.65% | ⭐ **79.2%** |

> ⭐⭐ **Lowering τ globally recovers at 36.6% correct — 1.73 wrong per right. The per-class rule
> recovers at 79.2% — 0.26 wrong per right. 6.6× more accurate, at twice the hit rate.**

**This is the most direct answer to "why not just lower the threshold?"**, which is the first
question any reviewer asks.

⭐ And it splits exactly on **which way τ moved**: the four classes whose τ went *down* recover
heavily at 88–95% correct (`water` 31.9% → 18.6% at 95.0%); `road` and `agricultural`, whose τ
went *up*, recover almost nothing and get it wrong. **The method is not a recovery method — it is
a decision rule that recovers where recovery is cheap and discards harder where it is not.**
⚠️ My prediction (total barely moves, pure redistribution) was **wrong** — it fell 4.24 points.
✅ Replicated on Potsdam at 64.0% correct. ⚠️ The 1.73 contrast is **LoveDA's** and does not
transfer — Potsdam's published τ is already 0.1.

---

## ③ Three cheap screens, and a process rule (13 Sep)

**Dropping the catch-all from the vocabulary.** @DROP_CATCHALL_RESULTS.md. `background` is
undetectable (median presence **0.022**) yet competes in the argmax — so drop its channel. Before
building anything we counted what **perfect luck** would be worth: **0.20% of real-class pixels,
all `water`, = a mIoU ceiling of +0.146.** Dead in **two minutes of CPU**.

> ⭐⭐ **THE PROCESS RULE THIS ESTABLISHED: compute the peeking-oracle ceiling BEFORE building
> anything.** Levers 3, 4 and 5 each cost a GPU session to disprove; this idea had an equally good
> mechanism story and died in minutes.

⭐ The screen also produced a real finding: background wins the argmax on 1,952,989 real-class
pixels, and **only 4.3% have a runner-up that clears τ**. So **95.7% of what the catch-all
"steals" are pixels where nothing was confident** — it is not out-competing a good answer, it is
winning where there is none. And of the runners-up that do clear τ, **100% are the correct class**.

**Sliding-window inference.** @SLIDING_WINDOW_RESULTS.md. The literature does multi-scale; we
never had. **47.38 → 43.53, −3.85.**
⛔⛔ **My first diagnosis was wrong and was heading into the paper as fact.** I concluded the
per-crop presence gate caused it, which predicts that loosening the gate recovers it. Tested:
loosening it is **worse** (−3.67 to −4.48), because precision collapses (`building` 77.0 → 49.4).
⭐ **So the per-crop gate was suppressing FALSE predictions — a second job for presence gating the
project had not identified.** I advised against running this follow-up and was overruled; running
it was correct, and my record on "this should work" is **0 for 5**.

**Test-time augmentation.** @TTA_RESULTS.md. Average scores over flipped/rotated views. `hflip`
gives **+0.29**, and ⭐ it is the only intervention in the project where **precision and recall
both rise** — the signature of better scores rather than a redistributed decision.
⭐⭐ **But paired fold-by-fold it is ABSORBED by lever 2**: +0.42 at rung A, +0.58 at rung B,
**+0.06 at rung C**. Given the scale, TTA buys nothing. **First measured overlap between two
interventions**, and the scale is the better deal: +1.26 for 200 tiles fitted once, against +0.42
for 2× inference forever.

---

## ④ The vocabulary — and it is bigger than our method (13–16 Sep) — @VOCABULARY_RESULTS.md

**Why we looked.** UAVid's lever 2 gave **+5.89**, and 96% of it was two classes: `tree` (w 2.56)
and `vegetation` (w 0.40). UAVid's class is *low vegetation* and the prompt was the bare word
`vegetation`. **A 6.4× reweighting between two prompts that do not separate is what a bad prompt
looks like from the inside.**

Pre-registered, one line changed, arity unchanged so there is no confound:

| dataset | shipped prompt | official name | Δ mIoU |
|---|---|---|---|
| **UAVid** | ⛔ `vegetation` | *low vegetation* | ⭐ **+3.53** |
| **Potsdam** | ⭐ `grass` | *low vegetation* | ⛔ **−2.71** |

> ⭐⭐ **The same rule — "use the dataset's own class name" — helps one dataset by 3.5 and hurts
> another by 2.7. There is no rule for the vocabulary.** Every training-free OVSS paper inherits a
> hand-written vocabulary and none report it.

⭐⭐⭐ **The substitution result.** Two routes on UAVid: keep the bad prompt and let the method fix
it → **63.55**. Retype one word, then the method → **63.62**. **0.07 apart, per class within ~1.**
Typing two words and fitting a 6.4× reweighting on 200 labelled frames are **substitutes**.
⛔ Lever 2 falls +5.64 → +2.03 once the word is fixed, so **64% of its UAVid gain was the prompt.**
**We found that ourselves and reported it** — which is why the UAVid headline is **+3.22, not
+6.69**. ⛔ `human` does **not** substitute (+5.39 either way): the word cannot help a class that
is merely too timid.

**DLRSD's vocabulary arm** (@DLRSD_RESULTS.md §13) is the cleanest of the three, because it has an
**exact control** — each class is an independent forward pass, so the 14 untouched channels must
be bit-identical: **560 identical, 0 differing.** Every movement elsewhere is therefore **pure
argmax competition**.

⭐⭐ **The finding: `field` was eating its neighbours, and 75% of the fix lands on THEM.**
`field` → `crop field` gains +7.80 for itself and releases **+12.63 `court`, +5.89 `bare soil`,
+5.40 `grass`** — all with unchanged prompts. **The value of a prompt fix is the argmax
competition it stops, not the class renamed.**
⛔ And `chaparral` → `shrubs` is **net negative**: it grounds where the old word did not
(0.00 → 5.19) then takes from `trees` (−9.30). **A prompt that grounds better must still win the
RIGHT pixels.**
⛔ `mobile home` → `trailer` stays dead (0.04) — a **visual** confusion a rename cannot reach.
⭐ **First dataset showing both sides of the vocabulary lever's bound at once.**

---

## ⑤ Datasets four and five (14–15 Sep) — @UAVID_RESULTS.md, @DLRSD_RESULTS.md

Two datasets was "a desk reject". We now have five.

### UAVid — 200 train frames, 20 flight sequences

Baseline **56.86** against a published 54.7 (⚠️ **+2.16 unexplained**, reported as such).
Lever 1 **+1.34 ± 0.39, 5/5**; lever 2 **+5.89 ± 1.51, 5/5**. Verified end-to-end:
**56.86 → 57.92 → 63.55**, predicted 63.55 — **exact**.

⛔⛔ **Three traps, each of which produced a plausible wrong number first:**
1. **`predict()` re-opens the original file and discards mmseg's tensor**, so a `Resize` in the
   test pipeline **does nothing** — UAVid's 3840×2160 frames OOM'd a 16 GB card.
2. ⭐⭐ **UAVid val is 7 flight sequences of 10 CONSECUTIVE frames.** A frame-level 5-fold
   straddled **all 7** groups and reported **+1.05 ± 0.86 (5/5)** where the truth is
   **+0.51 ± 0.95 (3/5)**. **The leak was worth +0.54 mIoU and two folds** — a clean measurement
   of how much a correlated-tile split inflates a result. **The tell was the flat learning curve**
   (positive from 10 tiles, where LoveDA needs 200).
3. The Kaggle repack's "train" is 200 real frames plus **400 augmented copies** — an image and its
   own mirror in different folds is the same pixels on both sides.

⭐ **Thresholds transfer train→val at +1.03**, with a permutation control where **0 of 200
shuffles reached it** (a shuffled vector costs −3.08). ⭐ And the transfer rule is now
**label-free**: across four split pairs the **discard-rate ratio** orders the outcome
(1.01× → +1.03; 2.04× → −0.12; 2.1× → −0.40/−1.11). ⚠️ Four points, two datasets, mixed protocols
— **a consistent ordering, not a law.**

### DLRSD — 2100 images, 17 classes, 21 scene categories

⭐⭐ **Every pixel carries a real class: 0.00% catch-all**, verified to the pixel
(2100 × 256 × 256 = the sum of the 17 class counts, difference **zero**). **That kills three
standing objections at once:**

| objection | why it cannot apply |
|---|---|
| *"the gain is a repaired catch-all"* | there is none — full mIoU **is** catch-all-excluded mIoU |
| *"you inherited a bad global threshold"* | the best **possible** single τ is worth **+0.04**; per-class **+2.99** |
| *"the vocabulary was tuned"* | committed before any inference **and before a config existed** |

Verified **37.27 → 39.04 → 44.42, +7.15**. ⚠️ **The objection it invites instead: no published
baseline to reproduce.** Say so.

⛔⛔ **The bug worth remembering, and it happened twice.** `labels.py` locates the catch-all **by
name**, found none among 17 real classes, and nominated the first — **`airplane` became the
discard target.** One script crashed (lucky); the cache path did **not**, and the oracle sweep
plus a whole 5-fold ran to completion producing **complete, plausible, entirely void tables.**
⭐ **The tell was printed and scrolled past**: a cross-check read 34.63 where another script said
37.89, in a section stating the two must agree. Fixed three ways — the fallback is now **fatal**,
the cache carries a `_meta.json` sidecar with `bg_idx`, and the sink widens the predicted axis.
⚠️ **A warning at the top of a long run is not a safeguard.**

⛔ **Folds are STRATIFIED here, not group-disjoint — the opposite of UAVid**, and measured:
5 classes live in ≤2 of the 21 categories (3 in exactly one), so category-disjoint folds would
leave them with **no calibration pixels** and the impossible ask would read as the method failing.
**Which correction to use is a property of the data, not a house style.**

---

## ⑥ A hyperparameter nobody reports (17–18 Sep) — @ARGMAX_SCALING_RESULTS.md §14

DLRSD's fit put `mobile home` at **2.488 — the grid ceiling** — and it still scored 0.29 IoU. So
the lever-2 search range `0.40–2.50` was **binding**. Pre-registered, then widened to 0.10–10:

| | default | wide | |
|---|---|---|---|
| DLRSD | +5.84 | **+6.88** | `mobile home` 0.29 → **18.35** at a ~108× ratio |
| Potsdam | +4.86 | **+5.52** | clean — no class on a boundary |
| UAVid | +5.89 | 5.65 | |
| ⛔ LoveDA | +1.16 ± 0.19 | **+0.97 ± 0.75** | sd 4×, **fails the gate** at −0.53 |

⛔ **Widening wins on two and loses on two — a bias–variance trade that pays only where a class
was clamped hard.** ⭐ And on DLRSD it **buys mIoU with pixels**: 45.52 mIoU (+1.10) against aAcc
63.66 (**−2.13**). Four rare classes at 7.3% of pixels gain 34 IoU; `buildings`/`water`/`pavement`
at 39.4% pay for it.

⛔ **The headline stays on the pre-registered range.** The wide arm is reported as a **measured
sensitivity** — so a reviewer asking *"why 2.5?"* gets a number instead of a shrug.

---

## ⑦ The other metric — does the PICTURE improve? (17–22 Sep) — @PIXEL_ACCURACY_RESULTS.md

**Why.** Every headline is mIoU, a mean over **classes**. A reader is entitled to ask: of all the
pixels, how many more are now right? That is `aAcc`, weighted by pixel count, so **a rare class
cannot move it.**

| | Δ mIoU | **Δ aAcc** |
|---|---|---|
| DLRSD | +7.15 | ⭐ **+6.79** |
| Potsdam | +5.67 | ⭐ **+3.77** |
| UAVid | +6.69 | ⭐ **+5.57** |
| ⛔ **LoveDA** | +1.38 | ⛔ **−0.37** |

⭐⭐ **A small theorem fell out.** On a dataset whose discard target is **unscored** (DLRSD),
raising a threshold turns correct pixels into discards (−1) and wrong ones into discards (0) — so
**`aAcc` is monotone in τ and the aAcc-optimal threshold is 0 everywhere.** Lever 1 *provably
cannot* raise pixel accuracy there; it pays **−0.49 aAcc** to buy **+1.77 mIoU**. The two metrics
price different things. ⛔ Potsdam does not obey it, because its discard target `clutter` **is**
scored.

⛔⛔ **LoveDA is the first negative, and we chased it to the bottom.** The decomposition closes to
**0.001**: six real classes contribute **+3.30**, `background` alone **−3.67** (recall
69.69 → 59.55 across **36.17%** of all labelled pixels). Every real class improves — `water`
**+15.28**, `forest` **+14.31**.
⭐⭐ **And our own reporting rule resolves it: over real-class pixels only, LoveDA reads
60.89 → 66.06, +5.16.** So it is a **third instance of the catch-all artefact**, and the first in
the **pixel** metric — **aAcc is artefact-free with respect to RARE classes, which is not the same
as artefact-free.** ⛔ Quote the full column as the headline **with the real-class column beside
it**.

⛔ One more row that must travel with the method: the discard rate is **not monotone across our
own rungs** — 42.90% → 33.47% → **35.05%**. Lever 2 *re-discards* 1.58 pp that lever 1 released,
because changing the argmax changes which raw score the threshold reads. **Never call this
"recovering discarded pixels" without that row.**

---

## ⑧ The proposal's last open objective — scene-adaptive parameters (21–22 Sep)

@SCENE_ADAPTIVE_RESULTS.md. *"Extend the correction beyond one vector per dataset"* has sat in the
objectives since the proposal. Priced by its **oracle ceiling first**, per block ③'s rule.

Seven rungs — the important one being the **control M**: keep the *global* vector and simply
suppress classes the scene cannot contain.

| | DLRSD | Potsdam | UAVid |
|---|---|---|---|
| **G** one (w, τ) per scene group | ⭐ **+14.47** | ⛔ −2.03 | +0.39 |
| ⭐ **M** control: global vector, absent classes suppressed | ⭐ **+12.71** | **+0.00** | **+0.00** |
| **G − M** = per-scene *fitting* | **+1.77** | **−2.03** | +0.39 |

> ⭐⭐ **88% of the +14.47 headline was the CONTROL. Per-scene fitting is worth +1.77 on one
> dataset and −2.03 on another.**

⛔ **Scene-adaptive calibration is therefore closed on three datasets.** What survives is a
**scene-conditioned vocabulary**, and it is **DLRSD-only**: UAVid's **oracle** palette, taken from
each tile's own labels, is worth **+0.02**. That is *"there is nothing to see"*, not *"our palette
was too thin"*.

> ⭐ **The precondition, now measured rather than guessed: a scene-conditioned vocabulary pays iff
> scenes genuinely EXCLUDE classes, and 6–7 broad land-cover classes never do.** DLRSD qualifies
> because its 21 categories are different *kinds of place* (`beach`, `harbor`, `freeway`), not
> different instances of one kind. **That is checkable from ground-truth masks in seconds.**

Two sub-experiments:
- ⛔ **"Demote, don't delete" was tested and LOSES**: +12.71 → +10.50 (×0.1) → +7.45 (×0.3),
  monotone. A factor `f` lets an absent class win wherever it clears a `1/f` margin, and the
  suppressed classes are exactly the over-firing ones. **Hard suppression is the setting** — the
  curve confirms the default rather than replacing it.
- ⭐ **The scene-classifier error curve is measured, not extrapolated**: 5% error costs
  **0.12 mIoU**, 10% → +11.51, 20% → +7.43, 40% → **+3.41, still positive**.
  ⛔ My earlier linearisation (*"−0.30 per 1%, vanishing near 48%"*) is **withdrawn** — the curve
  is convex and that rule predicts +0.71 where the truth is +3.41.

⛔ UAVid's nominal **+0.39 is noise**: its own error curve scores **+0.49 at 5% classifier error**
— giving 5% of tiles the *wrong* vector beats giving every tile the right one. ⛔ The script
printed *"per-scene calibration pays"* anyway; `scene_oracle.py` now downgrades that verdict.
**Sixth "tables right, prose wrong" in the project.**

---

## ⑨ The theory — is the per-class threshold DERIVABLE? (22–23 Sep)

@THRESHOLD_LAW_RESULTS.md. Four pre-registrations, each committed before its run.

**The condition.** Separability (block ①) says each τ is the peak of a 1-D curve — and a peak has
a first-order condition:

> ⭐⭐ **`d(IoU)/dτ = 0 ⟺ q(τ) = IoU/(1+IoU)`**, where `q` is the **LOCAL** precision at the
> threshold — the fraction of the *marginal* pixels that are correct.

⚠️ **Attribution is non-negotiable: this is the IoU form of Lipton, Elkan & Naryanaswamy (2014)'s
`F1*/2` result (`F1 = 2·IoU/(1+IoU)`). Cite them; claim no priority.** ⭐ What is new is the
**setting** — their theorem assumes *calibrated* probabilities, and these scores are not.

**Four results:**

1. ✅ **Holds on 6 of 7 caches and both backbones**, mean `|q − q*|` **0.014–0.097**. OEM fails at
   62%.
2. ⭐⭐ **It DIAGNOSES TWELVE FAILED LABEL-FREE RULES.** Every one used **aggregate** precision,
   which misses the target by **5.2× to 29.8×** — every cache, no exception. DLRSD `ship`:
   aggregate **0.910**, local at its own optimum **0.244**. **They were measuring the wrong
   precision.**
3. ⭐ **The raw threshold is backbone-specific and the condition is not.** LoveDA `building`
   optimises at **0.220** under SAM 3 and **0.885** under CLIP — local precision 0.348 vs 0.330.
   **A τ transferred between pipelines is meaningless.**
4. ⭐⭐ **The sweep is REDUNDANT.** A monotone (isotonic) precision curve recovers the swept oracle
   on **52 of 54** classes; rebuilding `IoU(t)` from that curve plus one scalar `K`, never
   consulting the sweep, recovers **54 of 54**. And `K` is nearly free (`K = N(0)` costs
   0.01–0.33 mIoU on SAM 3; ⛔ 1.09 on ConInfer).

⛔⛔ **But the label-free step is CLOSED, and bounded at both ends.** The curve needs **±0.05**
(±0.10 costs 0.31 mIoU); four estimators reach **0.111 to 0.529** — 2–10× too coarse.
**0 of 7 caches pass.** The closure branch was pre-registered and fires: **no fifth proxy.**
⛔⭐ On **5 of 7** caches the **null** wins — assuming the raw score *is* the local precision beats
both clever proxies by 2–4×.

⭐ **The free reframing this licenses, now `sec:law` in the paper:** *a per-class threshold IS a
per-class calibration.* Not N tuned constants — **one rule applied to N differently-miscalibrated
score distributions.** Same arithmetic, and it explains why the vector does not transfer.

⚠️ **Honest scorecard: T3, T4, I3, I4 and C1–C5 all failed.** Two were **mine**, not the data's —
T4 predicted collapse to a *point* where the theory predicts collapse onto a *line*, and I3 was
backwards. Four further predictions were **lost entirely** because I computed them and never
printed them; the verdict table is now **generated from the prediction list** so that cannot recur.

---

## ⑩ The review, and what it found (23–25 Sep)

Two questions were fumbled at the mid-project review: **how τ and w are actually calculated**, and
**whether IoU and the threshold are related**. So:

- **@HOW_THE_FIT_WORKS.md** — 60-second viva answers; what the histogram `H[gt, pred, bin]`
  stores; the 201-value grid and coordinate ascent; why one pass is exact; the 11-value
  log-spaced `w` grid with τ refit inside each trial and geometric-mean-1 renormalisation; and a
  target table (IoU 0.2 → q\* 0.167, 0.5 → 0.333, 0.8 → 0.444).
- **`docs/fig13_threshold_law`** — one panel per class: IoU(τ), the raw local precision faintly,
  the monotone fit boldly, the target dashed, and a dotted line through the IoU peak. ⭐ **The line
  passes through the crossing of the other two curves. That is the whole claim, checkable by eye
  in a second.**

⛔ **And the question "why 0.170 and not 0.175?" found a real bug.** `sec:bound` discussed the
**oracle** sweep while quoting **fitted** numbers — including road's fitted 0.675 as its oracle
(true **0.570**), which would have contradicted the figure on the next page. Fixed, with the
Spearman recomputed on a consistent full-split pair: **ρ = −0.486, exact p = 0.356** over all 720
relabelings, replacing −0.429/0.419. The old pair is preserved in @THRESHOLD_LAW_RESULTS.md §14.

⭐ **0.170 vs 0.175 are different objects and both are right**: 0.175 is the **fitted** threshold
from 200 calibration tiles, 0.170 is the **oracle**. One grid step apart, inside a 29-bin plateau —
which is a good result, not a discrepancy.

---

## Where that leaves the project

| | |
|---|---|
| **datasets** | 5 (LoveDA, OpenEarthMap, Potsdam, UAVid, DLRSD) + ConInfer as a second pipeline |
| **verified end-to-end by `eval.py`** | 7 chains |
| **the method** | LoveDA +2.32 · Potsdam +5.67 · UAVid +3.22 · DLRSD +7.15 · ConInfer +2.51 |
| **closed by measurement** | levers 3/4/5 · class selection · scene-adaptive calibration · the label-free threshold · co-occurrence |
| **the paper** | five datasets, both levers, both metrics, `sec:vocab` / `sec:range` / `sec:pixacc` / `sec:scene` / `sec:law`; 0 errors, 0 undefined, 0 `\todo` |
| ⛔ **what is actually left** | venue decision → page limit → a length pass. **No more measuring.** |

⚠️ **One measurement gap is still visible in a published table**: UAVid has no per-class
pixel-accuracy table. One CPU pass.

### ⚠️ The asymmetry a reviewer will find, so state it first

| | lever 1 | lever 2 |
|---|---|---|
| SAM 3 / LoveDA | +1.18 | +1.16 |
| SAM 3 / Potsdam | +0.75 | **+4.92** |
| SAM 3 / UAVid | +1.34 | **+5.89** |
| SAM 3 / DLRSD | +2.37 | **+5.84** |
| ⛔ CLIP / ConInfer, **LoveDA** | ⭐ **+2.51** | ⛔ **−0.10** |
| ⭐ **CLIP / ConInfer, Potsdam** | **+1.99** | ⭐ **+1.77** *(+2.68 on the wide range)* |

> ⭐⭐ **CORRECTED 25 Sep — both levers transfer to a CLIP backbone.** An earlier version of this
> file said lever 2 was SAM 3-only. **It was measured on one dataset, and that dataset was LoveDA
> — which is also where the scale gains least under SAM 3.** Backbone and headroom were
> confounded. Read the table by **rows**: the scale is small on LoveDA and large on Potsdam under
> *both* backbones.
> ⚠️ Two caveats: 82% of the CLIP-Potsdam gain is two classes, and **3 of 6 prompt lines differ**
> between the two pipelines there, so cross-backbone *magnitudes* are not controlled.
> ⚠️ On ConInfer-LoveDA the −0.10 is also not a flat null: real classes gain **+0.27** excluded
> while `background` pays **−2.31**. @ARGMAX_SCALING_RESULTS.md.

### Readings that were RETIRED — do not quote them

| retired claim | refuted by |
|---|---|
| "the two levers substitute" | @SUBSTITUTION_RESULTS.md — LoveDA's domains span 35× in the τ gain and their scale gains are +1.22 / +1.25 |
| "the scale gain tracks argmax-lost mass" | Potsdam has the **least** argmax-lost mass and the **largest** scale gain |
| "presence gating causes the catastrophic tiles" | `WEEK1 §9.2b` — recovery is uncorrelated with baseline presence (+0.018) |
| "road is a hub" (co-occurrence) | `ANALYSIS §4.3` — it was measuring road's perimeter |
| "scene-adaptive calibration pays" | the control is 88% of it, and it is negative on two of three datasets |
| "−0.30 mIoU per 1% of scene-classifier error" | the curve is convex; it predicts +0.71 where the truth is +3.41 |
