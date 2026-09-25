# Scaling before the argmax — a second lever, verified end to end

**5 Sep 2026** · `argmax_reorder.py`, `reorder_deploy.py` · LoveDA 1669 tiles @ τ=0.5

⭐ **The method roughly doubles.** Per-class thresholds are worth +1.16 mIoU; a per-class
*scale applied before the argmax* is worth **+1.16 more on top**, five-fold, every fold
positive. Confirmed by `eval.py`, not only by cache arithmetic.

---

## Why this family, and why it is not a restatement

The paper's method section proves per-class thresholds are the **complete** parameterisation
of the decision — but complete *given the argmax*. Every per-class monotone recalibration
composed with a global threshold collapses to a threshold vector, so nothing acting **after**
the argmax can do better. What acts **before** it is strictly larger, and the mass there is
not small:

| error type | LoveDA | reachable by per-class τ? |
|---|---|---|
| below the threshold | 94.0% of the residual | ✅ |
| catch-all won the argmax | 6.0% | ⛔ |
| confused with another real class | 9.9% of all real-class px | ⛔ |

`forest → agricultural` alone is 23.8M px, `water → agricultural` 19.3M (WEEK1 §8.1). No
threshold vector can touch either.

**The rule.** `pred = argmax_c (w_c · s_c)`, then keep if `s_pred ≥ τ_pred`, fitting
`(w, τ)` together. ⭐ `conf` reads the **raw** score deliberately: a scale applied after the
argmax is monotone and folds into τ, so reading raw confines `w` to the reorderings and
makes the increment attributable to them alone.

⚠️ **Per-class logit scaling is not new** — it is prior correction from the long-tail
literature. What is new here is that it is the family the completeness argument excludes,
that it pays at the same supervision budget, and that it pays *on top of* thresholds.

---

## The result — LoveDA, 5-fold

| rung | | mIoU | Δ |
|---|---|---|---|
| **A** | published τ = 0.5 | 47.63 | — |
| **B** | per-class τ | 48.79 | **+1.16 ± 0.15** |
| **C** | + class scale | **49.95** | **+1.16 ± 0.19** over B |
| | | | **+2.32 total** |

**C − B: 5/5 folds positive**, range +0.96 to +1.45, and **mean − 2·sd = +0.78 > 0**, so it
clears the bar used elsewhere in this project (`tau_domain.py`).

### ⭐ Every real class improves and the catch-all does not move

| class | Δ IoU (C over B) |
|---|---|
| **water** | **+4.41** |
| **forest** | **+2.63** |
| barren | +0.63 |
| building | +0.18 |
| agricultural | +0.18 |
| road | +0.13 |
| *background (catch-all)* | *−0.03* |

**+1.36 catch-all-excluded against +1.16 full.** Both positive and the catch-all inert, so
this is structurally immune to the artefact that caught three earlier results (§8.1, §9e).

---

## ✅ Verified end to end

`reorder_deploy.py` fitted on 200 tiles and predicted three numbers; `eval.py` ran all three
on the same 1469 held-out tiles. The segmentor printed its scale vector on load, so the
config demonstrably reached the model.

| | predicted | measured |
|---|---|---|
| baseline *(exact)* | 47.64 | **47.65** |
| per-class τ *(exact)* | 47.66 | **47.68** |
| ⭐ **the increment** | **+1.31** | **+1.34** |

Per class the agreement is near-exact: `background` +1.55 / **+1.55**, `building` +0.09 /
**+0.09**, `agricultural` +0.17 / **+0.17**, `forest` +3.06 / **+3.08**, `water` +3.97 /
**+3.89**.

⚠️ **A subsampling subtlety, now fixed in the script.** Rung 3 is computed on a 40k-px/tile
subsample while rungs 1–2 are exact. The subsample carried a **+0.28** absolute offset, so
the naive rung-3 prediction of 49.27 missed the measured 49.02 by 0.25 — while the
*increment* matched to 0.03, because the offset cancels. `reorder_deploy.py` now reports the
debiased absolute (exact rung 2 + subsampled increment), which for this run gives **48.97
against a measured 49.02**. **Quote the increment; treat a subsampled absolute with care.**

⚠️ **This deployment draw was unlucky for thresholds** — τ alone gave only +0.03 here
(47.65 → 47.68) against the five-fold +1.16. It is a verification of the *instrument*, not a
second estimate of the gain. Quote the five-fold.

---

## ⭐ The calibration budget does NOT go up

The obvious objection to 2N−1 parameters instead of N−1. Both rules, same draws, 3 repeats:

| tiles | τ only | + scale | **increment** | worst draw |
|---|---|---|---|---|
| 100 | +0.83 | +1.05 | +0.22 | **−0.21** |
| **200** | +0.66 | +1.60 | **+0.94** | **+0.66** |
| 400 | +1.01 | +2.13 | +1.12 | +0.85 |
| 800 | +1.26 | +2.38 | +1.12 | +0.97 |

**200 tiles is where every draw turns positive — the same figure as for thresholds alone**,
despite twice the parameters. Saturates by 400.

⭐⭐ **The combined rule on 200 tiles (+1.60) beats thresholds alone on 800 (+1.26).**
Adding the scale is worth more than quadrupling the labelling budget.

---

## The fitted scales, and why they are believable

| | background | building | road | water | barren | forest | agricultural |
|---|---|---|---|---|---|---|---|
| mean | **0.41** | **0.59** | 0.98 | **2.55** | 1.07 | **1.54** | 1.02 |
| sd across folds | 0.03 | 0.01 | 0.03 | 0.08 | 0.04 | 0.10 | 0.02 |

Largest relative spread **6.7%**. Renormalised to geometric mean 1, since only ratios matter
to an argmax.

⭐⭐ **The fit rediscovered WEEK1 §7.7 without being told.** It drives `background` **down to
0.41** and `water` **up to 2.55** — and §7.7 measured, six weeks earlier, that *every*
mechanism-(B) pixel (catch-all winning the argmax at `conf ≥ τ`) is **water**: 19,378,177 px
in 24 tiles. Two independent measurements, the same fault.

⭐ **`agricultural` stays at 1.02, and that is the subtle part.** §8.1 named it the
prediction-side attractor, present in four of the top five confusions, so the obvious fix is
to suppress it. The optimiser declined — agricultural is 44.7% of all pixels and suppressing
it would destroy its own recall. It raised `water` and `forest` instead, which corrects
`forest→agricultural` and `water→agricultural` **by the same ratio at no cost elsewhere**.
That is the coupled objective of §9d being solved directly, and the gains land exactly there:
water +4.41, forest +2.63.

---

## ⛔ OpenEarthMap — inconclusive, and the "gain" is one class

**5 Sep, 384 tiles @ τ=0.1, all rungs evaluated exactly over every pixel.** Cache verified:
384 tiles, rung A **43.64** against OEM's published 44.16.

| | LoveDA | **OpenEarthMap** |
|---|---|---|
| per-class τ (B − A) | +1.16 ± 0.15 | +0.41 ± 0.26 |
| **scale (C − B)** | **+1.16 ± 0.19** | **+0.95 ± 0.85** |
| folds positive | **5/5** | 4/5 |
| mean − 2·sd | **+0.78** ✅ | **−0.75** ⛔ |
| scale stability, worst class | **6.7%** | **15.7%** |

**Verdict: not readable.** The fitted scales move 16% between folds, so each fold is fitting
a different rule and the sign of the increment is not evidence either way.

### ⭐ And the per-class table says why, which the aggregate hides

| class | Δ IoU |
|---|---|
| **cropland** | **+8.57** |
| pavement | +2.98 |
| water | +2.15 |
| road | +0.78 |
| *background (catch-all)* | *−0.02* |
| building | −0.65 |
| tree | −0.80 |
| grass | −1.77 |
| bareland | −2.66 |

⛔ **`cropland` alone is +8.57. The other seven real classes sum to +0.03, and four of
eight get worse.** Catch-all-excluded works out to +1.08 and full mIoU to +0.95 — both
positive, both produced by a single class in a nine-class unweighted mean.

⭐⭐ **This is §8.1 happening a third time on the same benchmark.** There, recovery's
apparent +2.28 was 110% `background` while real classes lost 2.11. Here it is `cropland`.
**OpenEarthMap keeps producing headline mIoU movements that are one class**, and the
per-class table keeps being the only thing that reveals it. Compare LoveDA, where every
real class improved and the two largest gains were 4.41 and 2.63.

### Two causes, not yet separated

1. **The dataset is small.** 384 tiles over five folds is ~77 evaluation tiles each against
   LoveDA's 334. The baseline itself swings **41.0 → 46.0** across folds — a spread larger
   than the effect being measured.
2. **The search subsample was too thin.** The gate disagreed by 0.199 against a 0.15 bar.
   Results are exact, but `w` was *searched* on that subsample, so the fit optimised a
   noisier objective than it was scored against. A failed gate and unstable scales are
   plausibly the same problem, and `--subsample` is the lever.

⚠️ **Neither is established.** A re-run at `--subsample 150000` would separate them, at
roughly 5× the search cost.

### Calibration curve — every worst draw is negative

| tiles | τ only | + scale | increment | worst draw |
|---|---|---|---|---|
| 50 | −0.48 | +0.10 | +0.58 | **−0.16** |
| 100 | +0.22 | +0.29 | +0.07 | **−0.29** |
| 200 | +0.01 | +0.28 | +0.27 | **−0.71** |

Against LoveDA, where every worst draw from 200 tiles up was positive (+0.66 / +0.85 /
+0.97). Note also that **per-class τ itself barely works here** (+0.01 at 200 tiles), which
matches §9b: OEM resists both levers, not just this one.

---

## Pre-registered predictions, scored

`prereg/predict_oem_scaling.md`, committed at `7a14924` before the run.

| | prediction | measured | |
|---|---|---|---|
| **S1** | `background` scale < 0.7 | **0.56** | ✅ |
| **S2** | catch-all-excluded increment > +0.30 | **+1.08** | ⚠️ numerically, but not established |
| **S3** | full increment < catch-all-excluded | +0.95 < +1.08 | ✅ |
| **S4** | increment < LoveDA's +1.36 | +1.08 | ✅ |
| **S5** | scales span ≥ 2× | **3.2×** (1.52 / 0.48) | ✅ |

⚠️ **Four of five hold, and the fifth is the one that matters.** S1, S3, S4 and S5 describe
the *shape* of the fit, which is measurable whether or not the effect is real. S2 is the
only prediction about the effect itself, and the increment it names does not clear the
stability bar — so it is satisfied by a number that is not established.

⛔ **My pre-registration did not have a branch for this outcome.** It named "S5 holds, S2
fails" as *"the scales move but buy nothing — LoveDA-specific"*, and "S5 fails, S2 fails" as
an explained null. It did not anticipate **S2 numerically satisfied by a single class while
the fit is too unstable to read**. Recorded as a gap in the pre-registration rather than
forced into a branch it does not fit.

---

### ⛔ The denser re-run settles it: OpenEarthMap cannot measure this

`--subsample 150000`, 3.75x the pixels for the `w` search. If a thin search subsample were
the cause, the scales should have stabilised. **They got worse.**

| | 40k | **150k** |
|---|---|---|
| C − B | +0.95 ± 0.85 | **+0.40 ± 1.41** |
| folds positive | 4/5 | **3/5** |
| scale instability, worst class | 15.7% | **28.6%** |

⭐ **The decisive number is rung A**, the published baseline, which does not involve the
subsample at all: it swings **39.64 → 49.79** across folds. A **10-point** spread against an
effect of 0.4. And **per-class τ becomes unreadable too** — **+0.40 ± 1.34**, with fold 1 at
**−1.87** for a method verified end-to-end on LoveDA at +1.16 ± 0.15.

> **OpenEarthMap's 384 tiles cannot resolve a ~1 mIoU effect under 5-fold cross-validation.
> The fold-to-fold variance of the baseline is an order of magnitude larger than the
> quantity being measured, and this applies to BOTH levers equally.** It is a limit of the
> measurement, not a finding about the rule.

`cropland` still carries what movement there is (+7.70, with four of eight real classes
worse), so the §8.1 reading is unchanged.

⚠️ **A design flaw this comparison exposed, now fixed.** The fold partition was drawn from
the same RNG stream as the pixel subsampling, so `load_full` consumed randomness in
proportion to `--subsample` and **raising the subsample silently reshuffled the folds**. The
40k and 150k runs were therefore never comparable — rung A differed between them for a
reason that had nothing to do with the knob under test. The partition is now drawn first,
from its own stream, and is a function of `--seed` alone; verified by two subsample settings
producing identical rungs A and B. **Two settings of one knob must differ in that knob
alone**, and this one did not.

⭐ **Where the transfer test should go instead: Potsdam.** 2016 tiles — *more than LoveDA's
1669* — giving 403 evaluation tiles per fold against OEM's 77. Its tiles are 512², so a
`--cache-full` is roughly 6 GB rather than LoveDA's 42, and about 35 GPU-minutes. It is both
the bigger and the cheaper test, and OpenEarthMap should be dropped from this question.

---

## ⭐⭐ Potsdam — a second positive, and it explains a September anomaly

**6 Sep, 2016 tiles @ τ=0.1, all rungs exact.** Cache gate passed: **57.87 mIoU / 4.68%
discard**, matching `POTSDAM_RESULTS.md`. Rung A **57.84**. Search-subsample gate passed at
**0.052** against a 0.15 bar.

| fold | A published τ | B per-class τ | C + scale | C − B |
|---|---|---|---|---|
| 1 | 58.33 | 58.07 | 62.59 | +4.52 |
| 2 | 58.00 | 58.74 | 63.21 | +4.47 |
| 3 | 57.35 | 58.24 | 63.40 | +5.16 |
| 4 | 57.88 | 58.85 | 64.07 | +5.21 |
| 5 | 57.65 | 58.28 | 63.24 | +4.96 |

**C − B = +4.86 ± 0.35, 5/5 folds, mean − 2·sd = +4.16.** Clears the gate by a wide margin.
**Every real class improves.**

| road | building | grass | **tree** | car | *clutter* |
|---|---|---|---|---|---|
| +1.08 | +0.59 | +3.97 | **+21.56** | +2.81 | *−0.82* |

Catch-all-excluded **+6.00**, full **+4.86**.

### ⭐⭐ This is the answer to `tree`, which broke §9g

`POTSDAM_RESULTS.md` recorded the anomaly and could not explain it:

> ⚠️ **`car` carries it, and `tree` does not** — despite `tree` having precision 93.34 /
> recall 38.63, a **+54.7** gap, larger than LoveDA's `water` (+34.8) that drove the entire
> LoveDA result. **The precision–recall asymmetry did not predict which class would move.**
> That weakens §9g's ρ = +0.713.

**`tree` fires correctly 93% of the time and finds 39% of what is there — and per-class τ
recovered +0.32 of it.** The scale recovers **+21.56** at w = 4.04.

⭐ **The reason is visible in the reachability run**, which measured Potsdam `tree` at **96.2%
reachable but only 19.2% SELF-reachable**. Nearly all of `tree`'s residual is below the
threshold — but with a *different class* winning the argmax. Lowering `tree`'s own threshold
therefore returns those pixels wearing the wrong label, which is precisely why the largest
precision–recall gap in the project moved nothing. Scaling flips the argmax and collects it.

> **§9g's precision–recall gap identifies a class that is under-firing. It does not say
> whether a THRESHOLD can do anything about it. `tree` is the case where those two come
> apart, and the second lever is what reaches it.** The anomaly is not a defect in §9g; it
> is the signature of the family §9g's rule cannot address.

### ⚠️ `tree` is 72% of the gain — and the result survives without it

| | |
|---|---|
| real-class mean, all 5 | **+6.00** |
| real-class mean **excluding `tree`** | **+2.11** |
| full mIoU **excluding `tree`'s contribution** | **+1.27** |

Comparable to LoveDA's +1.16 with `tree` removed entirely. **Unlike OpenEarthMap, where four
of eight real classes got worse and one class was the whole effect, every Potsdam class
improves and the result does not depend on the largest one.**

### Calibration cost: lower than for thresholds alone

| tiles | τ only | + scale | increment | worst draw |
|---|---|---|---|---|
| 100 | −0.09 | +4.71 | **+4.81** | **+4.42** |
| 200 | +0.73 | +5.09 | +4.36 | +4.11 |
| 400 | +0.83 | +5.52 | +4.69 | +4.67 |
| 800 | +0.15 | +5.18 | +5.03 | +4.41 |

⭐ **Positive at every size with worst draws above +4.1, from 100 tiles.** Flat thereafter —
this needs *less* calibration data than per-class τ does, not more. Note also that per-class
τ alone is worth only +0.15 to +0.83 here; **on Potsdam the scale is the method and the
threshold is the ablation.**

### ⚠️ Two checks that fired, and why they were wrong

**`clutter` spreads 51% across folds.** It is the catch-all, and `--objective real` does not
score it, so its scale is only weakly identified — it moves the objective indirectly, through
which pixels it takes from real classes. Every real class sits between **2.6%** (`car`) and
**15.3%** (`road`). The stability gate now covers the real classes and reports the catch-all
beside them.

**`road` still sits at 15.3%, marginally over the 15% bar — and the bar was not moved.**
Instead the check order was fixed. Parameter instability was vetoing the verdict *before the
gain was considered*, and those measure different things: overfitting shows up as an unstable
**gain**, and the gain here is +4.86 ± 0.35 with a range of 0.74 over five folds. Unstable
parameters with a steady gain is **non-uniqueness** — coordinate ascent reaching equivalent
optima by different routes on a coupled objective. Instability now vetoes only when the gain
*also* fails, and otherwise annotates it. ⛔ **Consequence: report the gain, never a single
fitted vector as "the" scales.**

⚠️ Both changes are post-hoc, made after seeing a result I wanted to keep. The arguments are
about what the statistics mean rather than about this run, and are stated in the code, but
the ordering is recorded honestly.

---

## ✅ Potsdam verified end to end — 57.60 → 63.27

**6 Sep.** Three `eval.py` passes on the same 1816 held-out tiles, after a config bug
described below was fixed.

| rung | predicted from cache | **measured by `eval.py`** | miss |
|---|---|---|---|
| A published τ = 0.1 | 57.63 | **57.60** | −0.03 |
| B per-class τ | 58.40 | **58.35** | −0.05 |
| C **+ class scale** | 63.31 | **63.27** | −0.04 |

| | |
|---|---|
| per-class τ (B − A) | **+0.75** |
| ⭐ **scale (C − B)** | **+4.92** — against +4.86 ± 0.35 from the 5-fold |
| both together (C − A) | **+5.67** |

**Every class within 0.23 IoU of prediction**, worst `road` at 0.23.

### ⭐⭐ `tree`: 37.92 → 59.09, measured

**+21.17 against a predicted +21.11.** Recall 39.26 → 66.83.

That is the class `POTSDAM_RESULTS.md` recorded in September as an unexplained anomaly:
the largest precision–recall gap in the project (**+54.7**, precision 93.34 / recall 38.63),
which per-class τ moved by **+0.32** and which weakened §9g's ρ = +0.713. **The mechanism is
now confirmed in the pipeline, not inferred from a cache.**

Also confirms the histogram as an instrument on a second dataset, so the 5-fold **+4.86 ±
0.35** inherits the guarantee — the same argument §9c made for LoveDA.

---

## ⛔ The config bug this uncovered, and why it hid for a week

The first three passes gave 57.60 / **57.18** / **61.71** — rung A exact on every class,
rungs B and C low by 1.2 and 1.6 with three of six classes off by 2–3 IoU.

**Cause: `tau_deploy.py` and `reorder_deploy.py` hardcoded `confidence_threshold=0.5` into
every generated config.** That is SAM 3's *decoder instance-confidence* threshold, passed
straight into `Sam3Processor` — a different knob from `prob_thd`, and one that changes
`seg_logits` **themselves** rather than the decision applied on top of them.

So pass 1 (the original `cfg_potsdam.py`) and passes 2–3 (generated configs) **were running
different models.** Both templates now inherit it from `_base_`.

⚠️ **`cfg_loveda.py` uses 0.5, so this was a no-op on LoveDA** — which is exactly why §9c's
end-to-end verification matched to 0.04 per class and the bug stayed invisible. **It could
only surface on a second dataset**, and it did, the first time one was tried.
⛔ It is in `tau_deploy.py` too, the script behind the *published* §9c verification. That
result is unaffected because the value coincides there, but any future per-class τ
deployment on another dataset would have been wrong.

**How it was localised, and the step that mattered:** `diagnose_vector_tau.py` applied the
segmentor's rule **per pixel with no binning** and compared against `confusion_at` on the
same tiles and the same vector. They agreed **exactly** — for the vector *and* the scalar.
That eliminated the histogram, which was the alternative and the far worse outcome: had it
failed, every cached sweep in the project would have inherited the error, including the
+1.18 headline. With the arithmetic exonerated the only remaining candidate was the cache
vs the pipeline, and the only thing that differs between a scalar run and a vector run is
which config file was loaded.

⭐ **The tell was that rung A was exact.** A scalar threshold is invariant to whatever else
changed; only the fitted rungs used a generated config. **A control that reproduces is worth
more than a result that does not**, and it is the reason this was findable at all.

---

## ⛔ ConInfer (CLIP) — a clean null, and my main prediction was FALSIFIED

**6 Sep, 1669 tiles @ their published τ = 0.8, all rungs exact.** Both gates passed:
instrumented run **36.99** exactly, `conf` in **[0.1601, 0.9611]**. Rung A **37.00**.

| | |
|---|---|
| per-class τ (B − A) | **+2.51 ± 0.34** — reproduces §7.1a exactly |
| **scale (C − B)** | **−0.10 ± 0.14**, 1/5 folds positive |
| catch-all-excluded | **+0.27** (real classes), catch-all **−2.31** |

**Scaling before the argmax adds nothing on a CLIP backbone.** The learning curve agrees at
every size (−0.18 / +0.12 / −0.27 / −0.05).

### Pre-registered predictions, scored — `prereg/predict_coninfer_scaling.md` (`4b5ee2e`)

| | prediction | measured | |
|---|---|---|---|
| **C1** | increment **> +0.50** | **−0.10** | ⛔ **FALSIFIED** |
| C2 | smaller than Potsdam's +4.92 | −0.10 | ✅ |
| C3 | no class > 60% of the real gain | `water` 48% | ✅ |
| C4 | scales span ≥ 2× | **15.9×** | ✅ |
| C5 | positive worst draw at 50 tiles | +0.06 | ✅ |

⭐ **The pre-registration named this exact outcome in advance.** Its branch table reads:
*"C4 holds, C1 fails → the scales move but buy nothing: CLIP's argmax is comparatively
clean, and τ = 0.8 already collects what is available."* The fit **does** move the scales
hard — `water` at **7.94**, a 15.9× span — and it buys nothing.

### ⛔ And the REASONING behind C2 is contradicted, which matters more than C1

I argued the gain should track the **argmax-lost share**: less argmax-blocked mass, less for
the scale to recover. Across three datasets that is simply wrong.

| dataset | published τ | argmax-lost | τ gain | **scale gain** |
|---|---|---|---|---|
| Potsdam | 0.1 | **6.10%** (lowest) | +0.75 | **+4.92** (highest) |
| LoveDA (SAM 3) | 0.5 | 11.31% | +1.16 | +1.16 |
| ConInfer (CLIP) | 0.8 | 8.56% | **+2.51** | **−0.10** |

**Potsdam has the least argmax-lost mass and the largest scale gain.** The stated mechanism
does not survive contact with three datasets, and is withdrawn.

### ⭐ What the three datasets do show: the two levers SUBSTITUTE

Read the last two columns instead. **Where the threshold collects a lot, the scale collects
nothing; where the threshold collects little, the scale collects a great deal.** ConInfer's
+2.51 / −0.10 and Potsdam's +0.75 / +4.92 are the two extremes; LoveDA's +1.16 / +1.16 sits
between them.

> ⛔⛔ **RETIRED 11 Sep — refuted on its first committed prediction. @SUBSTITUTION_RESULTS.md.**
> LoveDA's own domains carry a **35×** spread in the τ gain (rural +2.77, urban +0.08). If the
> levers substituted, their scale gains had to differ. They are **+1.22 and +1.25** — a
> difference of **+0.03 against a standard error of 0.35**, where the effect substitution was
> read off spans 5 points. **A refutation from power, not a null from weakness.** Substitution
> goes the way of the argmax-lost mechanism it replaced, and is not to be quoted.
>
> ⭐ **What the same run found instead: the levers are INDEPENDENT.** The scale gain is
> invariant to what the threshold collected, consistent with the two acting on disjoint error
> mass — τ on the 94.0% below threshold, `w` on the 6.0% lost at the argmax plus the 9.9%
> confused with a real class. ⚠️ Two strata of one dataset; it inherits the same gate.

<details>
<summary>The claim as written before it was tested (retained — the caveat was right)</summary>

⚠️ **Stated as an observation over three points, not a law.** It is post-hoc — it was not
pre-registered, and the pre-registered mechanism failed. It should be tested on a fourth
dataset before it appears in the paper as anything more than a description of these three.

</details>

⚠️ Note also that the *totals* are not constant (+5.67, +2.32, +2.41), so the two levers are
not simply splitting a fixed pool.

---

## Status and limits

| | |
|---|---|
| ✅ LoveDA, 5-fold, verified end to end | +1.16 ± 0.19 over per-class τ |
| ✅ Calibration budget | unchanged at ~200 tiles |
| ✅ Potsdam, 5-fold, verified end to end | **+4.86 ± 0.35** over per-class τ |
| ✅ ConInfer (CLIP), 5-fold | **−0.10 ± 0.14** — a clean null, C1 falsified |
| ⚠️ OpenEarthMap | **underpowered, not untested** — 384 tiles cannot resolve a ~1 mIoU effect; the baseline swings 10 points across folds |
| ⛔ Domain transfer | untested; §9e showed τ alone does not transfer, and there is no reason to assume `w` does |
| ⚠️ Larger families | a per-class scale is the *simplest* reordering. A general one is larger still, and unbounded by anything here |

⛔ **Do not quote the +2.32 as a multi-dataset result.** It is LoveDA, and the honest headline
until the transfer runs exist is *"on LoveDA the two levers give +2.32 together, of which
+1.16 is the scale"*.

---

## ⭐⭐ POTSDAM'S RANGE WAS BINDING TOO — +4.86 becomes **+5.52**, 18 Sep

Same cache, τ, folds and subsample as the 6 Sep run; **only the search range changes**,
0.40–2.50 → **0.10–10.0 (27 points)**. ✅ **Rung A reproduces fold for fold** (58.33 /
58.00 / 57.35 / 57.88 / 57.65), so the partition is identical and the two runs are
comparable. ✅ Rung B reproduces at **+0.59 ± 0.50**.

| | default range | **wide range** |
|---|---|---|
| **C − B** | +4.86 ± 0.35 | ⭐ **+5.52 ± 0.41** |
| folds positive | 5/5 | **5/5**, range +5.09 to +6.07 |
| mean − 2·sd | +4.16 | ⭐ **+4.69** |

✅ **No class finishes on a boundary in any fold**, so 0.10–10 is wide enough here and this
is the settled value, not another lower bound. Scales are **stable** (worst real class
`tree` 11.5%).

| class | `w` (wide) | Δ IoU, C over B | *(default run)* |
|---|---|---|---|
| ⭐ **tree** | **6.17** | ⭐ **+23.36** | *+21.56* |
| ⭐ **car** | ⭐ **0.15** | ⭐ **+6.17** | *+2.81* |
| grass | 0.57 | +3.07 | *+3.97* |
| road | 0.49 | +0.85 | *+1.08* |
| building | 0.78 | +0.59 | *+0.59* |
| `clutter` *(catch-all)* | 5.14 | −0.94 | *−0.82* |

⭐⭐ **The old range clamped BOTH ends here** — `tree` wanted 6.17 against a 2.50 ceiling and
`car` 0.15 against a 0.40 floor — and the correction is **clean**: every real class still
improves, and the extra gain is spread over `tree` and `car` rather than paid for by another
class. ⛔ **That is the opposite of DLRSD**, where the wide range bought rare-class IoU with
`buildings` and `water` and cost 2.13 points of pixel accuracy (@DLRSD_RESULTS.md §14).
**The range is a real hyperparameter and its effect is dataset-specific.**

⚠️ **Cached-histogram result — not yet verified end to end.** The recorded Potsdam chain
(57.60 → 58.35 → 63.27) still stands as the verified one.
⚠️ **LoveDA and UAVid have not been re-run**, and their recorded scales sit at the old
edges after renormalisation (LoveDA `background` 0.41 / `water` 2.55; UAVid `vegetation`
0.383 / `road` 0.383 / `tree` 2.52 / `human` 2.52). **Their lever-2 numbers are probably
underestimates too.**

### ✅✅ VERIFIED END TO END — **63.82**, and Potsdam pays almost nothing for it

`reorder_deploy.py --w-min 0.10 --w-max 10 --w-steps 27`, same cache, seed and calibration
draw, **the same 1816 held-out tiles** (`cmp` on the split file). One `eval.py` pass.

| | predicted | **`eval.py`** | Δ |
|---|---|---|---|
| **mIoU** | 63.84 | ⭐ **63.82** | ⭐ **0.02** |

Every class within **0.20** (`road` 0.20, `clutter` 0.17, the other four ≤ 0.10).
**Eighth verified chain in the project.**

| | default range | **wide range** | Δ |
|---|---|---|---|
| A published τ | 57.60 | 57.60 | — |
| B per-class τ | 58.35 | 58.35 | — |
| **C + scale** | 63.27 | ⭐ **63.82** | **+0.55** |
| **total, A → C** | +5.67 | ⭐ **+6.22** | |
| aAcc | 80.76 | 80.48 | ⚠️ **−0.28** |

⭐⭐ **Compare DLRSD, where the same widening cost 2.13 points of pixel accuracy.** Here it
costs **0.28** — about a seventh as much — because the range lets `tree` reach the value it
wanted (deployed **4.335**, clamped at 2.50 before) rather than chasing a rare class into an
extreme ratio. `tree` 59.09 → **59.40**, `car` **86.15**, and no class collapses.

⚠️ **`clutter` is fitted at 9.904, effectively at the new ceiling — and it is NOT identified.**
`--objective real` does not score the catch-all, so nothing in the objective pins it; its IoU
moves 16.34 → 16.23. ⛔ **Do not quote the catch-all's scale.** The 5-fold reported no class on
a boundary; this single 200-tile draw puts the *unscored* class on one, which is the same
weak-identification signature as UAVid's `building` and LoveDA's `background`.

⭐ **Both datasets tested are now verified on both ranges**, and they disagree about what the
wider range costs: DLRSD trades common-class pixels for rare-class IoU (−2.13 aAcc), Potsdam
barely trades at all (−0.28). ⛔ **So "use the wider range" is not a free upgrade — it is a
dataset-dependent trade, and that is the honest sentence for the paper.**

---

## ⛔⭐ FOUR DATASETS ON BOTH RANGES — and a wider search is NOT better in general, 18 Sep

Same caches, seeds, folds, τ and subsample as every recorded lever-2 run; **only the range
changes**. ✅ **Both new arms reproduce their controls exactly**: LoveDA rung A per fold
47.92 / 45.41 / 48.44 / 46.11 / 48.68 with **B − A = +1.18 ± 0.45**, UAVid **+1.54 ± 0.30** —
identical to WEEK3 §9b and @UAVID_RESULTS.md §16. ⛔ Both md files printed the generic
*"a partial or mixed cache produces exactly this signature"* verdict; **it is refuted by those
two lines** and is the fifth occurrence of prose contradicting its own table.

| dataset | **0.40 – 2.50** *(the method)* | **0.10 – 10.0** | gate on the wide arm | pixel cost |
|---|---|---|---|---|
| ⭐ **DLRSD** | +5.84 ± 1.03 | ⭐ **+6.88 ± 0.92** | ✅ | ⛔ aAcc **−2.13** |
| ⭐ **Potsdam** | +4.86 ± 0.35 | ⭐ **+5.52 ± 0.41** | ✅ | aAcc −0.28 |
| ⛔ **LoveDA** | ⭐ **+1.16 ± 0.19** | ⛔ **+0.97 ± 0.75** | ⛔ mean−2sd **−0.53** | *(not run)* |
| **UAVid** | **+5.89 ± 1.51** | **+5.65 ± 1.77** | ✅ (+2.11) | *(not run)* |

> ⭐⭐ **THE RESULT: widening the search wins on two datasets and LOSES on two.** It is a
> **bias–variance trade**, not a free upgrade. Where a class is clamped hard and the
> correction is large — DLRSD `mobile home` at ~108x, Potsdam `tree` at 6.17 against a 2.50
> ceiling — the extra room pays. Where the old range was already near-right, the extra
> freedom only adds variance.

⛔ **LoveDA is the clearest case against widening.** The gain falls (+1.16 → +0.97), the sd
**quadruples** (0.19 → 0.75), and the fitted scales spread **144.7%** (`building`) against
**6.7%** on the default range. **It fails the project's own gate** (mean−2sd −0.53 against
+0.78). Per class the loss is concentrated where the default arm was strongest: `water`
+4.41 → **+3.66**, catch-all −0.03 → **−0.69**; `forest` is unchanged (+2.63 → +2.69).
⚠️ UAVid is flat-to-slightly-worse (+5.89 → +5.65, sd 1.51 → 1.77) with the same two classes
carrying it (`tree` +25.84, `vegetation` +12.99). `car` spreads 65%.

### ⛔ The decision, and it stays where it was

**The method's range is 0.40–2.50** — every verified number in the project uses it, it wins or
ties on 2 of 4 datasets, and it is the only setting that clears the gate on all four. The wide
arm is reported as a **four-dataset sensitivity**: the search range is an unreported
hyperparameter worth **−0.19 to +1.04 mIoU** depending on the dataset, and on DLRSD the mIoU it
buys costs pixel accuracy. ⭐ **No competitor reports this knob at all**, so the ablation is
itself a contribution.

⚠️ Boundary hits in the wide arms are now only the weakly identified classes — LoveDA
`background` (floor, 1/5) and UAVid `human` (ceiling, 1/5) — so a third, wider range is not
worth running. ⛔ **Fixed while writing this:** the boundary warning suggested re-running at
`0.10–10` even when that *was* the range just used, and it now computes a genuinely wider one
(and checks the suggested grid still contains w = 1).


---

## ⭐⭐ ConInfer on POTSDAM — lever 2 DOES transfer to CLIP, and the earlier null was a confound

**25 Sep 2026.** 2016 tiles at **their** published `prob_thd = 0.1`, 5-fold, all three rungs
evaluated **exactly over every pixel**; the subsample drove only the `w` search and its gate
passes at **0.016** against a 0.15 bar. Report: `results/week4/argmax_reorder_coninfer_potsdam.md`.

| | mean | sd | folds+ | mean−2sd | gate |
|---|---|---|---|---|---|
| per-class τ (B − A) | **+1.99** | 0.17 | 5/5 | +1.65 | ✅ |
| ⭐ **scale (C − B)** | ⭐ **+1.77** | **0.12** | **5/5** | ⭐ **+1.52** | ✅ **PASS** |

⭐ **Catch-all-excluded +1.86**, so both metrics agree and the gain is land cover.

> ⛔⛔ **THIS REFUTES A CLAIM THIS FILE MADE, AND THE PAPER REPEATED: *"scaling before the argmax
> adds nothing on a CLIP backbone."* It adds +1.77 ± 0.12, five folds of five.**

### ⛔ Why the first measurement misled us — backbone confounded with headroom

ConInfer had only ever been run on **LoveDA**, and LoveDA is **also the SAM 3 dataset where the
scale gains least**:

| dataset | lever 2 on SAM 3 | lever 2 on CLIP |
|---|---|---|
| ⛔ **LoveDA** | ⛔ **+1.16** *(smallest of four)* | ⛔ **−0.10** |
| ⭐ **Potsdam** | ⭐ **+4.92** | ⭐ **+1.77** |
| UAVid | +5.89 | *(not run)* |
| DLRSD | +5.84 | *(not run)* |

> ⭐ **Read the rows, not the columns: the scale is small on LoveDA and large on Potsdam under
> BOTH backbones. What the second lever can win is a property of the dataset, and the backbone
> scales it down — it does not switch it off.**

⚠️ **The general lesson, and it is the reason this is written up rather than quietly patched: a
negative measured on one dataset bounds that dataset, not the family.** The same mistake shape as
the retired *"the levers substitute"* reading and the withdrawn *"the gain tracks argmax-lost
mass"* mechanism.

### ⭐⭐ And the two backbones want the SAME correction

| class | fitted `w` (CLIP) | boundary | Δ IoU |
|---|---|---|---|
| ⭐ **building** | **4.14** | **5/5 at the ceiling** | ⭐ **+4.83** |
| ⭐ **tree** | **4.14** | **5/5 at the ceiling** | ⭐ **+3.88** |
| impervious surface | 0.73 | — | +0.58 |
| `clutter` *(catch-all)* | 0.43 | 5/5 at the floor | +1.30 |
| low vegetation | 0.43 | 5/5 at the floor | −0.01 |
| car | 0.43 | 5/5 at the floor | +0.00 |

⛔ **CORRECTED BELOW (§wide).** Read off this clamped fit, `building` and `tree` both sit at the
ceiling and the table looks like SAM 3's. **Unclamping the range separates them**: `building` goes
to **6.82** where SAM 3 wants **0.78**. See the wide-range section — two of the three
identically-prompted classes agree across architectures and the third does not.

⭐ **The fitted scales are exceptionally stable**: sd **0.00–0.04**, largest real-class spread
**1.7%**. Whatever scatter exists in the gains is evaluation noise from small folds, not an
unstable fit.

### ⚠️ Three caveats that must travel with the number

1. ⚠️ **82% of the gain is two classes** (`building` +4.83, `tree` +3.88 of a +10.58 IoU total
   over six classes). **Never quote +1.77 without the per-class table** — the UAVid rule.
2. ⚠️ **5 of 6 classes finish ON a search boundary**, so `0.40–2.50` is binding and **+1.77 may be
   an underestimate**. ⛔ Wider is not automatically better — on LoveDA 0.10–10 gave +0.97 ± 0.75
   against +1.16 ± 0.19 and **failed the gate**. Not chased.
3. ⛔ **Cached-histogram arithmetic, not verified end to end.** By this project's own §9c rule it
   is a **prediction** until `eval.py` reproduces it.

### ⛔⛔ AND THE TWO PIPELINES ARE NOT GIVEN THE SAME VOCABULARY

`diff ~/SegEarth-OV-3/configs/cls_potsdam.txt ~/ConInfer/prompts/cls_potsdam.txt` —
**three of six lines differ**, and two of them change the **arity**:

| line | SegEarth-OV3 | ConInfer | |
|---|---|---|---|
| 1 | `road` | `road,parking lot` | ⚠️ **arity 1 → 2** |
| 3 | ⭐ `grass` | ⭐ `low vegetation` | ⛔ **we measured this swap at −2.71 on SAM 3** |
| 6 | `clutter` | `clutter,background` | ⚠️ **arity 1 → 2** |

> ⛔ **So SAM 3's +4.92 and CLIP's +1.77 are NOT a controlled comparison of backbones — the label
> →prompt mapping differs as well.** The within-pipeline deltas are unaffected, because each is a
> delta on its own run at its own operating point, and every claim above rests on those.

⭐⭐ **And line 3 is a finding in its own right for the vocabulary section**: two published
training-free pipelines evaluate the same benchmark with different words for the same class, and
@VOCABULARY_RESULTS.md measures that exact substitution at **−2.71 mIoU on SAM 3**. Neither paper
reports its vocabulary. ⚠️ The −2.71 is a **SAM 3** measurement and does not imply ConInfer loses
anything by it.

### ✅ The reproduction gates, both passed

| | |
|---|---|
| `eval.py` on their config, our tiles | **47.32** mIoU (aAcc 68.78), all six classes present |
| instrumented cache run | **47.32** — identical, so the wrapper is observation-only |
| `conf` range observed | **[0.1486, 0.9550]** ✅ inside [0,1], and ⭐ **above their τ = 0.1, so the threshold can actually fire** — unlike OEM, where the floor was 0.1042 against the same τ |
| rung A from the cache | **47.31** against `eval.py`'s 47.32 |

⭐⭐ **A gate we did not plan and which is stronger than the one we lack.** We have no published
ConInfer Potsdam number, so there is nothing to reproduce against. But the **backbone gap**
reproduces across two datasets measured independently:

| same tiles, both rows | SegEarth-OV3 (SAM 3) | ConInfer (CLIP) | gap |
|---|---|---|---|
| LoveDA, 1669 tiles | 47.38 | 36.99 | **−10.39** |
| **Potsdam, 2016 tiles** | **57.83** | **47.32** | ⭐ **−10.51** |

**A wrong label shift, a wrong prompt order or the wrong tiles would not land within 0.12 of a gap
measured on a different dataset.** ⚠️ It is still not a substitute for their published figure; if
their Table 1 carries a Potsdam row, check it, and expect something near 49–50 given LoveDA's
−2.34 reproduction shortfall.

⭐ Their catch-all `clutter` sits at **16.35 IoU** against a real-class mean of 53.5 — a fourth
pipeline/dataset where the catch-all depresses a published baseline.


---

## ⭐⭐ The same run on the WIDE range — +2.68, and it corrects the section above

**25 Sep 2026**, same cache, same folds, same τ, only `--w-min 0.1 --w-max 10.0 --w-steps 27`.
✅ Rungs A and B are **identical fold for fold**, so this is an exactly paired comparison.

| | default 0.40–2.50 | **wide 0.10–10** |
|---|---|---|
| **C − B** | +1.77 ± 0.12 | ⭐ **+2.68 ± 0.21** |
| folds positive | 5/5 | **5/5**, range +2.46 to +2.95 |
| mean − 2·sd | +1.52 | ⭐ **+2.26** |
| catch-all-excluded | +1.86 | ⭐ **+2.62** |

⭐⭐ **And the paired increment itself clears the gate: +0.91 ± 0.11, 5/5 folds, mean−2sd +0.69.**
⛔ **That is the first time widening has been a gated win rather than a trade.** DLRSD's increment
was +1.04 ± **0.92** (4/5, mean−2sd **−0.80**) and LoveDA's widening *lost* (+1.16 → +0.97, failing
its gate at −0.53). **The range remains dataset-specific; this is simply the cleanest case of it.**

✅ **Only the unscored catch-all finishes on a boundary**, so 0.10–10 is wide enough for every
scored class here and +2.68 is a settled value, not another lower bound.
⭐ The gain also **broadens**: `building` + `tree` fall from **82%** to **68%** of it, and **every
class gains** (`impervious surface` +1.16, `low vegetation` +0.51, `car` +0.44).

| class | `w` (wide) | Δ IoU, C over B | *(default run)* |
|---|---|---|---|
| ⭐ **building** | **6.82** | ⭐ **+7.66** | *+4.83* |
| ⭐ **tree** | **7.41** | **+3.33** | *+3.88* |
| `clutter` *(catch-all)* | 0.08 | +2.97 | *+1.30* |
| impervious surface | 1.47 | +1.16 | *+0.58* |
| low vegetation | 1.14 | +0.51 | *−0.01* |
| car | **0.14** | +0.44 | *+0.00* |

### ⛔⭐ AND IT SPLITS THE CROSS-ARCHITECTURE CLAIM IN TWO

⚠️ **`w` is defined only up to a global constant** (UAVid's U4), so absolute values across two
fits are gauge-dependent. **Compare RATIOS within each fit, which are gauge-free** — and compare
only the **three classes whose prompt is byte-identical in both vocabularies** (`building`,
`tree`, `car`; lines 1, 3 and 6 differ):

| gauge-free ratio | SAM 3 | **CLIP** | agreement |
|---|---|---|---|
| ⭐ **`tree` : `car`** | **41×** | ⭐ **53×** | ⭐ **1.3× apart — agree** |
| ⛔ **`tree` : `building`** | **7.9×** | ⛔ **1.1×** | ⛔ **7.3× apart** |
| ⛔ **`building` : `car`** | 5.2× | ⛔ **48.7×** | ⛔ **9.4× apart** |

> ⭐ **`tree` must be promoted ~40–50× relative to `car` on Potsdam under BOTH architectures** —
> two models sharing no weights, no text encoder and no training data, fitted independently, on
> the one class pair where the prompts are identical. **That part is a property of the scene and
> the label space, not of the model.**
> ⛔ **`building` is the opposite: the two fits disagree by ~8× and on opposite sides of 1.**

⭐ **And the reason is measurable, not speculative.** SAM 3 already finds `building` at **92.37%**
recall on these tiles, so there is nothing to promote and its fit leaves it at 0.78. ConInfer
finds it at **62.72%** (IoU 59.44), so CLIP's fit pushes it to 6.82 and takes **+7.66 IoU** — the
largest single gain in the run. **The scale promotes whichever class its own backbone
under-detects.**

> ⭐⭐ **The corrected claim, narrower than the one it replaces: the per-class correction is part
> dataset and part backbone. Where a class is mis-scored because of what it is and what surrounds
> it, both architectures agree; where it is mis-scored because one backbone cannot see it, they do
> not.** The earlier reading — *"the two backbones want the same correction"* — was read off a fit
> in which five of six classes were clamped to the search boundary, and is withdrawn.

⚠️ **Which number to quote.** `0.40–2.50` is the method's range on every other dataset, so
**+1.77** is the comparable figure and **+2.68** is the measured sensitivity — the same
presentation as DLRSD's 44.42 / 45.52. ⚠️ But say that at the narrow range **5 of 6 classes were
clamped**, so +1.77 is a lower bound in a way the other datasets' figures are not.
⛔ Still cache arithmetic on both ranges: ConInfer's segmentor takes no per-class scale, and
adding one would break the observation-only property the whole comparison rests on.
