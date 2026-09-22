# Scene-adaptive calibration — closed, and what survives is a VOCABULARY result

**21–22 Sep 2026.** `scripts/scene_oracle.py`, CPU only. *"Extend the correction beyond a single
vector per dataset"* has sat in the objectives since the proposal. Before building anything, the
project's own rule applies: **compute what perfect knowledge would be worth first**
(@DROP_CATCHALL_RESULTS.md killed an idea with an equally good story in two minutes of CPU).

The ladder, every arm on the **same held-out tiles**, pooled over pixels:

| rung | | peeks? |
|---|---|---|
| **A** | published τ, no scale | no |
| **C** | one (w, τ) for the dataset — **the method today** | no |
| **G** | one (w, τ) **per scene group**, fitted on that group's calibration tiles | no |
| **M** | ⭐ **control**: the GLOBAL (w, τ), with classes absent from the group's calibration tiles suppressed | no |
| **S** | control: the **wrong** group's vector | no |
| **O** | oracle: the best existing vector per tile | ⛔ yes |
| **T** | oracle: per-tile thresholds on the global scale | ⛔ yes |

---

## 1. The two datasets disagree completely, and that is the result

| | **DLRSD** (21 UC Merced scene categories) | **Potsdam** (14 source images) |
|---|---|---|
| A published τ | 37.47 | 57.94 |
| **C the method** | **44.59** | **63.52** |
| **G per scene group** | ⭐ **59.06** (+14.47) | ⛔ **61.49** (−2.03) |
| **M presence only** | **57.29** (+12.71) | **63.52** (+0.00) |
| S wrong group | 33.83 (−10.75) | 61.23 (−2.29) |
| O oracle per tile | 60.20 (+15.62) | 69.05 (+5.53) |
| T oracle thresholds | 52.35 (+7.76) | 70.22 (+6.70) |

---

## 2. ⛔ THE VERDICT: scene-adaptive *calibration* is closed. The gain is the VOCABULARY.

**Decompose DLRSD's +14.47:**

| component | value | what it is |
|---|---|---|
| ⭐ **M − C** | **+12.71** | **88%** — knowing which classes occur in the scene, with the *global* vector |
| **G − M** | **+1.77** | 12% — per-scene *fitting*, once the palette is known |
| O − G | +1.14 | what a per-tile oracle adds over the scene label |

> ⭐⭐ **Nine tenths of the "scene-adaptive" gain is not calibration at all — it is class
> presence.** Suppressing the classes a scene cannot contain, while keeping one global parameter
> set, recovers +12.71 of the +14.47. **The script's own verdict line ("per-scene calibration
> pays") reads the total and is wrong; the control is what settles it.**

⛔ **And on Potsdam the same machinery is NEGATIVE.** `M − C` is **+0.00 to the hundredth**,
because every Potsdam group is a crop of the same city and all six classes occur in every group's
calibration tiles — there is no palette to restrict. With the vocabulary effect removed, what
remains is pure per-group calibration, and it **costs 2.03 mIoU**: 14 tiles per group fit a
noisier vector than 196 tiles fit for the dataset. ⭐ **And the wrong group's vector is barely
worse than the right one (−2.29 against −2.03, a 0.26 gap)** — so Potsdam's per-group vectors
carry almost **no** scene-specific information. They are just overfitted.

**The claim that survives, stated narrowly:**

> **Restricting the class list to what a scene can contain is worth +12.71 mIoU on DLRSD and
> +0.00 on Potsdam. Fitting the decision rule per scene is worth +1.77 and −2.03. The first is a
> vocabulary effect and exists only where the scene type predicts the class palette; the second
> is not supported on either dataset.**

⭐ This is `WEEK3 §7b/§7c` arriving from the method side: **the causal locus is the label space,
not the prompt list**, and the largest lever in this pipeline remains which words are offered
(@VOCABULARY_RESULTS.md). It is also free at inference — a class that is not prompted is a
forward pass not run, so a scene-restricted vocabulary is **cheaper as well as better** where it
applies.

---

## 3. Where the DLRSD gain lands, and why it is believable

| class | A | C | **G** | what happened |
|---|---|---|---|---|
| ⭐ `field` | 14.91 | 21.71 | **85.20** | the worst class in the dataset (16.4% precision) stops competing outside agricultural scenes |
| ⭐ `sea` | 41.25 | 51.41 | **85.20** | only beach and harbour scenes may predict it |
| ⭐ `water` | 48.83 | 45.94 | **82.08** | recovers the class both levers *harmed* (−2.73) |
| `buildings` | 61.79 | 61.93 | 75.84 | |
| `tanks` | 24.97 | 36.33 | 64.56 | |
| ⛔ `chaparral` | 0.00 | 0.00 | **0.00** | a class the model cannot ground is unreachable by this too |
| ⛔ `mobile home` | 0.00 | 0.13 | **0.00** | ditto — and the scale could reach it (§14) where presence cannot |

⭐ **`water` is the striking row.** Our own method costs it 2.73 IoU; restricting the vocabulary
per scene takes it to 82.08. The two interventions fix opposite failures.

---

## 4. ⚠️ Four reasons not to over-claim this

1. **DLRSD's scene taxonomy is unusually clean.** 21 UC Merced categories, 100 images each, and
   the category is *in the filename*. Most benchmarks have no such label. Potsdam's groups are
   source images and carry none of the effect.
2. **It needs the scene type at inference.** Not measured yet: how a scene classifier's errors
   propagate. Control S is the warning — **the wrong vector costs 10.75**, nearly as much as the
   right one gains.
3. **The palette comes from 19 labelled tiles per category.** A class that occurs in a category
   but not in those 19 tiles is suppressed wrongly, and the held-out pixels it owns are lost.
4. **Cache arithmetic on a 40k-pixel subsample, not verified end to end.** Everything else in
   this project passes `eval.py` before it is quoted; this has not.

⭐ Points 2 and 3 are now measurable: `scene_oracle.py` gained **rung P** (the palette taken from
each tile's own labels — an upper bound on any palette) and **rung E** (the same rule with a
scene classifier wrong `--err-rate` of the time), plus the share of held-out pixels whose class
its own group palette suppresses.

---

## 5. ⭐ The per-tile headroom is real and remains unreachable

| | DLRSD | Potsdam |
|---|---|---|
| O − C (best existing vector per tile) | +15.62 | **+5.53** |
| T − C (per-tile oracle thresholds) | +7.76 | **+6.70** |
| the oracle keeps the global vector on | 6.2% of tiles | 5.4% of tiles |

**On Potsdam a per-tile oracle is worth +5.53 and the scene label captures none of it** (G is
−2.03). That is `WEEK3 §9d/§9f` again: the headroom exists, and the selector is the part no
label-free rule reaches. ⛔ **Do not start building a selector without naming it in advance** —
this project has twelve bounded failures in that family already.

⚠️ **O is a greedy oracle** (each tile takes the vector maximising its own mIoU, which is not the
same as maximising the pooled metric), so it approximates rather than attains the best assignment.

---

## 6. What this closes, and what it opens

| objective | status |
|---|---|
| *"scene-adaptive parameters"* as **calibration** | ⛔ **CLOSED by measurement**: +1.77 on DLRSD, **−2.03** on Potsdam, and the scene label carries none of the per-tile headroom |
| **scene-conditioned vocabulary** | ⭐ **OPEN and large where the taxonomy allows it**: +12.71 on DLRSD, +0.00 on Potsdam |
| per-tile selection | ⛔ bounded (+15.62 / +5.53) and unreachable without labels |

**Next, in order:** rung P and rung E on DLRSD (CPU, one pass) to price the two risks above; then
an end-to-end `eval.py` verification of rung M *only if* E survives a realistic error rate.

---

## 7. ⭐ The two risks, priced — and a metric trap caught in the deployment step

`--err-rates` and the oracle palette, 22 Sep, same protocol:

| rung | DLRSD | reading |
|---|---|---|
| **M** palette from 19 calibration tiles | **+12.71** | the deployable version |
| ⛔ **P** palette from each tile's OWN labels | **+14.63** | ⭐ the 19-tile palette captures **87%** of a perfect one |
| GT pixels suppressed wrongly | **0.45%** | the finite calibration set costs almost nothing |
| ⚠️ **E** scene classifier wrong 10% of the time | **+11.51** | ⭐ keeps **80%**; ≈ **−0.30 mIoU per 1%** of error |
| S the wrong scene | −10.75 | why E had to be measured |

⭐ **`P − C` (+14.63) and `G − C` (+14.47) land in the same place**, so per-scene *fitting* is not
adding scene-specific calibration — it is mostly rediscovering the palette. The control said that
already; this says it from the other side.
⛔ **The curve has now been RUN (§8) and it corrects this row.** The "−0.30 per 1%" slope was
fitted at the single 10% point and the curve is convex: at 40% error it predicts +0.71 where the
measurement is **+3.41**, and the "vanishes near ~48%" extrapolation is withdrawn. ⭐ What survives
is better than what was claimed: **5% error costs 0.12 mIoU.** Read §8's four measured points.

### ⛔⛔ The trap: per-category mIoU inflates itself when a class is suppressed

`scene_palette_deploy.py` writes one config per scene category so `eval.py` can check the palette.
Its first per-category numbers looked enormous — `agricultural` 13.40 → **38.81** — and roughly
half of that is an artefact:

> **mIoU is a nanmean over classes whose union is non-zero. Suppressing a class removes its false
> positives, its union on that subset falls to zero, and the class silently LEAVES THE AVERAGE.
> The score rises partly because the denominator shrank.**

⛔ **This is the demo bug of `CLAUDE.md` returning** — the one that reported +17.01 where the truth
was +8.65 — inside the very experiment about not predicting absent classes. The script now reports
a **fixed denominator** as well: both rungs averaged over the classes that category's *ground
truth* contains, which is the same set for both and cannot move. On a synthetic built for it, the
artefact reads +16.26 against a true +8.26.

✅ **The pooled figure is immune and needs no correction.** Rung M is accumulated over *all* 1701
held-out tiles, where every class still has ground-truth pixels, so both rungs average over the
full 17. **+12.71 stands; the per-category deltas must be read in the fixed columns.**
⚠️ `eval.py` computes mmseg's mIoU, artefact included, so the per-category passes are an
**instrument check** — do they reproduce the cache arithmetic — and not a gain.

### ✅ The pipeline agrees with the arithmetic — and the per-category view is blind to the gain

One `eval.py` pass on the `agricultural` configuration, 81 held-out tiles:

| | predicted | **`eval.py`** | Δ |
|---|---|---|---|
| mIoU (mmseg's own definition) | 38.81 | **38.86** | ⭐ **0.05** |

✅ So the segmentor applies a 1e-6 class scale exactly as the cache says, and the palette
mechanism is real in the pipeline. ⛔ **That is all this pass establishes.** `eval.py` reports
**15 of 17 classes as `nan`** — their union on these tiles is zero — which is the denominator
artefact in plain sight: the mmseg number rises 13.40 → 38.86 partly because the average now runs
over two classes instead of seventeen.

### ⛔⛔ A per-CATEGORY evaluation cannot see this result, and I nearly recommended one

The fixed-denominator columns say the palette is neutral-to-harmful *inside* a category:

| category | mmseg Δ *(inflated)* | **fixed Δ** | GT classes present |
|---|---|---|---|
| agricultural | +25.41 | **−1.38** | 2 |
| harbor | +16.27 | +0.87 | 6 |
| ⛔ **beach** | +3.89 | ⛔ **−22.60** | 6 (palette keeps 2) |
| denseresidential | +24.19 | +0.02 | 6 |

> ⭐⭐ **The cost of a scene-conditioned vocabulary is LOCAL and its benefit is ELSEWHERE.**
> Suppressing `field` in harbour tiles does nothing for harbour's own score — it raises `field`'s
> **dataset-wide** precision, and `field`'s IoU is computed over every tile at once. A per-category
> metric sees only the cost. **It is structurally blind to the gain**, so it cannot confirm or
> refute +12.71, and the pooled figure — immune to the denominator, since every class keeps
> ground-truth pixels across 1701 tiles — remains the only honest measurement.

⛔ **`beach` is the real warning, not the metric one.** Its palette keeps 2 classes while its
ground truth holds 6, so four classes are deleted outright: 0.57% of pixels, but four zeroes in a
six-class average. **Hard suppression looked too blunt** — so `--suppress 0.1,0.3` was
added to demote an absent class instead of removing it. ⛔ **It was run, and it LOSES: +12.71 →
+10.50 → +7.45 (§8).** Softening lets the over-firing classes back into the argmax wherever they
clear a `1/f` margin, and that costs more elsewhere than `beach` recovers locally.

⭐ **One more thing the pass shows, and it is useful:** under the palette `field` reaches
**97.38% precision at 37.69% recall**. With the competition removed its threshold (0.245, fitted
*under* that competition) is now far too strict. That is exactly the +1.77 that rung G — which
refits per group — recovers, and it says the two must be fitted together rather than stacked.


---

## 8. ⛔ "DEMOTE, DON'T DELETE" IS REFUTED — and the classifier curve is now measured

`scene_oracle.py --suppress 1e-6,0.1,0.3 --err-rates 0.05,0.2,0.4`, 22 Sep, same cache, seed,
stratified calibration draw and 1701 held-out tiles. ✅ Every other rung reproduces the run in §2
to the hundredth (A 37.47 · C 44.59 · G 59.06 · M 57.29 · S 33.83 · P 59.22 · O 60.20 · T 52.35),
so the two arms below are the only thing that changed.

### ⛔ The suppression curve is monotone DECREASING — hard suppression is the best setting

| scale given to an absent class | M − C | keeps |
|---|---|---|
| ⭐ **×1e-6 — delete it** | ⭐ **+12.71** | **100%** |
| ×0.1 — demote it hard | **+10.50** | 83% |
| ×0.3 — demote it gently | ⛔ **+7.45** | 59% |

> ⛔ **I predicted the curve would peak at 0.1 or 0.3, and it does not. Softening the suppression
> costs 2.21 mIoU at ×0.1 and 5.26 at ×0.3, monotonically. The rule is "delete what the scene
> cannot contain", not "down-weight what it is unlikely to contain."**

⭐ **The mechanism is visible in the arithmetic of the argmax.** A factor `f` does not make an
absent class harmless — it makes it win wherever its raw score exceeds `1/f ×` the true class's.
At ×0.3 that is any margin above **3.3×**, and the classes the palette suppresses are exactly the
over-firing ones (`field` fires at **16.39%** precision dataset-wide, §DLRSD §10). They clear a
3.3× margin often enough to give back **59%** of the benefit.

⛔ **And it does not buy `beach` back at a price worth paying.** §7 proposed soft suppression to
repair the category whose palette deletes 4 of its 6 ground-truth classes (fixed-denominator
**−22.60**). The pooled gain falls at every softening step, so whatever is returned locally costs
more elsewhere than it returns. ⚠️ **The per-category fixed-denominator columns were NOT
recomputed under soft suppression** — this run reports the pooled figure only — so the honest
statement is that softening is a net loss pooled, not that `beach` is unrepairable. Repairing it
needs a *per-class* decision (which absent classes to delete), not a global softness knob.

### ⚠️ The scene-classifier curve — measured, and my linearisation was too pessimistic

Nested draws, so a tile wrong at 5% is also wrong at 40% and the curve cannot cross itself:

| scene classifier error | E − C | keeps |
|---|---|---|
| 0% *(rung M, the scene label)* | +12.71 | 100% |
| **5%** | **+12.59** | ⭐ **99%** |
| 10% | +11.51 | 91% |
| 20% | +7.43 | 58% |
| **40%** | ⭐ **+3.41** | 27% |

⭐ **A scene classifier that is wrong one time in twenty costs 0.12 mIoU.** On a 21-category
taxonomy whose categories are as distinct as `beach`, `harbor` and `freeway`, that is a solved
problem, and it is the single strongest argument that this result is deployable rather than an
oracle.
⛔ **§7's "≈ −0.30 mIoU per 1% of error, vanishing near ~48%" is corrected.** That linearisation
was fitted at the 10% point and the curve is **convex**: it would have predicted **+0.71** at 40%
error where the measurement is **+3.41**. The real shape is a steep middle (−0.41 per point
between 10% and 20%) with shallow ends (−0.22 below 10%, −0.20 above 20%). **Quote the four
measured points; do not extrapolate a zero crossing** — it lies outside the measured range and the
convexity makes any linear guess wrong in the pessimistic direction.

⭐ **One coincidence worth noting because it prices the two risks against each other:** a scene
classifier at **20% error** (+7.43) and gentle suppression at **×0.3** (+7.45) cost the same. Both
are ways of letting an absent class back into the argmax, and the method is indifferent to which
route it arrives by.

### What this settles

| | |
|---|---|
| ⭐ the deployed setting | **hard suppression (×1e-6)**, unchanged — the curve confirms the default rather than replacing it |
| ⛔ soft suppression | **closed**, measured and negative at both strengths tested |
| ⭐ the classifier requirement | **≤ 5% error costs ~1% of the gain**; it is still positive at 40% |
| ⚠️ still open | the per-class question `beach` raises — *which* absent classes are safe to delete — which is a different experiment from *how hard* to delete them |
