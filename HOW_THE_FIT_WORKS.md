# How the per-class threshold and scale are actually calculated

**Written 23 Sep 2026, after mid-project review feedback.** Two questions were asked and not
answered well on the day:

1. **How are the per-class threshold `τ` and weight `w` actually computed?**
2. **Is there a relationship or a function between IoU and the threshold?**

This file answers both from the code, so the answer can be revised rather than reconstructed.
⭐ Question 2 has a **precise** answer that did not exist at review time — see §5.

---

## 0. The 60-second answers, for a viva

**How τ is computed.** Run the model once on ~200 labelled tiles and save, for every pixel,
three numbers: the true class, the class the model picked, and how confident it was. Nothing
else is ever needed — no image, no re-running the model. Then try every threshold from 0.00 to
1.00 in steps of 0.005, one class at a time, and keep whichever value scores best. Repeat until
nothing changes. It takes seconds on a CPU.

**How w is computed.** The same idea, but the grid is 11 multipliers from 0.40 to 2.50 and the
whole threshold vector is re-fitted inside every trial, because changing a multiplier changes
which class wins and therefore what the thresholds should be.

**Is there a function linking IoU and threshold?** ⛔ **Not to the raw threshold — and we can
prove it.** The same class on the same images optimises at **0.220** under SAM 3 and **0.885**
under a CLIP pipeline. ⭐ **But there is an exact relationship once the threshold is expressed
in the right units.** At the best threshold, the fraction of the *marginal* pixels — the ones
sitting right at the threshold — that are correct is exactly

> **IoU / (1 + IoU)**

---

## 1. What is stored, and why it is enough

One inference pass over the calibration tiles writes, per pixel:

| | |
|---|---|
| `gt` | the true class |
| `pred` | the class with the highest score (the *argmax*) |
| `conf` | that class's score |

These are collapsed into a **histogram** `H[gt, pred, bin]` — a count of pixels for every
combination of true class, predicted class, and confidence bin. **200 bins**, so the threshold
resolution is 0.005.

⭐ **This is the whole reason the fit is cheap.** Every threshold question — "what if `water`'s
threshold were 0.3?" — becomes a sum over that table instead of another pass over the images.
A GPU pass is ~25 minutes; a question about the table is milliseconds.

---

## 2. The rule being fitted

The pipeline already does this, per pixel:

```
pred = argmax_c ( score_c )          # which class wins
if score_pred  <  τ                  # one global number in the baseline
    pred = background                # ... otherwise it is discarded
```

The method changes exactly two things:

| lever | change | acts |
|---|---|---|
| **1 — threshold** | `τ` becomes `τ[pred]`, one per class | **after** the argmax |
| **2 — scale** | `pred = argmax_c ( w_c · score_c )` | **at** the argmax |

⚠️ **Under lever 2 the threshold still compares the RAW score**, not `w·score`. That is
deliberate: if the threshold read the scaled score, `w` would just be a rescaling of `τ` and the
second lever would add nothing. Keeping the threshold on the raw score is what makes them
independent — `w` decides *who wins*, `τ` decides *whether the winner is kept*.

---

## 3. Computing the thresholds — step by step

`scripts/tau_cv.py`, function `fit`.

1. **Grid.** 201 candidate values: `0/200, 1/200, … , 200/200`.
2. **Start from the best single global threshold.** Try all 201 values applied to *every* class,
   keep the best, and set all classes to it. ⭐ This guarantees the result can never be worse
   than the best possible global threshold — the baseline's own design.
3. **Coordinate ascent.** For each class `c` in turn: try all 201 values for `τ_c` with every
   other class held fixed, and keep the best. Then move to the next class.
4. **Repeat** up to 6 passes, stopping as soon as a whole pass changes nothing.
5. **The score being maximised** is mIoU over the **real** classes — the catch-all is excluded
   (`--objective real`). ⚠️ This matters: optimising *full* mIoU lets the search buy the metric
   by repairing an over-predicted catch-all, which is how OpenEarthMap once produced +5.80 while
   land cover got **worse**.

**Cost:** about `201 × N` table lookups, N = number of classes. Seconds.

### ⭐ Why one pass is already the exact answer

With the argmax fixed, a pixel predicted `c` either clears `τ_c` or becomes the catch-all —
**it can never become a different real class**, because lowering a threshold cannot change who
won. So `TP_c`, `FP_c` and `FN_c` depend on `τ_c` **alone**, and the objective is a sum of
independent one-class terms.

**Measured, not assumed: 0.000000 disagreement across 19 class-sweeps on three datasets**
(@SEPARABILITY_RESULTS.md). So coordinate ascent here is **exact, not greedy** — `rounds=1` and
`rounds=6` give identical answers — and the cost is `N×201` instead of `201^N`.

⛔ **This holds only for the real classes.** The catch-all receives every discarded pixel, so
*its* IoU depends on all the thresholds at once. That is why it is excluded from the objective
rather than fitted.

---

## 4. Computing the scales — step by step

`scripts/argmax_reorder.py`, function `fit_scale`.

⛔ **Lever 2 needs more than the histogram.** Changing `w` changes *who wins*, so the scores of
**every** class must be kept per pixel, not just the winner's. That is the `--cache-full` cache,
and it is why lever-2 caches are large.

1. **Grid.** 11 values, log-spaced from **0.40** to **2.50**:
   `0.40, 0.48, 0.577, 0.693, 0.833, 1.00, 1.201, 1.443, 1.733, 2.081, 2.50`.
   ⭐ Log-spaced because what matters is a *ratio* — halving one class is the same kind of move
   as doubling another — and the grid must contain **1.0**, which is the published behaviour.
2. **Start** at `w = 1` for every class, which reproduces the pipeline exactly.
3. **Coordinate ascent.** For each class `c`, try each of the 11 values. **For every trial, the
   entire threshold vector is re-fitted from scratch** (§3, 3 passes), then the result is scored.
   Keep whichever trial scores best.
4. **Renormalise** after each pass so the geometric mean of `w` is 1. ⭐ Only the *ratios* affect
   an argmax, so without this the vector drifts and becomes unreadable — and any claim about an
   individual value would be meaningless.
5. **Repeat** up to 3 passes.

**Cost:** `11 × N × (cost of a full threshold fit)`. Minutes, not seconds — but still CPU-only.

⚠️ **The scale search is NOT exact**, unlike the thresholds. Changing `w` moves pixels between
classes, so the classes are genuinely coupled and coordinate ascent is a heuristic here.
⚠️ **A class finishing at 0.40 or 2.50 wanted to go further**, and its reported gain is a lower
bound. The script prints which classes finished on a boundary; DLRSD `mobile home` and `ship`
both did, which is why the search range became its own ablation (@ARGMAX_SCALING_RESULTS.md).

---

## 5. ⭐⭐ The relationship between IoU and the threshold — the reviewer's question

### First, the part that surprises people: there is NO function `τ = f(IoU)`

**Measured, same dataset, same 1669 tiles, same classes, two pipelines:**

| class | best τ under SAM 3 | best τ under CLIP (ConInfer) |
|---|---|---|
| **building** | **0.220** | **0.885** |
| road | 0.540 | 0.935 |
| forest | 0.400 | 0.955 |

⛔ **A threshold is a property of how a particular model scales its scores. It means nothing
across pipelines, and no formula can map IoU to it.**

### ⭐ But there IS an exact relationship, in the right units

Stop asking *"what value is the threshold?"* and ask *"what is happening at the threshold?"*

Look only at the pixels sitting **right at** the threshold — the marginal ones, the pixels the
threshold is deciding about. Call the fraction of those that are correct the **local
precision**, `q`. Then at the best threshold:

> ## **q = IoU / (1 + IoU)**

| the class's IoU | fraction of marginal pixels that should be correct |
|---|---|
| 0.20 | **0.167** |
| 0.30 | 0.231 |
| 0.50 | **0.333** |
| 0.65 | 0.394 |
| 0.80 | **0.444** |
| 0.90 | 0.474 |

### ⭐ The picture — `scripts/fig_threshold_law.py`

```bash
python scripts/fig_threshold_law.py --cache ~/outputs/loveda_full_all/cache \
    --classes water,forest,road --name LoveDA --out docs/fig13_threshold_law
```

One panel per class, everything on a 0–1 axis: the **IoU curve** being climbed, the **local
precision** `q(τ)` (faint = raw per bin, bold = monotone fit), and the **target**
`IoU/(1+IoU)`. A dotted line marks the IoU peak.

> ⭐ **The dotted line passes through the crossing of the other two curves.** That is the entire
> claim, and a viewer checks it by eye in one second. **This is the slide.**

⚠️ The raw curve is drawn faintly on purpose: it is visibly noisy, which is why the crossing must
be read off a monotone fit — a naive scan of the raw curve costs up to 1.06 mIoU
(@THRESHOLD_LAW_RESULTS.md §10).

### The plain-language version, which is what to say out loud

> **Keep lowering a class's threshold until fewer than about a third of the pixels you are
> letting in are correct. Stop there.**

⭐ **The target is always below 0.5**, and that is the counter-intuitive part worth saying: it is
worth admitting a *majority-wrong* group of marginal pixels, because IoU counts a missed pixel
against you as heavily as a wrong one. A weak class (IoU 0.2) should accept pixels that are only
17% correct; a strong one (IoU 0.8) can demand 44%.

### ⭐ Why it answers "why does `water` get a low threshold?"

`water` is right ~90% of the time it fires but finds only half the water present. Its local
precision stays above the target far down the score range, so the rule says *keep going down* —
and the fit puts it at **0.170** against a global 0.5. `road`, whose precision falls off fast,
crosses the target early and lands at **0.540**. **Same rule, opposite directions.**

### Where it comes from, and the citation that must go with it

With the argmax fixed (§3), write `N(t)` for the pixels class `c` wins at score ≥ t, `TP(t)` for
the correct ones, and `K` for the class's true pixel count. `K` does not depend on `t` — a pixel
lost to *another* class's argmax cannot be recovered by any threshold. Then

```
IoU(t) = TP(t) / ( N(t) + K − TP(t) )
```

and setting `d(IoU)/dt = 0` gives `q = IoU/(1+IoU)` directly.

⚠️ **ATTRIBUTION — say this before someone else does.** This is the IoU form of a published
result: **Lipton, Elkan & Naryanaswamy (2014)** proved the F1-optimal threshold of a *calibrated*
classifier is `F1*/2`, and `F1 = 2·IoU/(1+IoU)` makes the two identical. **We claim no priority
for the identity.** What is new is the setting — their theorem assumes the score *is* a
probability, and these pipelines' scores are not, which is precisely why one global threshold is
the wrong shape.

### What we verified

| | |
|---|---|
| holds on | **6 of 7 caches**, 54 classes, **two backbones** |
| typical error | mean \|q − q\*\| of **0.014 to 0.097** |
| the exception | OpenEarthMap, 62% of classes within ±0.10 |
| ⭐ it makes the search redundant | a monotone precision curve + one count recovers the swept optimum on **54 of 54** classes |
| ⛔ but it cannot be had for free | the curve must be accurate to **±0.05**; four label-free estimators reach only **0.111–0.529** |

@THRESHOLD_LAW_RESULTS.md, and `paper/main.tex` §`sec:law`.

---

## 6. Questions that follow, and the answers

**"Isn't 200 labelled tiles just training?"** No weights change, no gradients are computed, and
the artefact is `2N` numbers. The baseline already tunes its single `τ` per dataset with labels
— this spends the *same* supervision budget on `N` parameters instead of 1. ⭐ On ConInfer and
UAVid it needs **~25** tiles.

**"Why not just derive `τ` from each class's precision?"** Because precision *of the class* is
not the quantity in the formula — precision *at the threshold* is, and they differ enormously:
DLRSD `ship` is **0.910** overall and **0.244** at its own optimum. ⭐ Eleven label-free rules
failed on exactly this confusion, and the gap is **5.2× to 29.8×** across every dataset.

**"Does it overfit 200 tiles?"** Scored by 5-fold cross-validation, calibration and evaluation
tiles always disjoint, and every headline is verified end-to-end by the unmodified `eval.py` on
held-out tiles — LoveDA, Potsdam, UAVid, DLRSD, and DLRSD again on a second vocabulary.

**"Why is the scale search a heuristic when the threshold search is exact?"** Because thresholds
cannot move a pixel between real classes and scales can. §3 proves the first; the second is
stated as a limitation.

**"What happens on a class the model cannot see at all?"** Nothing helps. DLRSD `chaparral`
scores 0.00 IoU at every rung, and neither lever reaches a class the model cannot ground —
only a different prompt did (0.00 → 13.35).
