# Pre-registration — a label-free precision curve: the last step, or the end of the line

**Committed 23 Sep 2026, before `threshold_labelfree.py` reads any cache.** Implemented and
characterised on synthetic data only; the characterisation is reported below because it shapes
the expectations and must not be produced afterwards.

## What is left to estimate

`THRESHOLD_LAW_RESULTS.md` §11 reduced this method's supervision to **one object per class**:

| ingredient | status |
|---|---|
| `n(b)`, `N(t)` — counts over predictions | ⭐ already label-free |
| `K` — the class's true pixel count | ⭐ `K = N(0)` costs **0.01–0.33 mIoU** on six SAM 3 caches |
| **`q(b)` — local precision in bin `b`** | ⛔ **still from labels** |

and priced it: a **±0.05** bias on the whole curve costs at most **0.08 mIoU** across seven
caches, **±0.10** at most **0.31**. This estimates `q(b)` with no labels at all.

## The four curves, all from arrays the cache already holds

| | |
|---|---|
| ⛔ `identity` | `q(b) = b/nbins` — **THE NULL.** "The scores are calibrated." This paper's premise is that they are not, so a proxy that cannot beat this is worthless. |
| `agree` | fraction of bin-`b` pixels where the semantic head's top-1 equals the instance head's top-1 |
| `agree_all` | …and both equal the fused prediction |
| `mixture` | two-component Gaussian EM on `logit(score)` per class; `q(b)` is the posterior of the higher-mean component |

⭐ **`agree` is the idea `WEEK3 §9d` tested as a per-class SCALAR** — it estimated precision well
(ρ +0.886, p 0.033) and bought **+0.06 mIoU**. This asks whether it works as a **curve**, which
is a different object and the one the condition actually needs.
⚠️ **`mixture` assumes correct pixels score higher.** That is the calibration assumption in weak
form; a class where it fails is a finding, not a bug.
⛔ Every proxy is **monotonised** (isotonic) before use, because §10 showed the crossing is only
well defined on a monotone curve.

## ⚠️ What the synthetic characterisation already says — run BEFORE these predictions

IoU lost by solving with each curve, across ten synthetic regimes (two separations × five
miscalibrations), true `K`:

| distortion | `identity` | `mixture` |
|---|---|---|
| none (calibrated) | 0.045 / 0.002 | 0.013 / 0.013 |
| squashed ×0.5 | 0.042 / 0.002 | 0.020 / 0.000 |
| power s² | 0.003 / 0.046 | 0.000 / 0.001 |
| power s^0.5 | **0.148** / 0.009 | **0.091** / 0.032 |
| compressed 0.2–0.8 | **0.146** / 0.013 | 0.001 / 0.010 |
| **mean** | **0.0455** | **0.0180** |

⭐ The mixture beats the null in **8 of 10** regimes and is **2.5× better** on average.
⛔ **But 0.018 IoU per class is 1.8 mIoU** — nearly four times the 0.5 gate. **On this evidence I
expect C1 to FAIL**, and I am recording that expectation rather than discovering it afterwards.
⚠️ The one reason it might not: real IoU curves near the optimum are far flatter than these
synthetics (measured plateaus of 11–332 bins, `THRESHOLD_LAW_RESULTS` §10), and §11's
sensitivity sweep was correspondingly forgiving. **Whether real flatness rescues a noisy curve
is exactly what this run decides.**

## Predictions

Scored per cache; a prediction holds overall if it holds on **≥5 of 7**.

| | prediction | my expectation |
|---|---|---|
| ⭐ **C1** *(the gate)* | some label-free proxy costs **< 0.5 mIoU** fully unsupervised — estimated curve **and** `K = N(0)` | ⛔ **I expect this to FAIL** |
| **C2** | the best proxy beats the `identity` null | ✅ expect pass (8/10 synthetic) |
| **C3** | the best proxy's mass-weighted curve error is **< 0.10** | uncertain |
| **C4** | `mixture` beats `agree` | uncertain |
| ⭐ **C5** | `agree` is **biased HIGH** — two heads can agree and both be wrong | ✅ expect pass |
| **C6** | the semi-supervised column (estimated curve, **true** `K`) beats the fully label-free one, so `K̂ = N(0)` is not the dominant error | ✅ expect pass |

## What each outcome means, decided in advance

- ⭐⭐ **C1 holds** → **a label-free per-class calibration algorithm exists**, and every input is a
  count or a curve fitted to unlabelled scores. That is the result this whole line was for, and
  it would need end-to-end verification through `eval.py` before any claim is made.
- ⚠️ **C1 fails but C2 and C3 hold** → the curve is estimable in the right *direction* but not to
  the required accuracy. Report the tolerance (§11) and the achieved accuracy side by side: *the
  gap between what is needed and what is reachable, measured on both sides.* That is a bounded
  negative with a number on each end, which is this project's strongest recurring form.
- ⛔ **C1 and C2 both fail** → **the label-free programme CLOSES.** The condition is reported as
  a descriptive and theoretical result: it explains the fitted thresholds (52/54 exactly), it
  explains twelve failed label-free rules (the 4–30× local-vs-aggregate gap), and **it cannot
  replace the ~200 labelled tiles.** ⛔ **This is an acceptable outcome and must not be softened,
  nor followed by a fifth proxy.**
- ⚠️ **C5 fails** → cross-head agreement is not biased high, which would contradict the
  mechanism; treat the agreement arrays as suspect and check them before reading C1.

## ⛔ The stopping rule, stated because this is the fourth experiment in the line

T3 failed. Isotonic passed but reduced supervision by nothing. Reconstruction passed and made
`K` free. **If this one fails, the answer is the closure branch above — not a fifth proxy.**
`CLAUDE.md` already carries the rule this echoes: *"do not look for a thirteenth statistic."*

## Protocol, fixed now

- `scripts/threshold_labelfree.py`, one pass per cache, CPU only, no new inference
- the same seven caches, 200 bins, every proxy monotonised, `identity` always reported as the null
- both columns always printed: fully label-free (`K = N(0)`) and semi-supervised (true `K`)
- the verdict table is **generated from the prediction list**, as in `threshold_reconstruct.py`,
  so no prediction can go unscored — four already have (T2, T3, I4, I5)
- ⚠️ caches lacking `spred`/`ipred` report the agreement proxies as `nan` rather than silently
  skipping them
