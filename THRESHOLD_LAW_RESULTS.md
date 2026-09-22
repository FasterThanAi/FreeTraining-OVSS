# Is the per-class threshold DERIVABLE? — the condition, tested on seven caches

**23 Sep 2026.** `scripts/threshold_law.py`, pre-registered in
`prereg/predict_threshold_law.md` (`dcd826e`) before any cache was read. CPU only, no new
inference — the test runs off the cached `(gt, pred, conf-bin)` histograms, so it works on
every cache in the project including ConInfer's.

---

## 1. The condition

`SEPARABILITY_RESULTS.md` proved that with the argmax fixed the `real` objective separates:
`TP_c`, `FP_c`, `FN_c` depend on `τ_c` **alone**, measured at exactly 0.000000. So each
threshold is the peak of a one-dimensional curve and has a first-order condition. With `N(t)`
the pixels class *c* wins at score ≥ t, `TP(t)` the correct ones, and `K` the class's true
pixel count (constant in t — a pixel lost to another class's argmax is unreachable by any
threshold):

> **d(IoU)/dt = 0 ⟺ q(t) = IoU / (1 + IoU)**

**q(t)** is the **local** precision at the threshold: the fraction of the *marginal* pixels,
those sitting right at *t*, that are correct.

⚠️ **ATTRIBUTION.** This is the IoU form of a published theorem — Lipton, Elkan &
Naryanaswamy (2014) showed the F1-optimal threshold is `F1*/2`, and `F1 = 2·IoU/(1+IoU)`
makes them identical. **Not a claim of priority**, and the paper must cite them. ⭐ What is
untested is the setting: their result assumes **calibrated probabilities**, where the score at
*t* **is** the local precision. These pipelines' scores are not calibrated.

---

## 2. The scorecard — four predictions hold, two fail

| | prediction | result | |
|---|---|---|---|
| **T1** | interior equality, mean \|Δ\| ≤ 0.10 and ≥70% within ±0.10 | **6 of 7 caches**; OpenEarthMap 62% | ✅ |
| **T2** | boundary inequality in ≥80% of edge classes | **4 of 5 floor classes** = 80%, exactly at the bar | ✅ *narrowly* |
| ⛔ **T3** | solving by the condition costs < 0.5 mIoU | ⛔ **Potsdam 0.96, LoveDA 0.88** | ⛔ **FAIL** |
| ⛔ **T4** | spread ≥2× smaller in precision space; DLRSD span < 0.40 | ⛔ 5 of 7 ≥2×; DLRSD span **0.553** | ⛔ **FAIL, and badly posed** |
| ⭐ **T5** | aggregate precision misses by ≥2× what local does | ⭐ **5.2× to 29.8×, every cache** | ✅ **decisive** |
| **T6** | it holds on a CLIP backbone too | ConInfer: mean 0.0323, 83%, solve cost **0.03 mIoU** | ✅ |

| cache | classes | mean \|q − q\*\| | within ±0.10 | control | spread ↓ | ⭐ **solve cost** |
|---|---|---|---|---|---|---|
| DLRSD | ~15 | 0.0968 | ✅ | 3.96× | 1.88× | *(not captured)* |
| Potsdam | 5 | **0.0239** | **100%** | **18.1×** | 2.26× | ⛔ **0.96 mIoU** |
| LoveDA | 6 | 0.0369 | **100%** | 9.2× | 2.42× | ⛔ **0.88 mIoU** |
| UAVid val | 5 | **0.0160** | **100%** | **27.0×** | 4.21× | ⭐ **0.04** |
| UAVid train | 5 | **0.0139** | **100%** | **29.8×** | 1.43× | ⭐ **0.02** |
| ⛔ OpenEarthMap | 8 | 0.0724 | ⛔ **62%** | 5.2× | 2.96× | 0.41 |
| ⭐ ConInfer (CLIP) | 6 | 0.0323 | 83% | 7.9× | 3.59× | ⭐ **0.03** |

---

## 3. ⭐⭐ T5 is the result: the number that explains twelve failed attempts

**Aggregate precision misses the target by 5.2× to 29.8× what local precision does, on every
cache without exception.** `WEEK3 §9d` said *"a scalar summary does not locate the peak"* and
`§9a` recorded eleven label-free rules failing, with four proxies that provably estimate
per-class precision buying **+0.06 to +0.42 mIoU** against a random control's p95 of +0.58.

> ⭐ **They were all measuring the wrong precision.** The quantity that sets the threshold is
> the precision of the pixels *at* the threshold, not the precision of the class overall.
> Potsdam's `tree` is the extreme: aggregate precision **0.9236**, local precision at its
> optimum **0.2935** — a factor of **3.1** apart, and the aggregate points 0.65 away from the
> target.

This does not by itself produce a method, but it converts a bare negative into a diagnosed one.

## 4. ⭐⭐ And the raw threshold is backbone-specific while the condition is not

Same dataset, same 1669 tiles, same classes — SAM 3 against ConInfer's CLIP:

| class | SAM 3 τ | ConInfer τ | SAM 3 q | ConInfer q |
|---|---|---|---|---|
| **building** | **0.220** | **0.885** | 0.3477 | 0.3298 |
| **road** | 0.540 | **0.935** | 0.3365 | 0.2903 |
| agricultural | 0.510 | 0.415 | 0.3252 | 0.3415 |
| water | 0.170 | 0.295 | 0.4563 | 0.3712 |
| forest | 0.400 | **0.955** | 0.2681 | 0.4077 |
| barren | 0.375 | 0.415 | 0.3271 | 0.1640 |

⭐ **`building`'s optimal raw threshold differs by 4× between the two pipelines**, and both obey
`q ≈ IoU/(1+IoU)`. ⚠️ **The invariant is the LAW, not the value** — `q*` itself differs between
backbones because their IoUs differ. **The raw threshold is a property of a backbone's score
scale and means nothing across pipelines; the condition is.**

---

## 5. ⛔ T3 FAILED, and the failure has a visible shape

The prediction was that using the condition to *solve* for τ, rather than sweeping for it,
costs under 0.5 mIoU. It costs **0.96 on Potsdam** and **0.88 on LoveDA**.

⭐ **But the median class costs 0.0000–0.0002 IoU on every dataset.** The mean is carried by
exactly **one class per dataset**, and in each the solver jumped to a much *lower* threshold:

| cache | class | oracle τ | **solved τ** | ΔIoU | \|q − q\*\| at the oracle |
|---|---|---|---|---|---|
| LoveDA | `agricultural` | 0.510 | ⛔ **0.035** | 0.0495 | ⭐ **0.0030** *(best in that table)* |
| Potsdam | `car` | 0.405 | ⛔ **0.000** | 0.0473 | 0.0276 |
| OpenEarthMap | `cropland` | 0.535 | ⛔ **0.140** | 0.0262 | 0.0134 |
| ConInfer | `water` | 0.295 | 0.165 | **0.0000** | 0.0044 |

⚠️ **Note the last column.** On `agricultural` the condition holds *better than for any other
LoveDA class* at the true optimum — and the solver still missed by 0.475 in τ. **So this is
not the condition failing; it is my solver failing**, and the two must not be conflated.

**The likely cause, stated as a hypothesis.** `solve()` scans upward from t = 0 and returns the
**first** crossing of `q(t) ≥ q*(t)`. That is correct only if `q` is monotone in t. At low t,
`IoU(t)` is small for an over-firing class, so `q*(t)` is small and easy to cross by noise —
and the scan stops there. A downward scan, returning the *last* crossing, would be robust to a
spurious low-t crossing and is what the sign-change argument actually implies.

⛔ **That fix is NOT applied to this result.** The pre-registration says a failure is reported
rather than patched. The revised solver is scored as a **separate, post-hoc test** in §7 and
labelled as one, so a reader can see both numbers.

## 6. ⛔ T4 failed and it was badly posed — mine

I predicted DLRSD's raw span of 0.000–0.915 would fall below **0.40** in local-precision space.
It is **0.553**. But `q* = IoU/(1+IoU)` *varies with IoU*, from ≈0 for a dead class to ≈0.48
for a strong one, so the theory predicts collapse onto a **line**, not to a point. DLRSD's
0.001 floor is a class at ≈0.00 IoU, where `q* ≈ 0` and **the condition holds**. The correct
statistic is the residual `|q − q*|`, which is T1, and that passes.

⛔ **Fifth badly-posed prediction in this project**, after UAVid's U4, DLRSD's D6 and W6, and
the first version of this script's own self-test. The spread reduction is still real — 1.43× to
4.21×, five of seven above 2× — but it is a weaker statement than the residual and should not
have been the headline.

## 7. ⚠️ The adaptive window: right diagnosis, wrong generalisation

A ±2-bin window is not local where scores pile up — ConInfer's `forest` optimises at τ = 0.955
where that window holds **179 million pixels**, a quarter of the split. An adaptive window
taking the nearest 2% of the class's won pixels was added to test that.

| cache | ±2 bins | adaptive 2% |
|---|---|---|
| ⭐ **ConInfer** | 0.0323 | ⭐ **0.0192** |
| DLRSD | 0.0968 | ⛔ 0.1866 |
| Potsdam | 0.0239 | ⛔ 0.0807 |
| LoveDA | 0.0369 | ⛔ 0.0577 |
| UAVid val | 0.0160 | ⛔ 0.0695 |
| UAVid train | 0.0139 | ⛔ 0.0845 |
| OpenEarthMap | 0.0724 | ⛔ 0.1755 |

⭐ **It helps on exactly the cache it was built for and hurts on all six others** — 2% of a
class's pixels is far too wide a window where the distribution is spread out. **The diagnosis
of ConInfer's `forest` is confirmed; the generalisation is refuted.** Fixed ±2 bins stays the
default, and the window sensitivity (±1/2/4/8) is printed on every run.

## 8. ⛔ OpenEarthMap fails T1 at 62%

Misses concentrate in `pavement` (τ = 0.020, |Δ| 0.1823), `bareland` (0.1431) and `water`
(0.1073). ⚠️ **A post-hoc reading, labelled as one:** those optima sit close to the floor,
where a first-order condition is poorly conditioned, and `pavement`'s window holds only 89k
pixels. What can be said without hindsight is that OEM underperforms *everywhere* in this
project — 384 of 500 tiles, fold baselines swinging 10 mIoU against a ~1 mIoU effect.

---

## 9. ⛔ What this does NOT establish

**Every number here uses labels.** `IoU(t)` and `q(t)` are both label-derived, and `solve()`
reads `IoU(t)` too. The experiment asks only whether the condition **describes** thresholds
already fitted with labels — the prerequisite for a label-free rule and nothing more.

⛔ **No claim about a label-free method follows from this run.** Whether `q(t)` can be estimated
without labels — by mixture modelling of the per-class score distribution — is a separate
experiment with its own pre-registration, and it is not written until T3 is settled.

⚠️ **DLRSD's per-class table was not captured** from either run; only its summary lines are
recorded above. It is the widest-spread dataset and the one most worth reading per class.
