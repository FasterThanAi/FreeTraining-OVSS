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
| ⛔ **T3** | solving by the condition costs < 0.5 mIoU | ⛔ **fails on 2 of 7 — and the post-hoc fix also fails on 2 of 7, different ones** | ⛔ **FAIL** |
| ⛔ **T4** | spread ≥2× smaller in precision space; DLRSD span < 0.40 | ⛔ 5 of 7 ≥2×; DLRSD span **0.553** | ⛔ **FAIL, and badly posed** |
| ⭐ **T5** | aggregate precision misses by ≥2× what local does | ⭐ **5.2× to 29.8×, every cache** | ✅ **decisive** |
| **T6** | it holds on a CLIP backbone too | ConInfer: mean 0.0323, 83%, solve cost **0.03 mIoU** | ✅ |

| cache | classes | mean \|q − q\*\| | within ±0.10 | control | spread ↓ | **solve mIoU** *(first / last)* |
|---|---|---|---|---|---|---|
| DLRSD | **14 of 17** | 0.0968 | **79%** | 3.96× | 1.88× | 0.32 / ⛔ 1.08 |
| Potsdam | 5 | **0.0239** | **100%** | **18.1×** | 2.26× | ⛔ 0.96 / ✅ 0.22 |
| LoveDA | 6 | 0.0369 | **100%** | 9.2× | 2.42× | ⛔ 0.88 / ✅ **0.04** |
| UAVid val | 5 | **0.0160** | **100%** | **27.0×** | 4.21× | ⭐ 0.04 / 0.03 |
| UAVid train | 5 | **0.0139** | **100%** | **29.8×** | 1.43× | ⭐ 0.02 / **0.00** |
| ⛔ OpenEarthMap | 8 | 0.0724 | ⛔ **62%** | 5.2× | 2.96× | 0.41 / ⛔ **2.06** |
| ⭐ ConInfer (CLIP) | 6 | 0.0323 | 83% | 7.9× | 3.59× | ⭐ 0.03 / 0.03 |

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

## 5. ⛔⛔ T3 FAILED — and the post-hoc "fix" fails just as often, on other datasets

The prediction was that using the condition to *solve* for τ, rather than sweeping for it, costs
under 0.5 mIoU. Both a first-crossing and a last-crossing scan were run:

| cache | classes | **first crossing** *(pre-registered)* | **last crossing** *(post-hoc)* |
|---|---|---|---|
| DLRSD | 17 | ✅ **0.32** | ⛔ **1.08** |
| Potsdam | 5 | ⛔ **0.96** | ✅ 0.22 |
| LoveDA | 6 | ⛔ **0.88** | ✅ **0.04** |
| UAVid val | 6 | ✅ 0.04 | ✅ 0.03 |
| UAVid train | 6 | ✅ 0.02 | ✅ **0.00** |
| OpenEarthMap | 8 | ✅ 0.41 | ⛔ **2.06** |
| ConInfer | 6 | ✅ 0.03 | ✅ 0.03 |

> ⛔⛔ **Neither rule works everywhere. Each passes five of seven and fails two — and they fail
> on DIFFERENT datasets.** Taking the better of the two per dataset would clear the bar
> everywhere, and choosing which one needs the labels the method is trying to avoid. **So the
> post-hoc fix is not a fix; it is a second rule with the same failure rate.** It is reported
> here so the patched number can never be quoted as a rescue.

⭐ **And the median class costs 0.0000–0.0002 IoU under both.** The mean is carried by one or two
classes per dataset where the crossing is read at the wrong place:

| cache | class | oracle τ | first | last | \|q − q\*\| at the oracle |
|---|---|---|---|---|---|
| LoveDA | `agricultural` | 0.510 | ⛔ 0.035 | ✅ 0.535 | ⭐ **0.0030** — *best in that table* |
| Potsdam | `car` | 0.405 | ⛔ 0.000 | 0.770 | 0.0276 |
| ⛔ **DLRSD** | **`field`** | **0.005** | ✅ 0.000 | ⛔ **0.910** | ⛔ **0.4258** — *worst in the run* |
| OpenEarthMap | `bareland` | 0.245 | 0.180 | ⛔ 0.490 | 0.1431 |

⚠️ **Note `agricultural`: the condition holds better there than for any other LoveDA class, and
the first-crossing solver still missed by 0.475 in τ. The condition being TRUE at the optimum
does not make a naive scan FIND the optimum**, and those two claims must not be conflated.

### ⭐ The diagnosis, and it points at the next experiment

`solve()` reads the first (or last) point where `q(t)` crosses `IoU/(1+IoU)`. That is correct
only if `q(t)` is **monotone** in t — and measured per-bin precision is not: it is noisy where a
class holds few pixels, and it can be genuinely non-monotone.

⭐ **A monotone estimate of `q(t)` would give a unique crossing and remove the ambiguity
entirely.** Isotonic regression is the standard tool and is exactly the classical per-class
calibration method (Zadrozny & Elkan). That converts the open question from *"which crossing do
we read?"* to *"calibrate each class's score, then the crossing is unique"* — and it is testable
with labels before any label-free claim.

### ⛔ DLRSD `field` is an anomaly and is NOT explained

Its local precision at the oracle reads **0.5543** where `q*` is **0.1286**, the worst violation
in the run — and it is the one class where the **aggregate** precision is *closer* to the target
(0.1709, |Δ| 0.0423) than the local one. `field` is DLRSD's notorious over-firing class (16.39%
precision, 30.84% of its pixels discarded). Why its lowest score bins should be *more* often
correct than its average is unknown. **Stated as an anomaly, not explained.**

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

✅ **DLRSD's per-class table is now captured** (`~/outputs/threshold_law/dlrsd_v3.md`). Its
three floor classes are `pavement`, `trees` and `chaparral`; the first two satisfy the boundary
inequality and `chaparral` is degenerate — 0.0000 IoU, 4 pixels in the window, `q = q* = 0` — so
the 2/3 in the report is a divide-by-nothing rather than a real violation.

⭐ **And DLRSD carries the sharpest single example of T5 in the project**: `ship` has an
aggregate precision of **0.9102** and a local precision at its own optimum of **0.2444**, a gap
of **0.76**. A rule built on aggregate precision would put `ship`'s threshold in completely the
wrong place, and eleven such rules did.

---

## 10. ⭐⭐ ISOTONIC SETTLES IT — the condition recovers the oracle threshold EXACTLY

`prereg/predict_isotonic_threshold.md` (`12d70d4`), scored. Fitting a **monotone** precision
curve per class (weighted pool-adjacent-violators) and reading the crossing there, instead of
scanning a noisy windowed estimate.

| cache | first crossing | last crossing | ⭐ **isotonic** |
|---|---|---|---|
| DLRSD *(1000 bins)* | 1.06 | 1.49 | ⭐ **0.00** |
| Potsdam | ⛔ 0.96 | 0.22 | ⭐ **0.00** |
| LoveDA | ⛔ 0.88 | 0.04 | ⭐ **0.00** |
| UAVid val | 0.04 | 0.03 | ⭐ **0.00** |
| UAVid train | 0.02 | 0.00 | ⭐ **0.00** |
| OpenEarthMap | 0.41 | ⛔ 2.06 | ⭐ **0.17** |
| ConInfer (CLIP) | 0.03 | 0.03 | ⭐ **0.00** |

> ⭐⭐ **The isotonic solver returns the swept oracle threshold EXACTLY on 52 of 54 classes.**
> Every class of Potsdam, LoveDA, both UAVid splits and ConInfer, 7 of 8 on OpenEarthMap, 16 of
> 17 on DLRSD. The two misses are DLRSD `ship` (two bins, **0.0000** IoU) and OpenEarthMap
> `bareland` (0.195 against 0.245, **0.0135** IoU).

### ⛔⛔ THE CAVEAT, AND IT MUST BE READ BEFORE THE RESULT

**The solver reads `IoU(t)` to compute its own target, and `IoU(t)` is the sweep.** So this is
**not** a reduction in supervision, and it would be dishonest to present it as one. What it
establishes is narrower and still worth having:

> **The condition is an exact characterisation, not an approximation.** A monotone estimate of
> the local precision curve, combined with the IoU identity, pins the threshold to the bin. The
> search over thresholds is not doing anything the condition does not already determine.

⭐ **And it makes the label-free target precise.** Given `q̂(t)` and the single scalar `K_c` (the
class's true pixel count), everything else follows: `TP(t) = ∫ q dN`, `N(t)` is label-free by
construction, and `IoU(t) = TP/(N + K − TP)`. **So the unsupervised problem is now exactly two
objects per class — one curve and one number — instead of the whole IoU curve.** That reduction
is the actual contribution of this section, and it is a statement about what remains to be done.

⚠️ **The clean follow-up that removes the circularity**: reconstruct `IoU(t)` from `q̂(t)` and
`K_c` alone and re-solve. If the threshold survives that, the only labelled inputs left are a
curve and a scalar. **Not run.**

### Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| ⭐ **I1** | isotonic clears 0.5 mIoU on all seven | **0.00 on six, 0.17 on OEM** | ✅ **decisive** |
| **I2** | beats both raw scans on ≥5 of 7 | 6 clear wins, 1 tie | ✅ |
| ⛔ **I3** | violating classes sit on plateaus ≥3× **wider** | ⛔ **0.1×–0.5× — NARROWER** | ⛔ **FAIL, backwards** |
| ⛔ **I4** | the +0.0485 bias falls ≥40% at 1000 bins | OEM **−66%** ✅, DLRSD **+0%** ⛔ | ⛔ **FAIL** |
| **I5** | isotonic does not worsen T1 | ⚠️ **not printed — unscorable** | — |

### ⛔ I3 failed, and it failed in the OPPOSITE direction — my hypothesis was backwards

I predicted the equality violations would sit on **flat** peaks, where the argmax bin is chosen
by noise. Measured, they sit on **sharp** ones: violating classes have plateaus of 14 bins
against 43 (OpenEarthMap), 4 against 77 (ConInfer) and 78 against 159 (DLRSD) — **0.1× to 0.5×,
never wider.**

⭐ **The correct explanation is simpler and it is the opposite of mine.** A sharp peak means `q`
rises *steeply* through the target. The discrete argmax always sits one bin past the crossing
(`IoU(t*) ≥ IoU(t*+1)` forces `q(t*) ≥ q*`), and where `q` is steep, one bin of overshoot is a
large overshoot **in q**, while remaining a tiny error **in τ**. That is why every violation is
positive, why the biggest violations cost essentially no IoU, and why isotonic — which pools
across bins instead of reading one — removes them.

> ⭐ **So T1's "failures" were failures of our ESTIMATE of q, not of the condition.** The
> decisive evidence is that the isotonic solver, using the same condition with a better `q`,
> lands on the oracle threshold exactly for those same classes: DLRSD `field` violates by
> **0.5727** and its solved threshold is **exact**.

### ⛔ I4 failed, and it splits by dataset

The signed bias, computed by hand because the script does not print it:

| | 200 bins | 1000 bins | |
|---|---|---|---|
| OpenEarthMap | +0.0724 | **+0.0246** | ✅ **−66%** |
| DLRSD | +0.0935 | **+0.0936** | ⛔ **0%** |

Finer bins trade discretisation bias for variance. OpenEarthMap's classes are large enough to pay
that trade; DLRSD's are not — at 1000 bins its `mobile home` window holds **8 pixels** and
`chaparral` holds **zero**, returning `nan`. ⚠️ The bias hypothesis is therefore **supported on
one dataset and untestable on the other**, which is weaker than the prediction asked for.

### ⛔ A process failure of mine, and it is the third of its kind

**I4 and I5 were both unscorable from the report I wrote.** I4 is specified on the *signed* bias
and the script prints only the absolute one; I5 needs `|q_iso − q*|` and the script never computes
it. This is the same failure as T3 and T2 in the previous round, which were computed and not
printed. **Three pre-registered predictions across two pre-registrations have now been lost to
my own reporting gaps** — the fix is to derive the report from the prediction list rather than
writing it by hand, and that has not been done.

---

## 11. ⭐⭐⭐ THE SWEEP IS REPLACEABLE — one curve, one number, and the number is FREE

`prereg/predict_threshold_reconstruct.md` (`16b41e2`), scored. `IoU(t)` is **rebuilt** from the
monotone precision curve and the class pixel count; the labelled sweep is used only to *score*
the choice, never to make it.

| | R1 exact | R2 K̂ 0.7–1.5× | R3 curve ±0.05 | R4 naive K fails | R5 N(0)/K span |
|---|---|---|---|---|---|
| DLRSD | ✅ 0.00 | ✅ 0.13 | ✅ 0.02 | ⛔ **0.05** | ✅ 3.04× |
| Potsdam | ✅ 0.00 | ✅ 0.05 | ✅ 0.02 | ⛔ **0.01** | ✅ 3.2× |
| LoveDA | ✅ 0.00 | ✅ 0.24 | ✅ 0.06 | ⛔ **0.33** | ✅ 4.2× |
| UAVid val | ✅ 0.00 | ✅ 0.12 | ✅ 0.05 | ⛔ **0.24** | ✅ 5.2× |
| UAVid train | ✅ 0.00 | ✅ 0.05 | ✅ 0.02 | ⛔ **0.32** | ✅ 4.7× |
| OpenEarthMap | ✅ 0.00 | ✅ 0.17 | ✅ 0.04 | ⛔ **0.04** | ✅ 7.7× |
| ConInfer (CLIP) | ✅ 0.00 | ✅ 0.31 | ✅ 0.08 | ✅ 1.09 | ✅ 3.7× |

### ⚠️ R1 first, because it is arithmetic and not a discovery — as the prereg said

**The reconstruction returns the swept oracle threshold exactly on all 54 classes of all seven
caches, at 0.00 mIoU.** ⛔ That is not evidence the condition is powerful. The true per-bin
precision, the per-bin counts and `K` **are** the full confusion structure, so computing `IoU(t)`
from them *is* the sweep in another notation. R1 was pre-registered as a gate for exactly this
reason and it passed as a gate.

> ⭐ **The finding is R2, R3 and R4: the answer is remarkably INSENSITIVE to both inputs.** You
> do not need the confusion structure — you need a loose approximation of it, and loose
> approximations are estimable.

### ⭐⭐ R3 — the specification, and it is generous

| bias added to the whole curve | ±0.02 | **±0.05** | ±0.10 |
|---|---|---|---|
| worst cost over seven caches | **0.02** | ⭐ **0.08** | 0.31 |

**A label-free estimator of the precision curve has to be accurate to about ±0.05 to lose under
a tenth of a point of mIoU, and ±0.10 still costs under a third.** That is a loose target. It
converts *"build a mixture model"* into *"build one accurate to ±0.05"*, measured before
anything is built — the `DROP_CATCHALL_RESULTS.md` rule working as intended.

### ⭐⭐⭐ R4 FAILED, and its failure is the biggest result here

R4 predicted the naive label-free estimate `K̂ = N(0)` — *how many pixels the model assigns to
this class at zero threshold*, which needs no labels at all — would fail. **It fails only on
ConInfer.** On all six SAM 3 caches it costs **0.01 to 0.33 mIoU**, mean **0.17**.

> ⭐⭐ **So `K` is effectively free on SAM 3, and the labelled input collapses from two objects
> to ONE: the precision curve.** Every other ingredient — `n(b)`, `N(t)`, `K̂ = N(0)` — is a
> count over predictions.

⚠️ **Three caveats, and they are not small.**
1. ⛔ **It fails on ConInfer at 1.09 mIoU**, where `forest` alone costs **3.09** and `road`
   **2.64** — that pipeline over-predicts so heavily that `N(0)/K` reaches 3.08×. **A CLIP
   backbone is exactly where the free estimate stops being free.**
2. ⚠️ **The mean hides per-class damage even where the dataset is fine.** UAVid train's `road`
   loses **1.68** IoU inside a 0.32 mIoU average, and LoveDA's `barren` loses 0.84.
3. ⚠️ R5 passed everywhere — `N(0)/K` spans 3.2× to 7.7× across classes — so the estimate *is*
   badly wrong per class. It survives because R2 says the solution tolerates that.

### Where this leaves the programme

| | supervision required |
|---|---|
| ⛔ before this line of work | a labelled sweep per class |
| ⭐ after §10 | one curve and one number per class |
| ⭐⭐ **after §11** | **one curve per class, to ±0.05** — the number is a count |

⛔ **Still no label-free method, and no claim of one.** `q(t)` is fitted on labelled per-bin
precision throughout. What has changed is that the remaining target is a single object with a
measured tolerance, which is the precondition for attempting it.

⭐ **The obvious candidate, and the caches already hold what it needs.** `WEEK3 §9d` measured
cross-head agreement as a per-class **scalar** (ρ +0.886 against precision) and it bought
nothing. **As a CURVE** — the agreement rate between the semantic and instance heads among the
pixels in each confidence bin — it is a label-free estimate of exactly `q(b)`, and the cache
stores `iconf/ipred/sconf/spred` for that purpose. ⚠️ That is a candidate, not a result, and it
gets its own pre-registration with ±0.05 as its gate.

---

## 12. ⛔⛔ THE LABEL-FREE CURVE FAILS ON ALL SEVEN CACHES — the programme closes

`prereg/predict_labelfree_curve.md` (`f990c6c`), scored. **Nothing passes.**

| cache | ⛔ null `identity` | `agree` | `agree_all` | `mixture` | best |
|---|---|---|---|---|---|
| DLRSD | **2.72** | 7.49 | 7.52 | 5.22 | ⛔ 2.72 *(the null)* |
| Potsdam | 5.24 | **1.85** | **1.85** | 8.66 | ⛔ 1.85 |
| ⭐ LoveDA | 1.56 | 4.37 | 1.53 | **0.67** | ⛔ **0.67** *(closest)* |
| UAVid val | **1.37** | 3.58 | 3.58 | 9.06 | ⛔ 1.37 *(the null)* |
| UAVid train | **1.41** | 3.70 | 3.80 | 7.88 | ⛔ 1.41 *(the null)* |
| OpenEarthMap | **3.24** | 6.35 | 3.80 | 5.43 | ⛔ 3.24 *(the null)* |
| ConInfer | **2.94** | *(absent)* | *(absent)* | 6.49 | ⛔ 2.94 *(the null)* |

*(mIoU lost, fully label-free: estimated curve **and** `K = N(0)`. The gate was 0.5.)*

| | prediction | result |
|---|---|---|
| ⭐ **C1** | a label-free proxy costs < 0.5 mIoU | ⛔ **0 of 7** — best anywhere is **0.67** |
| **C2** | the best proxy beats the calibrated-score null | ⛔ **2 of 7** |
| **C3** | curve error < 0.10 | ⛔ **0 of 7** — measured **0.111 to 0.529** |
| **C4** | `mixture` beats `agree` | ⛔ 3 of 7 |
| ⭐ **C5** | `agree` is biased HIGH | ⛔ **1 of 7 — and it is biased LOW** |

### ⛔ The closure branch fires, exactly as written

The pre-registration says: *"C1 and C2 both fail → the label-free programme CLOSES … an
acceptable outcome, and must not be softened, nor followed by a fifth proxy."* **Both failed.
The programme is closed.**

### ⭐⭐ But the negative is now QUANTITATIVE ON BOTH SIDES, which is the point

| | |
|---|---|
| accuracy the curve **needs** (§11) | ⭐ **±0.05** — and ±0.10 still costs only 0.31 mIoU |
| accuracy the best estimator **achieves** | ⛔ **0.111** (Potsdam `agree`) to **0.529** (OEM) |

> ⛔ **The gap is measured on both ends.** Eleven earlier label-free rules failed with no
> account of *why* or of *how close* they came. This one names the exact object that must be
> estimated, the tolerance it must hit, the best accuracy four estimators reach, and the
> shortfall — roughly **2× to 10× too coarse.** That is the strongest form this project's
> negatives take.

### ⛔⭐ THE HUMBLING RESULT: "assume the scores are calibrated" beats every clever proxy

On **5 of 7** caches the best label-free curve is `identity` — `q(b) = b/nbins`, the null that
assumes the raw score already *is* the local precision. Cross-head agreement and a
two-component mixture are both **worse**, often by 2–4×.

⚠️ **This does not rescue the null**: at 1.37–5.24 mIoU it fails the gate everywhere too. But it
is a real finding about proxy design, and it is uncomfortable for the obvious next idea.

### ⛔ C5 was backwards, and the explanation is already in this repo

I predicted cross-head agreement would be biased **high** — *two heads can agree and both be
wrong*. It is biased **low** on 6 of 7 caches (−0.026 to −0.192). ⭐ **`HEAD_FUSION_RESULTS` §3b
says why**: for five of six LoveDA classes the instance head wins **≤ 3.3%** of pixels, so
`ipred` usually names a *different* class from the fused prediction even where that prediction
is correct. **The heads disagree on most correct pixels**, so agreement under-counts precision
rather than over-counting it.
⛔ **Sixth badly-posed or backwards prediction of mine in this project**, after U4, D6, W6, T4
and I3.

### ⚠️ What the closure does and does not cover

**Covered:** label-free estimation of `q(b)` from the arrays these caches hold — the raw score
itself, cross-head agreement in two forms, and a two-component mixture on logit scores.
**Not covered:** every conceivable estimator. A better one may exist. ⛔ **The project rule
stands** (`CLAUDE.md`: *"do not look for a thirteenth statistic"*), and what gets reported is
the **bound** — needed ±0.05, best achieved ±0.111 — not an invitation to keep trying.

---

## 13. What this line of work established, in total

| | |
|---|---|
| ⭐ **a closed-form condition** | the IoU-optimal per-class threshold is where **local** precision equals `IoU/(1+IoU)`; holds on 6 of 7 caches and both backbones. ⚠️ The IoU form of Lipton et al. (2014) — cite them; the *setting* is what is new |
| ⭐⭐ **a diagnosis of twelve failures** | **aggregate** precision misses that target by **5.2× to 29.8×**. Eleven label-free rules and four precision proxies were measuring the wrong precision — `ship` on DLRSD: aggregate **0.910**, local **0.244** |
| ⭐ **the raw threshold is meaningless across pipelines** | `building` optimises at **0.220** under SAM 3 and **0.885** under CLIP; both obey the condition |
| ⭐⭐ **the sweep is redundant** | a monotone precision curve plus one scalar reproduces the swept oracle on **52 of 54** classes; the scalar is free (`K = N(0)`, 0.01–0.33 mIoU on SAM 3) |
| ⛔ **and it cannot be made label-free** | the curve needs ±0.05; the best of four estimators reaches ±0.111, and on 5 of 7 caches the *null* beats the clever ones |

⭐ **The reframing this licenses, and it is free:** *a per-class threshold is a per-class
calibration.* The method is not seventeen tuned numbers — it is one rule applied to seventeen
score distributions that are each miscalibrated differently. **That is a better sentence for the
paper than the one it replaces**, and it costs nothing to adopt because it is the same
arithmetic.

---

## 14. ⚠️ Reconciliation — 0.170 against 0.175, and a mix-up it exposed in the paper

Asked at the review follow-up: *why does the figure show `water` at 0.170 when the paper says
0.175?* Both are right, and chasing it found a labelling error worth fixing.

| | value | what it is |
|---|---|---|
| **0.175** | `\eeSpread` in the paper | the **FITTED** threshold — chosen on 200 calibration tiles, deployed on 1469 held out, verified by `eval.py` (`WEEK3 §9c`) |
| **0.170** | what the figure draws | the **ORACLE** threshold — the true optimum, swept with the evaluation labels on all 1669 tiles |

⭐ **They are one grid step apart, and that is a result rather than a discrepancy**: a fit using
200 labelled tiles lands one bin (0.005) from the theoretical best. ⭐ And `water`'s peak
**plateau is 29 bins wide**, so at that flatness 0.170 and 0.175 are the same answer.

### ✅ The oracle vector, re-verified 24 Sep

`tau_oracle.py` on `~/outputs/loveda_full_all/cache`, all 1669 tiles, cross-check **47.37**
against `measure_discard_rate.py`'s 47.37:

| class | oracle τ | IoU → | Δ |
|---|---|---|---|
| water | **0.170** | 51.41 → 58.11 | **+6.70** |
| building | 0.320 | 63.80 → 64.57 | +0.76 |
| barren | 0.375 | 35.75 → 36.77 | +1.02 |
| forest | 0.440 | 33.75 → 34.18 | +0.43 |
| road | 0.570 | 53.88 → 53.99 | +0.11 |
| agricultural | 0.595 | 47.48 → 47.10 | −0.39 |

**Span 0.170–0.595**, matching `WEEK3 §9a` exactly. Per-class oracle **+1.46**, best global τ
**+0.04**.

### ⛔ What was wrong in the paper, and it is now fixed

`sec:bound` discussed the **oracle** sweep and quoted the **fitted** span — `\eeSpread{}`
(0.175–0.675), which `numbers.tex` itself comments as *"WEEK3 §9c fitted span"*. Its worked
example then read *"`road` at 68.5% precision takes 0.675"*, which is road's **fitted**
threshold; its oracle is **0.570**.

⚠️ **Left alone, the paper would have said `road`'s oracle is 0.675 on one page and the figure
would have drawn it at 0.570 on the next.** Both numbers are defensible in isolation; together
they are an error a reviewer would find.

**Fixed:** the oracle paragraph now quotes the oracle span and the oracle vector, with the
precisions taken from `WEEK1 §5` — the same 1669 tiles — so both columns come from one split.
Recomputed on that consistent pair, Spearman(precision, oracle τ) = **−0.486**, exact
two-sided **p = 0.356** over all 720 relabelings, against the **−0.429 / 0.419** previously
carried from the 1469-tile held-out run. ⭐ **The conclusion is unchanged and slightly
stronger**: the relation is non-monotone and indistinguishable from chance either way. The old
pair is recorded here rather than deleted.

⚠️ **And a defect in the figure script's own advice, now corrected.** It told the reader to check
`q measured` against this file. That is wrong: the figure prints the **isotonic** value at τ\*
because that is the curve it draws, while §2's table reports a **±2-bin window** — DLRSD
`bare soil` reads 0.218 in the figure and 0.303 here. **The columns that must agree are `τ*`,
`IoU` and `q* target`**, and they do.
