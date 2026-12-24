# Pre-registration — certified per-class precision under spatial dependence (kill test)

**Committed 17 Oct 2026, BEFORE any cache is read for this question.** The only thing run so far
is the synthetic instrument check `scripts/test_certify.py` (gate G1 below), on generated data.
No real cache has been opened by `certify_test.py`. The bars are implemented verbatim in
`scripts/certify_score.py`, which generates the verdict table from the prediction list.

---

## 0. The question

Lever 1 fits one threshold per class to maximise mIoU. The same ~200 labelled tiles could instead
buy a **guarantee**: *"on a new scene, the pixels this map calls `building` are at least 90%
building, except with probability δ."* Conformal prediction / Learn-then-Test give such guarantees
**if the calibration samples are exchangeable**. Remote-sensing tiles come in scenes, and this
project has already measured what that does to an mIoU estimate (UAVid: a frame-level split leaked
**+0.54 mIoU and two folds**). Nobody has measured what it does to a **guarantee**.

**This kill test asks one thing: does the standard pixel-level certificate break on held-out
scenes, and does a scene-level certificate hold?** If the first is false, the remote-sensing angle
of this direction is dead and costs one CPU day.

## 1. The three certificates — one unit of exchangeability each

All select τ_c per class by **fixed-sequence testing** from τ = 1 downward (Learn-then-Test), so
the selection is covered. One class at a time is exact here because, with the argmax fixed, class
c's precision depends on τ_c alone (SEPARABILITY_RESULTS, measured 0.000000).

| arm | unit | test at each τ | claim it makes |
|---|---|---|---|
| **PIX** | pixel | Chernoff (binomial-KL) upper bound on pooled FDR at level ε ≤ α | pooled held-out precision ≥ 1−α, except w.p. ε |
| **TILE** | tile | exact binomial test of H: P(tile misses 1−α) > δ, reject at p ≤ ε | a new tile misses w.p. ≤ δ (procedure fails w.p. ≤ ε) |
| **SCENE** | scene | the same test over scenes | a new scene misses w.p. ≤ δ (procedure fails w.p. ≤ ε) |

⚠️ The Chernoff bound is slightly **more conservative** than Clopper–Pearson, so it can only make
PIX look better than it is.

**Settings (primary):** α = 0.10 (precision ≥ 0.90), δ = 0.20, ε = 0.10. Secondary α = 0.20 is
run and reported descriptively; **no bar applies to it.**

**Area floor:** a unit whose predicted area for class c is below **0.1% of its labelled pixels**
counts as satisfying the claim (it shows essentially none of the class). Same rule at calibration
and evaluation, so exchangeability arguments are untouched.

**Charitable pooled miss:** a PIX pooled miss needs the held-out FDR to exceed α by more than
**2 binomial standard errors of the held-out estimate**, so finite held-out noise can never be
what fails PIX. (Added after G1 showed 0.117 vs nominal 0.10 on i.i.d. synthetic data with
small pixel counts; with the margin it reads 0.000. Decided before any real data.)

## 2. Splits

**200 random scene-disjoint splits per cache**, holding out h = max(3, round(0.2 × scenes))
scenes, seed 0. For P2 each split is paired with a **random-tile** split holding out the same
number of tiles, ignoring scenes (PIX only). A class is **rated** in an arm when that arm
certifies it (τ_c < 1) in ≥ 10% of splits; rates are means over rated classes.

| cache | scenes (unit) | published τ | G2 expected mIoU |
|---|---|---|---|
| `loveda_sam3` — `loveda_full_all` | id // 100 blocks (proxy, as STUDENT_RESULTS) | 0.5 | 47.37 |
| `potsdam_sam3` — `potsdam_full` | 14 source images `^(\d+_\d+)_` | 0.1 | 57.87 |
| `vaihingen_sam3` — `vaihingen_full` | 17 areas `(area\d+)(?=_)` | 0.1 | 60.75 |
| `uavid_sam3` — `uavid_train_full`, augmented copies excluded | 20 flights | 0.3 | 56.48 |
| `dlrsd_sam3` — `dlrsd_full` | **every image its own scene** (the control) | 0.1 | 37.89 |
| `loveda_coninfer` — CLIP backbone | id // 100 blocks | 0.8 | 36.99 |
| `potsdam_coninfer` — CLIP backbone | 14 source images | 0.1 | 47.31 |

⚠️ **Scene count is binding and stated now.** Potsdam calibrates on 11 scenes, and
P(Bin(11, 0.2) = 0) = 0.086 ≤ ε, so SCENE can certify a Potsdam class **only if none of the 11
calibration scenes misses**. Small capacity is an expected outcome, not a defect.

## 3. Gates

| | | stop if |
|---|---|---|
| **G1** | synthetic: on i.i.d. data PIX ≤ ε+0.05, TILE and SCENE ≤ δ+ε+0.05; under a per-scene shift SCENE ≤ δ+ε+0.05 and PIX ≥ 0.30 | ✅ **passed before commit** (iid 0.000 / 0.153 / 0.030; clustered PIX 0.405, SCENE 0.060) |
| **G0** | every tile matches its scene rule; scene counts as listed; ≥ 10 scenes | that cache is skipped |
| **G2** | published-τ mIoU recomputed from the cache within **0.10** of the table | that cache is skipped |

The scorer refuses to score fewer than **5** caches. Bars written k-of-7 (k-of-6 for the grouped
caches, i.e. all but DLRSD) scale as ⌈k/7 · m⌉ with the m caches that pass.

## 4. Predictions — primary setting only

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **P1** | the pixel certificate breaks on held-out scenes | PIX pooled miss rate **≥ 0.30** (3× its nominal ε) on **≥ 5 of 7** | moderate |
| ⛔ **K** | **KILL**: the phenomenon is absent | PIX pooled miss rate **≤ 0.15** on **≥ 4 of 7** | — |
| **P2** | it is dependence, not noise | PIX miss rate higher on scene splits than random-tile splits on **≥ 5 of 6** grouped caches | moderate |
| ⭐ **P3** | the scene certificate is valid | SCENE per-scene miss rate **≤ 0.30** (δ+ε) on **every** cache where it rates a class | moderate |
| **P4** | honesty costs recall | SCENE median held-out recall **≤ 0.8 ×** PIX's on **≥ 5 of 7** | high |
| **P5** | PIX also fails the per-scene claim | PIX per-scene miss rate **≥ 0.40** (2δ) on **≥ 4 of 7** | moderate |
| **P6** | tiles are not scenes | TILE per-tile miss rate **> 0.30** on **≥ 3 of 6** grouped caches | ⚠️ **low — a coin flip; G1 did not show it** |
| **P7** | the independent-image control fails least | DLRSD PIX miss rate **below the median** of the 6 grouped caches | moderate |

Descriptive, no bar: the usual lever-1 thresholds (fitted on the same calibration tiles, first 20
splits) — how often they meet precision ≥ 0.90 on held-out scenes, and their recall.

## 5. Branches, fixed now

| outcome | reading | next |
|---|---|---|
| **K fires** | spatial dependence does not break pixel certificates on these caches | ⛔ direction A's RS-specific angle closes; write it up as a negative; move to direction B (benchmark resolvability) |
| P1 ✅, P3 ✅, SCENE rates ≥ 1 class on ≥ 5 caches | the problem is real and the scene certificate fixes it | ⭐ method paper; each next step (capacity vs scene count, cost of certainty against lever 1, category / domain shift) gets its own pre-registration |
| P1 ✅, P3 ✅, SCENE rates nothing on ≥ 3 caches | **certification capacity is bounded by scene count, not pixels** | that becomes the headline; next pre-registration is a hierarchical (borrowing-strength) certificate |
| P1 ✅, P3 ⛔ | scenes inside a dataset are not exchangeable either | the paper becomes shift-aware certification; harder, pre-register before building |
| neither P1 nor K | partial | report per cache; no method paper without a second pre-registration |

⛔ **Not allowed after seeing data:** changing α, δ, ε, the area floor, the scene rules, the
hold-out fraction or the seed; dropping a cache that passed its gates; adding a fourth arm to this
scorecard. A different setting is a new pre-registration.

## 6. How to run

```bash
cd ~/FreeTraining-OVSS && git pull
nohup bash scripts/run_certify_test.sh > ~/logs/certify.log 2>&1 &
# results/certify/SCORECARD.md, plus one .md/.json per cache and alpha
```
