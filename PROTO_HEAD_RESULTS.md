# Prototype head (a "looks-like" vote from SAM 3's own image features): CLOSED as a mixed result

> **Final status, 30 Sep 2026. Written up; no further runs.**
> - **5-fold (cache):** Potsdam +1.87 ± 0.84, Vaihingen +1.51 ± 0.45 over both levers.
> - **End to end, one deployment fit, `eval.py` exact to 0.10:** Potsdam **+0.14** ⛔,
>   Vaihingen **+2.39** (real classes **+0.81**; `clutter` is 72% of it).
> - **Not label-free** (Z1 failed on both). Prototypes need only **10–25** labelled tiles.
>   α does not transfer across sensors.
> - Paste-ready text for main: `drafts/for_main_prototype_head.md`.
> - Sections below are in chronological order.

**30 Sep 2026.** Setup: 300 held-out Potsdam tiles, 5 folds (seed 0), prototypes from 200
calibration tiles. Reports: `results/proto/potsdam_head.md` (v1) and
`results/proto/potsdam_diagnose.md`.

## v1 (`prereg/predict_prototype_head.md`): closure fired, and the test was badly posed

| | mean | sd | folds + | gate |
|---|---|---|---|---|
| B′ − B | +2.22 | 2.27 | 5/5 | ⛔ |
| C′ − C | +1.26 | 2.73 | 3/5 | ⛔ |

Per class at C:

| class | Δ IoU |
|---|---|
| grass | +3.37 |
| tree | +1.65 |
| clutter | +2.54 |
| road | +1.27 |
| building | −0.13 |
| ⛔ car | **−3.54** |

Excluding the catch-all, the gain is only +0.40. **H2 failed**: the pair AUC appeared to fall,
0.876 → 0.853.

## The diagnosis (read-only; v1's own outputs and v1's own αs)

| fold | α | winning score in threshold bin 0: text → fused | pair AUC text | v1's `log(s+1e-4)` | exact |
|---|---|---|---|---|---|
| 1 | 32 | 0.0% → **100.0%** | 0.876 | 0.844 | **0.920** |
| 2 | 16 | 0.0% → **84.0%** | 0.911 | 0.859 | **0.933** |
| 3 | 16 | 0.1% → **83.9%** | 0.866 | 0.869 | **0.887** |
| 4 | 16 | 0.0% → **82.6%** | 0.840 | 0.824 | **0.879** |
| 5 | 16 | 0.0% → **81.8%** | 0.893 | 0.868 | **0.917** |

Cosine to the prototypes: median **0.504** (p10 0.210, p90 0.679). So `exp(α(cos − 1))` at
α = 16 crushes every score by e^−8.

1. **Lever 1 was blind.** 82–100% of winning scores fell into the lowest of the 200 threshold
   bins, so v1's "both levers" was really lever 2 plus a disabled lever 1.
2. **H2's "drop" was a measurement floor.** Computed exactly, the fused pair AUC **rises in 5 of 5
   folds**, mean 0.877 → **0.907**.

**Verdict on v1: badly posed, and it is my error.** It is recorded as such, like UAVid's U4 and
DLRSD's D6, and not quietly rerun.

## v2 (`prereg/predict_prototype_head_v2.md`), committed before it runs

One change. The prototype acts **at the argmax only**, and the threshold reads the **raw** SAM 3
score. That is the lever-2 convention this project already uses, for exactly this reason.

`pred = argmax_c [log s_c + α·cos_c + log w_c]`, then keep the pixel if `s_pred ≥ τ_pred`.

The bar is unchanged (C′ − C ≥ +1.0, mean − 2·sd > 0, 5/5 folds). **v2 is the only re-run.**

## ✅ v2 result: Q1 HOLDS. The first gain beyond both levers in the project

The numbers are from the workstation run of `proto_head.py analyse --version 2`, on the same 300
tiles, folds and pixels as v1.

| | mean | sd | folds + | gate |
|---|---|---|---|---|
| B′ − B | **+4.74** | | | |
| ⭐ **C′ − C** | ⭐ **+1.87** | **0.84** | **5/5** | ✅ mean − 2sd **+0.19** |
| C′ − C, catch-all-excluded | **+1.35** | | | |

Per class at C:

| class | Δ IoU |
|---|---|
| `clutter` *(catch-all)* | +4.87 |
| ⭐ **grass** | **+4.56** |
| ⭐ **tree** | **+2.28** |
| car | −0.95 |

- **α = 32 in every fold.**
- **H2′:** the pair AUC rises from 0.877 to **0.917**.

| | prediction | |
|---|---|---|
| **Q1** | C′ − C ≥ +1.0, mean − 2sd > 0, 5/5 | ✅ |
| **Q2** | B′ − B > C′ − C (partial overlap with lever 2) | ✅ +4.74 > +1.87 |
| **Q3** | tree + grass > 50% of the real-class gain | ✅ (the other real classes net slightly negative) |
| **Q4** | α > 0 in 5/5 | ✅ |
| **Q5** | car loses less than v1's −3.54 | ✅ −0.95 |

**What it means.** SAM 3's prompt-free encoder features (`vision_features`) tell tree from grass
better than its own text-grounded head does. As a second opinion at the argmax, they add +1.87 mIoU
**on top of** per-class τ and per-class scale. Every earlier input-side intervention was absorbed
by lever 2 (TTA, the UAVid word, fitted vocabulary, self-exemplars). This one is not, because it
changes the pair AUC, which no per-class scale can change.

⚠️ **Caveats, stated before a reviewer finds them:**

1. **One dataset.**
2. **v2 is a second attempt** after a measured design flaw in v1. Disclose both versions.
3. **The margin is thin.** mean − 2sd is **+0.19**.
4. **The catch-all carries part of the gain.** Excluded, it is +1.35.
5. **It is cache arithmetic on a 20 000 px/tile paired subsample**, not yet `eval.py`.

**Next, per the pre-registration:** Vaihingen, with the rule unchanged, under
`prereg/predict_prototype_head_vaihingen.md`, which is committed before the run.

## ✅✅ Vaihingen replication (`prereg/predict_prototype_head_vaihingen.md`): V1 HOLDS

**Run with the rule unchanged**:
- prototypes from all 344 train tiles;
- 300 val tiles scored, in 5 folds that keep each area's tiles together;
- τ = 0.1, v2 code with no edits.

**Gates:**
- G0: the T cache reproduces `model.predict` at **0.00e+00**.
- H0′: A = 60.40 against the published 60.76.
- H1: asserted.
- H2′: pair AUC 0.892 → **0.920**.

| fold | α | A | B | C | B′ | C′ | pair AUC |
|---|---|---|---|---|---|---|---|
| 1 | 16 | 62.07 | 63.04 | 63.07 | 64.13 | 64.83 | 0.918 → 0.927 |
| 2 | 16 | 58.40 | 59.79 | 60.17 | 60.50 | 61.25 | 0.917 → 0.939 |
| 3 | 16 | 60.28 | 63.29 | 62.61 | 64.30 | 64.06 | 0.901 → 0.929 |
| 4 | 16 | 60.26 | 62.92 | 62.98 | 64.79 | 65.14 | 0.852 → 0.898 |
| 5 | 16 | 61.02 | 62.33 | 62.85 | 63.15 | 63.97 | 0.872 → 0.905 |

| | mean | sd | folds + | mean − 2sd | catch-all-excluded |
|---|---|---|---|---|---|
| B′ − B | +1.10 | 0.46 | 5/5 | +0.18 | +0.75 |
| ⭐ **C′ − C** | ⭐ **+1.51** | **0.45** | **5/5** | ⭐ **+0.61** | **+1.21** |

Per class at C (pooled):

| class | Δ IoU |
|---|---|
| ⭐ **grass** | **+3.52** |
| clutter | +3.13 |
| road | +1.30 |
| tree | +0.90 |
| building | +0.22 |
| car | −0.38 |

| | prediction | |
|---|---|---|
| **V1** ⭐ | C′ − C ≥ +1.0, mean − 2sd > 0, 5/5 | ✅ **+1.51 ± 0.45, 5/5, mean − 2sd +0.61** |
| **V2** | `grass` has the largest real-class gain (the mirror of Potsdam) | ✅ **+3.52**, next is road +1.30 |
| **V3** | α > 0 in 5/5 | ✅ (16 in every fold) |
| **V4** | B′ − B > C′ − C | ⛔ **FAILS** (+1.10 vs +1.51) |

### What it means

- ⭐⭐ **The head replicates on its mirror dataset, and with a wider margin than on Potsdam.**
  mean − 2sd is **+0.61** here against Potsdam's +0.19, and the folds are group-disjoint here where
  Potsdam's were random.
- ⭐ **Per-class scale failed on this pair; the prototype head works on it.** Lever 2 got only
  +0.28 on Vaihingen and failed its permutation control. The head adds +1.51 on top of it,
  landing on `grass`, the class that lever 2 and every word change could not reach.
- ⭐ **V4 failing is informative, not damaging.** On Potsdam the head overlapped with lever 2 (B′ − B
  +4.74 against C′ − C +1.87). On Vaihingen lever 2 has almost nothing to overlap with, so the head
  adds **more** after both levers than after lever 1 alone. The two act on the argmax in different
  ways. A per-class scale cannot re-rank tree against grass, and the head can.
- ⚠️ **Different α:** 16 here, 32 on Potsdam, in every fold on each. It is fitted per dataset on
  calibration data only, like τ and w.

### Where the prototype head stands

| | C′ − C | mean − 2sd | folds + | excl. catch-all | main class |
|---|---|---|---|---|---|
| Potsdam (RGB 5 cm) | +1.87 ± 0.84 | +0.19 | 5/5 | +1.35 | grass +4.56, tree +2.28 |
| **Vaihingen (IRRG 9 cm)** | **+1.51 ± 0.45** | **+0.61** | **5/5** | **+1.21** | **grass +3.52** |

⚠️ **Still cache arithmetic on a paired pixel subsample, not `eval.py`.** Per the addendum, the next
step is an end-to-end verification on Potsdam. It needs the segmentor to compute the cosine
map, which is a code change to the pipeline, so it gets its own pre-registration first.
⚠️ The script's closing line on this run was Potsdam boilerplate ("write the Vaihingen
addendum"). **Tables right, prose wrong**, again. The line is now dataset-neutral.

## Ablations (`prereg/predict_prototype_ablations.md`): what the head needs

Reports: `results/proto/{potsdam,vaihingen}_ablate.md`.

- **G1 ✅ on both datasets.** The `full` set reproduces the recorded runs to 0.000, with identical
  α in every fold.
- **No class lacked a pseudo prototype.**
- **Pseudo-label purity**, checked against labels for the record only: Potsdam **92.8%**,
  Vaihingen **96.9%**.

| | Potsdam | Vaihingen |
|---|---|---|
| **A** head alone (labelled, α fitted, published τ, no levers) | ⭐ **+3.40 ± 0.73, 5/5 ✅** | ⛔ **+0.05 ± 0.50, 4/5** |
| head + lever 1 (B′ − B) | +4.74 | +1.10 |
| head + both levers (C′ − C) | +1.87 | +1.51 |
| **Z** label-free (pseudo prototypes, α transferred, no levers) | **+1.15 ± 0.61, 5/5** (⛔ gate: mean − 2sd −0.07) | ⛔ **−0.73 ± 1.01, 1/5** |
| same α transfer, **labelled** prototypes | +2.80 ± 0.50, 5/5 ✅ | ⛔ −0.35, 1/5 |
| pseudo prototypes, α fitted, both levers | +0.27 ± 1.16, 4/5 | **+1.10 ± 0.42, 5/5** |

Tile curve. The first column uses α transferred and no levers, so its labelled budget is the
prototype tiles **only**:

| prototype tiles | Potsdam: α transferred | Potsdam: both levers | Vaihingen: α transferred | Vaihingen: both levers |
|---|---|---|---|---|
| 5 | +1.74 | | −0.64 | |
| 10 | **+2.47** | | −0.61 | |
| 25 | +2.50 | +1.44 | −0.37 | **+1.65** |
| 100 | +2.85 | | −0.41 | |
| full (200 / 344) | +2.80 | +1.87 | −0.35 | +1.51 |

### Scorecard: 6 of 12 dataset-level predictions hold, and none holds on both datasets

| | Potsdam | Vaihingen |
|---|---|---|
| **A1** head alone clears the gate | ✅ | ⛔ |
| **A2** alone > on top of both levers | ✅ | ⛔ |
| **T1** 25 tiles keep ≥ 80% (both levers) | ⛔ 77% | ✅ 109% |
| **T2** 5 tiles in total keep ≥ 50% | ✅ 62% | ⛔ |
| **Z1** ⭐ fully label-free clears the gate | ⛔ (5/5, gate by 0.07) | ⛔ |
| **Z2** pseudo prototypes + levers keep ≥ 50% | ⛔ | ✅ 73% |

### ⛔ Z1 fails on both datasets, so the closure fires as written

- **The method is few-shot calibrated, not label-free.**
- **No second pseudo-label rule, no iterative relabelling, no α tuned on the target.**
- Tip-Adapter (Zhang et al., ECCV 2022) is cited as the precedent for the fusion.

### What the ablations establish

1. ⭐ **The prototypes themselves are cheap.**
   - On Potsdam, **10 labelled tiles** (α transferred, no levers) give +2.47 of the full +2.80.
   - On Vaihingen, **25 tiles** match the full set on top of both levers (+1.65 vs +1.51).
   - The labelled budget is therefore set by the **α / τ / w fit** (~240 tiles), not by the
     prototypes.
2. ⛔ **α does not transfer across sensors.**
   - Potsdam's α = 32 applied to Vaihingen **hurts**, even with labelled prototypes (−0.35).
   - Vaihingen's 16 on Potsdam still helps (+2.80).
   - α must be fitted per dataset, which is one more reason the method needs labels.
3. ⛔ **The head is not a standalone fix; on Vaihingen it only works together with the
   per-class threshold.**
   - Alone it is +0.05 (α fitted to 8).
   - With lever 1 it is +1.10, and with both levers +1.51.
   - On Potsdam it works alone (+3.40) and partly overlaps lever 2.
   - **The deployable method is head + levers, and it must be described that way.** Why
     Vaihingen needs the threshold is **not measured**. A plausible reading is that re-ranking
     tree/grass changes which raw score the fixed τ reads (the non-monotone discard effect,
     PIXEL_ACCURACY §11). Stated as a hypothesis.
4. ⚠️ **Pseudo labels are 93–97% pure and still underperform labelled prototypes.** Confident
   pixels are the easy ones, so their prototypes miss the tree/grass boundary cases the head
   exists for. This is the Z1 prior's reason, now observed.

## ⛔ End-to-end through eval.py (`prereg/predict_prototype_e2e.md`): E1 FAILS on Potsdam

**Setup:**
- One labelled split per dataset, used for everything: prototypes, α, τ and w. Potsdam used its
  200 calibration tiles; Vaihingen used its 344 train tiles.
- `eval.py` on the patched segmentor scored 300 tiles that no fit touched.
- Predictions were committed in `77b7a72`, **before** `eval.py` ran:
  `results/proto/*_e2e_pred.md`.
- The calibration-tile caches passed G0 on both datasets (0.00e+00).

| | rung | predicted | **eval.py** | Δ | real-class mIoU (measured) |
|---|---|---|---|---|---|
| Potsdam | A published | 58.70 | **58.62** | −0.08 | 66.38 |
| | C both levers | 64.27 | **64.17** | −0.10 | 73.72 |
| | C′ head + levers (α 64) | 64.35 | **64.31** | −0.04 | 73.65 |
| Vaihingen | A published | 60.91 | **60.92** | +0.01 | 71.82 |
| | C both levers | 62.77 | **62.79** | +0.03 | 74.38 |
| | C′ head + levers (α 16) | 65.16 | **65.18** | +0.02 | 75.19 |

Measured C′ − C per class (IoU):

| | road | building | grass | tree | car | clutter | **full** | **real classes** |
|---|---|---|---|---|---|---|---|---|
| Potsdam | +0.14 | −1.61 | +0.92 | +1.13 | −0.94 | +1.22 | **+0.14** | **−0.07** |
| Vaihingen | +1.50 | +0.52 | **+3.49** | −0.28 | −1.17 | **+10.27** | **+2.39** | **+0.81** |

pixel accuracy (aAcc), C → C′: Potsdam 81.53 → 81.31, Vaihingen 83.72 → 85.12.

| | prediction | Potsdam | Vaihingen | |
|---|---|---|---|---|
| **E0** | eval.py within 0.30 of the cache, every rung | ✅ max 0.10 | ✅ max 0.03 | ✅ |
| **E1** ⭐ | measured C′ − C ≥ +1.0 on both | ⛔ **+0.14** | ✅ +2.39 | ⛔ **FAILS** |
| **E2** | grass among the top two real-class gains | ✅ (tree, grass) | ✅ (grass) | ✅ |
| **E3** | real-class C′ − C > 0 on both | ⛔ −0.07 | ✅ +0.81 | ⛔ |

### What it means

1. ✅ **The instrument is exact for the new method as well.** The patched segmentor reproduces
   the cache on all six rungs, to at most 0.10. **Eleventh verified chain.**
2. ⛔ **Under a single deployment fit, the head is null on Potsdam.** The 5-fold estimate was
   +1.87 ± 0.84; this fit gives +0.14. The grass and tree gains (+0.92 / +1.13) are paid for by
   building (−1.61) and car (−0.94).
3. ⚠️ **On Vaihingen it verifies at +2.39, but 72% of that is the catch-all.** `clutter` goes
   4.88 → 15.15. **The real classes gain +0.81**, led by grass +3.49, the class predicted in
   advance. aAcc rises +1.40.
4. **Per the closure, the measured numbers are what is reported.** The 5-fold cache numbers stay as
   the development record. There is no refit on scored tiles and no α change.

### ⚠️ Why Potsdam differs: a hypothesis I raised before this run, now largely retracted

Before the A and C numbers were in, I suggested the fit might be biased because α was chosen on
the **same** tiles that built the prototypes. **That cannot be large.**
- Each prototype is the mean of roughly 50 000 pixels, so any one fit pixel moves its own
  prototype by about 1/50 000.
- Vaihingen used the identical design and verified.

The more likely reading is **fit-to-fit variance**:
- The fitted α was **64**, against 32 in every Potsdam fold.
- The lever-2 vector moved as well: `tree` 3.71 → 4.69 (with the head), `building` 0.61 → 0.95.
- The 5-fold gains themselves ranged widely (sd 0.84 on 60-tile folds).

**How much a single deployment of this head can be trusted is therefore the open question.**
It is measurable on caches that already exist, without the GPU.
