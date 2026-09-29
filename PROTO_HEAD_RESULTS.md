# Prototype head on Potsdam: v1 was badly posed (the diagnosis is below); v2 is pre-registered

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
