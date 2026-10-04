# Audit, data point 3: ConInfer against SegEarth-OV (CLIP family) — Potsdam

**4 Oct 2026.** Pre-registered in `prereg/predict_coninfer_absorption.md` before SegEarth-OV was run on our tiles. First audit pair outside the SAM 3 family. Same absorption test as `AUDIT_PROCSAM3_RESULTS.md`: give base and challenger the same ~200-tile calibration (both levers, identical folds) and see whether the challenger's gain survives.

## The pair

| | base: SegEarth-OV (CVPR 2025) | challenger: ConInfer (arXiv 2603.29271) |
|---|---|---|
| code | upstream `likyoo/SegEarth-OV`, configs unchanged | `configs_ConInfer` |
| evidence | CLIP ViT-B/16 + SimFeatUp, sliding window 224/112 | CLIP ViT-B/16 + DINOv3 ViT-L/16 fused by a per-scene GMM |
| Potsdam prompts, τ, catch-all | ⭐ **identical** in both: same prompt file, τ 0.1, `bg_idx` 5 | |
| claim | — | +2.80 mIoU over SegEarth-OV, averaged over datasets |

⚠️ **One environment deviation.** SegEarth-OV's SimFeatUp calls FeatUp's compiled CUDA op `AdaptiveConv`, which cannot be built on the workstation (nvcc 13.3 vs torch cu121). `scripts/coninfer_cache.py` substitutes a pure-torch implementation of the same sum, tested equal to the repo's own reference (`scripts/test_adaptive_conv.py`, max diff 2.5e-06). It is recorded in the cache's `_meta.json`. It costs ~4 s per tile.

## Gates

| | | |
|---|---|---|
| G0 | SegEarth-OV on our 2016 tiles **47.13**; published figure not yet copied in | ⏳ |
| G1 | rule check: 0 of 490,655,997 valid px differ | ✅ |
| G3 | same 2016 tiles, identical gt | ✅ |
| G4 | ConInfer rerun reproduces its recorded levers exactly (+1.99 ± 0.17, +1.77 ± 0.12) | ✅ |

## The result, paired over identical folds

| rung | metric | SegEarth-OV | ConInfer | Δ | folds ahead |
|---|---|---|---|---|---|
| A | full | 47.10 | 47.31 | +0.21 ± 0.93 | 3/5 |
| A | land cover | 53.59 | 53.51 | −0.08 ± 0.62 | 4/5 |
| B | full | 49.17 | 49.30 | +0.13 ± 1.13 | 3/5 |
| B | land cover | 56.53 | 56.05 | −0.48 ± 0.85 | 3/5 |
| C | full | **51.79** | 51.07 | **−0.72 ± 0.92** | 1/5 |
| ⭐ C | land cover | **59.83** | 57.91 | ⭐ **−1.92 ± 0.66** | **0/5** |

Per class, Δ IoU (ConInfer − SegEarth-OV):

| class | at A | at C |
|---|---|---|
| impervious surface | +4.56 | +1.14 |
| building | +0.67 | −2.45 |
| low vegetation | −1.01 | −1.00 |
| ⛔ tree | −2.97 | **−6.31** |
| car | −1.64 | −0.98 |
| `clutter` *(catch-all)* | +1.66 | **+5.30** |

Lever gains in each pipeline:

| | lever 1 (B − A) | lever 2 (C − B) |
|---|---|---|
| SegEarth-OV | **+2.07** | **+2.61** (`building` +7.94, `tree` +7.22) |
| ConInfer | +1.99 | +1.77 (`building` +4.83, `tree` +3.88) |

## Reading

1. **ConInfer has no lead over SegEarth-OV on Potsdam to test.** At the published operating point it is −0.08 on land cover (+0.21 full, with two folds negative), on the one pair where prompts, τ and catch-all are identical. K0 fails; the absorption question is moot here. ⚠️ We have no ConInfer published Potsdam figure, so this is about our tiles only.
2. **After calibration SegEarth-OV is ahead: −1.92 ± 0.66 on land cover, 0/5 folds, mean + 2sd −0.60.** The DINOv3/GMM scores respond less to calibration than SegEarth-OV's. Most of it is `tree` (−6.31 at C). ⚠️ This pre-registration had no branch for Δ_C < −0.5, so this is a measured result without a pre-registered reading. It is the ProC-SAM3 `barren` pattern on a whole dataset: worse evidence that a published operating point was hiding.
3. **Calibration pays about equally on both CLIP pipelines** (lever 1 +2.07 / +1.99, K2 ✅). The per-class threshold result holds on a third pipeline.
4. ⭐ **Both challengers' only surviving Potsdam advantage is the catch-all.** ProC-SAM3 kept `clutter` +5.41 under `real`; ConInfer keeps `clutter` **+5.30**. `--objective real` does not calibrate the catch-all, so the protocol cannot speak to it, exactly as in the ProC-SAM3 arm.

## Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| K0 | Δ_A ≥ +1.0 (land cover) | −0.08 | ⛔ |
| K1 ⭐ | Δ_C ≥ +0.5 and ≥ 0.5 · Δ_A | −1.92, 0/5 | ⛔, moot |
| K2 | SegEarth-OV lever 1 within ±1.0 of +1.99 | +2.07 | ✅ |
| K3 | ≥ 3 of 5 real classes ahead at C | 1 of 5 | ⛔ |
| K4 | full and land-cover Δ_C same sign | −0.72 / −1.92 | ✅ |

My main expectation, that DINOv3 context is new evidence that survives calibration, is **not supported on Potsdam**: there was no gain to survive, and after calibration ConInfer is behind.

## Audit so far

| challenger → base | dataset | land cover at the published point | land cover after both levers |
|---|---|---|---|
| ProC-SAM3 → SegEarth-OV3 | LoveDA | −0.58 | −0.42 ± 0.32 |
| ProC-SAM3 → SegEarth-OV3 | Potsdam | +0.56 | −0.27 ± 0.44 (`all`: −0.02) |
| ConInfer → SegEarth-OV | Potsdam | −0.08 | **−1.92 ± 0.66** |

---

# LoveDA — ConInfer's lead at its published point reverses under calibration

⚠️ Weaker pair than Potsdam: prompts differ (`building,roof,house`/`water` vs `roof`/`river`), τ differs (0.3 vs 0.8), and our ConInfer run is 2.34 below its published 39.33.

Gates: SegEarth-OV **36.92** on our 1669 tiles (G0 ⏳); rule check 0 of 1.70 B px ✅; G3 ✅; G4 ✅ (ConInfer B − A +2.51, C − B −0.10, as recorded).

| rung | metric | SegEarth-OV | ConInfer | Δ | folds ahead |
|---|---|---|---|---|---|
| A | full | 36.91 | 37.00 | +0.09 ± 1.12 | 2/5 |
| A | land cover | 38.11 | 39.06 | +0.95 ± 1.14 | 4/5 |
| B | full | 41.32 | 39.51 | −1.81 ± 1.18 | 1/5 |
| B | land cover | 42.72 | 40.99 | −1.73 ± 1.04 | 0/5 |
| C | full | **42.86** | 39.41 | **−3.45 ± 0.93** | 0/5 |
| ⭐ C | land cover | **44.67** | 41.26 | ⭐ **−3.41 ± 0.93** | **0/5** |

| class | Δ at A | Δ at C |
|---|---|---|
| `background` *(catch-all)* | −5.09 | −3.67 |
| building | +5.60 | +3.18 |
| road | −7.81 | −11.82 |
| ⭐ water | **+10.48** | **+1.56** |
| barren | +2.61 | −0.96 |
| forest | −1.78 | −7.36 |
| agricultural | −3.37 | −5.09 |

| lever gains | lever 1 (B − A) | lever 2 (C − B) |
|---|---|---|
| ⭐ SegEarth-OV | ⭐ **+4.41** | **+1.54** |
| ConInfer | +2.51 | −0.10 |

## Reading

1. **ConInfer's published-point edge on LoveDA is +0.95 on land cover, and it is mostly `water` (+10.48).** Calibrating SegEarth-OV takes `water`'s gap to +1.56: the same thing lever 2 did to ProC-SAM3's `water` (+9.41 → +1.03). **A large single-class gain at a published operating point is, twice now, the other pipeline's mis-set threshold.**
2. **After both levers SegEarth-OV leads by 3.41 on land cover, every fold, mean + 2sd −1.55.** SegEarth-OV's published τ = 0.3 is badly off-level for it (lever 1 alone is worth **+4.41**, the largest lever-1 gain in the project), so comparing the two at their published points flattered ConInfer.
3. **L0 missed its bar by 0.05**, so by the letter the absorption question is moot. Read either way the conclusion is the same and it is stated rather than hidden behind the bar.

## The audit after four pairs

| challenger → base | dataset | land cover at the published point | land cover after both levers |
|---|---|---|---|
| ProC-SAM3 → SegEarth-OV3 | LoveDA | −0.58 | −0.42 ± 0.32 |
| ProC-SAM3 → SegEarth-OV3 | Potsdam | +0.56 | −0.27 ± 0.44 (`all`: −0.02) |
| ConInfer → SegEarth-OV | Potsdam | −0.08 | −1.92 ± 0.66 |
| ConInfer → SegEarth-OV | LoveDA | +0.95 | **−3.41 ± 0.93** |

> ⭐⭐ **Two 2026 methods, two backbone families, two datasets each: no challenger keeps a land-cover lead once both pipelines get the same ~200-tile calibration. Their published-point gaps (−0.58 to +0.95) span both signs; after calibration all four are ≤ 0, and the CLIP pair goes clearly negative.** The only surviving positives anywhere are on the Potsdam catch-all (`clutter` +5.41 / +5.30), which `--objective real` does not calibrate.

⚠️ What this does **not** show: that the challengers' ideas are useless (they are measured only in combination with their own score scales), or that the published comparisons were run unfairly. It shows that a single published operating point is an unreliable place to compare two pipelines, because each pipeline's threshold is off by a different amount (SegEarth-OV's lever 1 is +4.41 on LoveDA, ConInfer's +2.51).
