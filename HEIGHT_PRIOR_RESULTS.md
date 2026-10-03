# Height prior — Potsdam kill test: the signal is real, the label-free step fails

**3 Oct 2026.** Pre-registration: `prereg/predict_height_prior.md` (amendments A1–A5, every one
committed before the arm it affects was read). 2016 tiles, 14 source images, τ 0.1. Heights come
from the official lastools nDSM.
- Scale **0.105 m/unit**, fitted without labels; all 14 images 0.098–0.118.
- Ground code **10** in all 14 images, fitted without labels.

## Scorecard

| | prediction | measured | |
|---|---|---|---|
| G0 | A reproduces 57.87 | **57.87** | ✅ |
| G1 | building > 2 m, road < 1 m | 11.62 / 0.12 m | ✅ |
| **H0** | height separates grass/tree at AUC ≥ 0.90, above the scores | **0.733** vs scores 0.872 | ⛔ |
| ⭐ **H1** *kill line* | cross-fitted labelled prior A+O − A ≥ +1.5 | **+2.64** [+2.17, +3.09], **14/14 images**; excl. catch-all **+3.39** | ✅ **PASSES** |
| **H2** *the label-free method* | A+L − A ≥ +1.0 | **−2.38** [−3.43, −1.35], 1/14 | ⛔ |
| H3 | wrong heights gain nothing | **−16.20** | ✅ |
| H4 | adds to the levers | *not yet run* | ⏳ |
| H6 | `car` loses under A+L | **+1.35** | ⛔ |
| H7 | A+L ≥ 50% of A+O* | negative | ⛔ |
| H8 | tree median > 2 m | **0.88 m** | ⛔ (recorded before the run) |

## What it says

1. **Height carries real, aligned evidence SAM 3 does not have.** Labelled height distributions
   fitted on OTHER source images give **+2.64 mIoU on every one of the 14 images**. That is 99% of
   the peeking ceiling (+2.68), so the distributions transfer across images completely.
   - Wrong heights cost **−16.20**, so the gain needs the right height at the right pixel.
   - Per class: building **+3.73**, tree **+7.51**, grass **+2.76**, road **+0.98**, car
     **+1.99**; clutter −1.13.
2. ⛔ **The name → height step fails, and the reason is measured.** The frozen prior says a tree is
   2–40 m tall. In this nDSM **half of Potsdam's `tree` pixels sit below 0.9 m** (median 0.88,
   bimodal: p10 0.12, p90 11.6). The prior therefore *penalises* the low half, and tree falls
   **37.62 → 23.78**. The rule is physically right for trees and wrong for this benchmark's
   `tree` label as it appears in this nDSM.
3. **H0 failed, yet H1 passed.** Height alone separates grass/tree worse than the scores do (0.733
   vs 0.872), but it is **complementary**: fused per pixel, it raises tree IoU by 7.5. A pairwise
   AUC is the wrong screen for a fusion gain.

## Branch taken (fixed in the pre-registration)

**H1 holds, H2 fails** → *"The signal exists but the name→height step does not reach it. Report as
a measured ceiling. No re-written priors."* ⛔ The frozen priors are not edited.

**The open question is H4.** Does the labelled (few-shot, 13 other images) height prior add to the
two levers? A per-class scale cannot absorb per-pixel evidence, so this is the first input in the
project that lever 2 cannot absorb **by construction**. If C+O − C is clearly positive, the
contribution becomes *few-shot height calibration on top of few-shot score calibration*, with the
same labelled budget.
