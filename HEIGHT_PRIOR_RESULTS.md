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

## H4 — on top of the two levers (Potsdam held-out 1816 tiles, `cfg_potsdam_reorder.py`)

| contrast | Δ mIoU | 95% CI | images improved |
|---|---|---|---|
| A+O − A *(this split)* | +2.78 | [+2.25, +3.31] | 14/14 |
| ⛔ **C+L − C** *(pre-registered H4, bar +0.8)* | **−6.55** | [−7.48, −5.64] | 0/14 |
| ⭐ **C+O − C** *(labelled heights + levers; not pre-registered)* | **+0.83** | **[+0.49, +1.16]** | **12/14** |
| C+Lx − C *(wrong heights)* | −21.86 | | 0/14 |

- ⛔ **H4 as written FAILS.** It names the label-free prior, which loses 6.55.
- ⭐ **Labelled height adds +0.83 on top of both levers; the CI excludes 0 and 12/14 images
  improve.** The bar I gave in chat (+0.8) was set after H1 was seen, so this is a **measured
  result, not a confirmed prediction**.
- **Lever 2 absorbs most of the TREE gain** (tree +7.64 at A, **+0.64** at C), the seventh
  absorption. What survives is **building +3.50, grass +1.50, road +1.08**: roofs against ground,
  which the scale cannot separate per pixel. `clutter` pays −1.64.

## ⚠️ Before this is quoted anywhere

1. **Label budget.** The height histograms are fitted on all labelled tiles of 13 other source
   images, against 200 tiles for the levers. A fair claim refits the heights on **the same 200
   calibration tiles**. Not run.
2. **One dataset.** Vaihingen is next: its float DSM is extracted. The labelled arm learns `p(h|c)`
   from data, so the ground-model offset that failed the old G1 there is absorbed.
3. **The novelty is modest.** Fusing a DSM is standard in supervised RS. What is new is doing it
   inside a training-free open-vocabulary pipeline, with the same small calibration budget and per
   class. **The label-free version, the stronger claim, is refuted on this data.**

## Vaihingen — ⛔ NOT a valid replication (G1 fails, and the run broke amendment A2)

Vaihingen has no official nDSM on this machine, so the run used the float DSM minus the home-made
ground surface, which **amendment A2 retired** after it failed G1 on Vaihingen. Running it again
was my error in the command I gave.

**G1 fails again:** road median **1.38 m** (p90 6.12 m), grass median **3.12 m**. That is a
spatially varying ground error on sloping, terraced terrain, not a constant offset, so even the
labelled arm cannot learn around it.

Numbers printed despite the failed gate, recorded and **not interpreted**: A+O − A +0.63
[−0.02, +1.35], C+O − C −0.03 [−0.70, +0.85], A+L − A −1.39, A+Lx − A −10.32.

**Status:** Potsdam is the only valid measurement. Vaihingen needs a real bare-earth nDSM
(Gerke's Vaihingen nDSM, if obtainable) before it can count.

## Where this line ends

| | |
|---|---|
| ⭐ labelled height on Potsdam | +2.78 at A, **+0.83 on top of both levers** (12/14 images) |
| ⛔ label-free name → height prior | refuted (−2.38 at A, −6.55 at C) |
| ⛔ replication | not available: Vaihingen lacks a valid nDSM |

Fit for the paper as **one Potsdam ablation row** with these caveats, not as a contribution.
