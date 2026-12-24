# Pre-registration: the label value of a training-free method — how many labelled tiles is a
# published step worth?

**Written 31 Oct 2026, before any number below is computed and before the script that computes it
was run.** Committed first; `git log` is the timestamp. Corrections after a result go in dated
amendments at the end. This supersedes nothing: `prereg/predict_wave3_decomposition.md` stays as
written and is paused, not withdrawn.

## 1. The question, and why it is a new quantity

Training-free OVRSS papers report a method's gain over its predecessor in mIoU, at the
predecessor's published threshold, and call both methods label-free. This project measured that
fitting the threshold per class on a few labelled tiles is worth +2 to +6 land-cover mIoU for
every CLIP-family pipeline (`results/fair/`). So a published step and a small label budget buy the
same kind of thing, and they can be put on **one axis: labelled tiles**.

**Definition (fixed now).** For a published step *old → new* on dataset *d*:

> **LEV(old → new)** = the smallest number of labelled calibration tiles *n* such that *old*, with
> its per-class threshold fitted on *n* tiles (lever 1, the fair-eval fit, objective `real`),
> reaches *new*'s land-cover mIoU at *new*'s published setting, on the same evaluation tiles.

- **LEV = 0** if *old* at its own published setting is already at or above *new* (the step is not
  positive on these tiles).
- **LEV > 200** if *old* does not reach *new* with the full 200-tile fair-eval budget.
- Otherwise log-linear interpolation between the two grid points that bracket *new*'s value.

This is the annotation-equivalent of a method contribution. As far as a search on 31 Oct 2026
found, no paper in training-free OVSS (natural images or remote sensing) reports it; the closest
idea is the "effective data transferred" of pre-training (Hernandez et al., 2021), which prices
pre-training in training examples, not inference-time methods in calibration labels.

## 2. What is measured

- **Lever 1 only** (per-class τ). Lever 2 needs full score caches, which the CLIP family no longer
  has on disk. Lever 1 alone gives each *old* method less than both levers would, so every LEV
  here is an **upper bound** on the label value with both levers; a claim "≤ n tiles" is
  conservative.
- **Datasets:** LoveDA, Potsdam, DLRSD — the three whose fair-eval calibration tiles come from the
  evaluation cache itself, so histogram-only caches cover them. Vaihingen and UAVid calibrate on a
  separate train cache that was never re-cached; they are not used.
- **Draws:** the recorded fair-eval draws (seeds 0–2, 200 calibration tiles, each dataset's split
  rule), reproduced and checked against the recorded digests. For *n* < 200, *n* tiles are drawn
  uniformly from that draw's 200 calibration tiles, **20 repetitions** per *n* (seeded); the
  evaluation tiles never change. Grid of *n*: 0, 5, 10, 25, 50, 100, 200.
- **Curve:** mean over repetitions and the three draws of *old*'s land-cover mIoU at each *n*.
  **Target:** mean over the three draws of *new*'s rung-A land-cover mIoU on the same evaluation
  tiles. LEV is read off the curve against the target.
- **Steps** (the pre-registered list of `prereg/predict_resolvability.md`, `-pub` variant where it
  exists): MaskCLIP → SCLIP → GEM → ClearCLIP → NACLIP → SegEarth-OV → ConInfer, SegEarth-OV3 →
  ProC-SAM3. **Control:** the backbone-generation gap SegEarth-OV → SegEarth-OV3.
- Any method whose cache is absent is reported as absent; nothing is substituted.

### Gates
- **V0** each draw's calibration and evaluation tiles reproduce the recorded digests.
- **V1** *n* = 0 reproduces the recorded `A_land` and *n* = 200 the recorded `B_land` of every draw,
  within 0.05.
- **V2** identical evaluation ground truth for every method of a dataset.

## 3. Predictions

Let *S⁺* be the steps that are positive at the published setting (target above *old* at *n* = 0),
pooled over the three datasets.

- **L1 ⭐** at least half of *S⁺* have **LEV ≤ 200**: half of the published steps are worth no more
  than the label budget the fair-eval protocol spends.
- **L2** among the steps of *S⁺* with LEV ≤ 200, the median LEV is **≤ 50 tiles**.
- **L3 (control)** the backbone gap SegEarth-OV → SegEarth-OV3 has **LEV > 200 on all three
  datasets**: the measure does not call every difference cheap.
- **L4** the four-year faithful lineage MaskCLIP → SegEarth-OV (first to last method of the CLIP
  family, 2022 → 2025) has LEV > 200 on all three datasets with lever 1 alone. (Stated so the
  headline cannot overreach: calibration does not buy the whole lineage.)

## 4. Branches

| outcome | what is written |
|---|---|
| L1, L2, L3 hold | headline: "half of the published steps in training-free OVRSS are worth fewer labelled tiles than the threshold those papers already tune with labels; a backbone change is worth more than 200" |
| L1 fails, L3 holds | most published steps are worth more than 200 calibration tiles: progress within the CLIP family is not purchasable by calibration; reported as such |
| L3 fails | the measure is too blunt to separate a backbone change from a method step; reported, and LEV is not used as a headline |

## 5. What is not claimed
- Nothing about lever 2 (see §2); nothing about Vaihingen or UAVid.
- LEV is a property of these benchmarks' tiles; it is not a claim about what a method is worth in
  general.

## 6. Amendments
(none)
