# Pre-registration: a realistic evaluation of training-free open-vocabulary remote sensing segmentation

**Written 12 Oct 2026, before any fair-evaluation cache exists and before `fair_eval.py` has read
any real cache.** Commit hash is the timestamp. Not edited afterwards, except `configs/fair/published.json`,
which is filled from the papers in a **separate commit before** the first run (gate G0).

## Why

Every few months a training-free method claims +1 to +3 mIoU over the last. This project has
measured that such claims rest on choices the papers do not report: a threshold tuned with labels,
a hand-picked vocabulary, a catch-all class that moves mIoU by up to 10.9, and a single operating
point. Under an equal ~200-tile calibration, the two 2026 challengers we audited lost their lead in
4 of 4 pairs (`AUDIT_PROCSAM3_RESULTS.md`, `AUDIT_CONINFER_RESULTS.md`), and a SegFormer trained on
the same 200 tiles beat every training-free pipeline (`STUDENT_RESULTS.md`).

Two pairs are not a field. This run asks the question for the **whole family** of published
training-free methods, on **one protocol, one label budget and identical tiles**:

> **Does the published ranking of training-free methods survive when every method gets the same
> 200 labelled tiles that its own threshold was tuned with?**

Precedent for the design: Oliver et al., *Realistic Evaluation of Deep Semi-Supervised Learning
Algorithms*, NeurIPS 2018 (equal tuning budget, a supervised baseline on the same labels, the
labelled validation set counted as supervision).

## Methods

| family | method | code | setting at rung A |
|---|---|---|---|
| CLIP ViT-B/16, SegEarth-OV codebase | vanilla CLIP, MaskCLIP, SCLIP, GEM, ClearCLIP, NACLIP | `likyoo/SegEarth-OV` @ `3e22a96`, `model.model_type=<name> model.feature_up=False model.cls_token_lambda=0`, everything else from its `base_config.py` and dataset configs | each dataset config's τ and prompts |
| CLIP ViT-B/16 | **SegEarth-OV** (CVPR 2025) | the same repo, its defaults unchanged | the same |
| CLIP + DINOv3 | **ConInfer** (CVPR 2026 Findings) | its repo, recorded caches (LoveDA, Potsdam) | τ 0.8 / 0.1 |
| SAM 3 | **SegEarth-OV3** | recorded caches | τ 0.5 / 0.1 / 0.1 / 0.3 / 0.1 |
| SAM 3 | **ProC-SAM3** | recorded caches (LoveDA, Potsdam) | its released config |

⚠️ **The six CLIP baselines are SegEarth-OV's reimplementations, not the original repositories.**
Checked 12 Oct: the original SCLIP, ClearCLIP, NACLIP and ProxyCLIP repositories are the same
mmseg-1.x `BaseSegmentor` lineage (identical `predict` → softmax → `prob_thd` → `bg_idx` rule), but
ship only natural-image configs, while SegEarth-OV's `open_clip/transformer.py` implements each
method's last-layer attention (`vanilla`, `MaskCLIP`, `SCLIP`, `ClearCLIP`, `NACLIP`, plus GEM) over
one backbone, one preprocessing and one sliding window. **Only the attention differs between them**,
which makes this the cleanest controlled family available. Every reimplementation also inherits
`ignore_residual=True` (last-block residual and FFN removed). Whether each matches its paper is
checked by G0 against SegEarth-OV's own Table 1, which was produced with this codebase.
⛔ ProxyCLIP is **not** in phase 1: it needs a second backbone and its own repository.

## Datasets, splits and the label budget

| dataset | evaluation tiles | calibration source | split rule (identical to the recorded students) | grid |
|---|---|---|---|---|
| **LoveDA** (phase 1) | val, 1669 | same cache | group-disjoint, id blocks of 100 | every 2nd px |
| **Potsdam** (phase 1) | 2016 | same cache | group-disjoint, source image `^(\d+_\d+)_` | every 2nd px |
| Vaihingen (phase 2) | val, 398 | train, 344 | separate caches | every 2nd px |
| DLRSD (phase 2) | 2100 | same cache | stratified by category `^([a-z]+)` | every 2nd px |
| UAVid (phase 2) | val, 70 frames | train, 200 real frames | separate caches, augmented copies excluded | every 4th px |

- **N = 200 calibration tiles, split seeds 0, 1, 2.** The split code is copied from
  `student_distill.py`, so the same seed gives the **same tiles** as the recorded SegFormer students:
  the supervised rows are on the same draws, not merely the same budget.
- Every method on a dataset is scored on **identical pixels**: caches of different strides are
  subsampled to one grid, and `fair_compare.py` refuses unless draws and ground truth match.

## Arms (all from one cache per method, `scripts/fair_eval.py`)

| rung | rule | supervision |
|---|---|---|
| **A** | the method as published: argmax, its own global τ | none beyond what the paper used |
| **B** | + per-class τ fitted on the 200 tiles | the 200 tiles |
| **C** | + per-class scale before the argmax, fitted on the same tiles (range 0.40–2.50, 11 steps) | the same 200 tiles |
| *S, F* | *SegFormer-B2 alone / fused with SAM 3, on the same draws (recorded)* | *the same 200 tiles* |

- Objective `real` (catch-all excluded); 40,000 px per calibration tile for the scale search; every
  rung scored exactly on every evaluation pixel of the grid.
- Also reported per method: real-class pixels discarded at A, recovered by B and C, the share of
  recoveries that are correct, and the pixels newly discarded.

**Primary metric: land-cover mIoU (catch-all excluded), mean over the 3 draws.** Full mIoU beside it.

## Gates

- **G0** (per method, where a published figure exists): our rung-A full mIoU over all tiles is within
  **1.0** of the paper. A method failing G0 is reported as *"SegEarth-OV's reimplementation of X"*,
  never as X. Values in `configs/fair/published.json`, filled **before** the first run.
- **G1**: the cache's rung A over all tiles equals the `eval` mIoU printed by the same run within
  **0.15** (`fair_eval.py --expect`).
- **G2**: rule check, ≥ 99.99% of valid pixels agree (`coninfer_cache.py`).
- **G3**: identical draws and ground truth across methods (`fair_compare.py`, fatal otherwise).
- **G4**: `scripts/test_fair_eval.py` passes (18 checks) before anything runs.

## Predictions — phase 1 (LoveDA and Potsdam)

"CLIP family" = the six reimplementations + SegEarth-OV (7 methods, one backbone).

| | prediction | bar |
|---|---|---|
| **R1** ⭐ | **the published ranking does not survive calibration** | Kendall τ between the CLIP-family ranking at A and at C is **≤ 0.5** on at least one of the two datasets |
| **R2** ⭐ | **the published progress shrinks** | the spread (best − worst) of the CLIP family excluding vanilla is at C **at most half** its spread at A, on both datasets |
| **R3** | calibration helps every method | C − A ≥ +1.0 for every method on both datasets |
| **R4** | the supervised SegFormer on the same 200 labels beats every training-free method at C | on both datasets *(expected; low information)* |
| **R5** | the backbone gap survives | the best SAM 3 method beats the best CLIP method at C by ≥ +5 on both datasets |
| **R6** | the audited challengers do not keep a lead at the 200-tile budget | ProC-SAM3 vs SegEarth-OV3 and ConInfer vs SegEarth-OV: Δ at C ≤ +0.5 on both datasets |

My honest expectation: R3, R4, R5 hold; R6 holds (it already did at a larger calibration budget);
**R1 and R2 are the real test, and I put each near 50–60%.**

## Branches, fixed now

| outcome | what happens |
|---|---|
| any gate G1–G4 fails | stop; nothing interpreted |
| **R1 or R2 holds** | ⭐ the realistic-evaluation claim stands on the controlled family. Run phase 2 (Vaihingen, DLRSD, UAVid with the same code), then write the paper around it |
| **R1 and R2 both fail** | the published ordering and spread survive equal calibration: the progress in this family is **real**. That is reported as a finding about the field, the paper's headline narrows to the other hidden factors (vocabulary, catch-all, supervision, tiling), and phase 2 is still run for the supervision accounting |
| R3 fails for a method | its published τ is already near-optimal; reported per method |
| R5 fails | the backbone gap is not robust; reported, and it changes the "use SAM 3" recommendation |

⛔ **Not allowed after seeing any result:** changing N, the seeds, the split rules, the grid, the
objective, the scale range, any config, prompt or τ; adding or dropping a method or a dataset of the
phase; choosing which metric carries a prediction (land cover, fixed here).

## Known limits, stated now

- Reimplementations, not original code (G0 is the check); ProxyCLIP and newer 2026 CLIP methods
  (ReAttnCLIP, DinoSplat-OV) are not in phase 1.
- ConInfer runs on torch 2.4.1, not its pinned 2.7.1 (`CONINFER_RESULTS.md`); its LoveDA
  reproduction is 2.34 below the paper.
- The grid subsamples every 2nd pixel (4th on UAVid); G1 checks it against full-resolution `eval`.
- The SegFormer rows were scored at full resolution by `student_distill.py` on the same tiles, not
  through `fair_eval.py`, and UAVid's are one draw.
- OpenEarthMap is excluded: 384 tiles cannot resolve a ~1 mIoU effect (`ARGMAX_SCALING_RESULTS.md`).

## How to run

```
cd ~/FreeTraining-OVSS && git pull --no-rebase origin main && conda activate coninfer
nohup bash scripts/run_fair_eval.sh > ~/logs/fair_eval.log 2>&1 &
sed -n '/==== SUMMARY/,$p' ~/logs/fair_eval.log
```

---

## Outcome — phase 1, 13 Oct 2026 — ⛔ R1 and R2 both FAIL: the ranking survives equal calibration

LoveDA (1469 held-out tiles, 9 methods; ProC-SAM3's LoveDA cache has no `logits` and was skipped) and
Potsdam (1728 held-out tiles, 10 methods). 3 draws of 200 tiles. Land cover, mean over draws.

**Gates.** G1 ✅ on all 19 caches (largest gap 0.01). G2/G3/G4 ✅. ⛔ **G0 fails for 4 CLIP baselines**
(below), so per the rule above they are reported as *SegEarth-OV's reimplementation of X*, not as X.

| LoveDA | A | C | C − A | | Potsdam | A | C | C − A |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 47.68 | **49.89** | +2.20 | | SegEarth-OV3 | 65.98 | **72.29** | +6.31 |
| SegEarth-OV | 38.17 | 44.47 | +6.30 | | ProC-SAM3 | 66.60 | 72.08 | +5.48 |
| SCLIP† | 34.71 | 41.87 | +7.16 | | SegEarth-OV | 53.38 | 59.12 | +5.74 |
| ClearCLIP | 34.20 | 41.64 | +7.44 | | ConInfer | 53.33 | 57.33 | +4.00 |
| GEM† | 34.97 | 41.63 | +6.66 | | SCLIP† | 48.81 | 55.91 | +7.09 |
| ConInfer | 39.11 | 41.09 | +1.98 | | GEM† | 47.47 | 55.77 | +8.31 |
| NACLIP‡ | 33.77 | 40.95 | +7.18 | | NACLIP‡ | 46.60 | 55.61 | +9.01 |
| MaskCLIP† | 28.55 | 35.25 | +6.70 | | ClearCLIP | 47.52 | 55.53 | +8.01 |
| vanilla† | 27.71 | 34.15 | +6.44 | | MaskCLIP† | 40.20 | 49.85 | +9.65 |
| *SegFormer-B2, same 200 labels* | | *60.84* | | | vanilla† | 38.31 | 45.75 | +7.43 |
| *SAM 3 + SegFormer-B2* | | *61.68* | | | *SegFormer-B2 / + SAM 3* | | *79.20 / 81.02* | |

† failed G0 (reimplementation); ‡ no published number (reimplementation).

| | bar | LoveDA | Potsdam | |
|---|---|---|---|---|
| **R1** ⭐ | CLIP-family Kendall τ(A, C) ≤ 0.5 on ≥ 1 dataset | +0.87 | +0.87 | ⛔ **FAIL** |
| **R2** ⭐ | CLIP spread (excl. vanilla) at C ≤ ½ of A, both | 9.62 → 9.21 (0.96) | 13.18 → 9.27 (0.70) | ⛔ **FAIL** |
| R3 | C − A ≥ +1.0 for every method, both | min +1.98 | min +4.00 | ✅ |
| R4 | SegFormer on the same 200 labels beats every method at C | 60.84 > 49.89 | 79.20 > 72.29 | ✅ |
| R5 | best SAM 3 − best CLIP at C ≥ +5 | +5.42 | +13.17 | ✅ |
| R6 | the audited challengers keep no lead at C (Δ ≤ +0.5) | ConInfer −3.38 (ProC-SAM3 not cached) | ConInfer −1.79, ProC-SAM3 −0.21 | ✅ where measured |

**Branch reached: R1 and R2 both fail.** Within the CLIP lineage, the order and most of the spread
survive an equal 200-tile calibration: the progress in that family is real (on these reimplementations).
The headline narrows to the other hidden factors, as fixed above.

Observations, not predictions (stated as such):
- **Calibration is worth more than most single steps of published progress.** Every CLIP method gains
  +6.3 to +9.7; a calibrated older method beats an uncalibrated newer one (LoveDA SCLIP† C 41.87 > SegEarth-OV A
  38.17 and ConInfer A 39.11; Potsdam SCLIP† C 55.91 > SegEarth-OV A 53.38; MaskCLIP† C > SCLIP† A on both).
  The calibration is uniform, so it does not reorder them.
- **The two 2026 challengers are the ones that move:** ConInfer gains least (+1.98, +4.00) and falls from
  2nd to 6th on LoveDA; ProC-SAM3 goes from 1st to 2nd on Potsdam (+0.62 → −0.21 vs SegEarth-OV3).
- ⭐ **On Potsdam the published τ = 0.1 of the CLIP pipelines cannot fire.** A softmax over 6 classes never
  has its maximum below 1/6 ≈ 0.167, so lever 1 can only raise thresholds: it recovers **exactly 0.00%** of
  the discard for all 8 CLIP-based methods (ConInfer included). The same kind of no-op as ConInfer's OEM
  threshold (`CONINFER_RESULTS.md`).
- ⚠️ **G0's failures point one way:** the reimplementations score ABOVE their published numbers (Potsdam
  SCLIP +5.48, GEM +4.38, MaskCLIP +3.19, vanilla +18.28), while ClearCLIP and SegEarth-OV match (−0.02,
  +0.03). ClearCLIP's own idea is removing the last block's residual and FFN, and SegEarth-OV's base config
  applies that (`ignore_residual=True`) to every model type. Hypothesis, untested: the published baselines
  were run with the residual kept. Pre-registered as `prereg/predict_residual_check.md`.
