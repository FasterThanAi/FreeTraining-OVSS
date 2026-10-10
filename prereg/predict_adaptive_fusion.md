# Pre-registration: one adaptive fusion rule, and the student on UAVid

**Written 10 Oct 2026, before either was run.** Commit hash is the timestamp.

## Part 1 — the adaptive rule

`prereg/predict_student_analysis.md` A1 held: a per-tile oracle beats the best single fusion rule
by +2.37 on Potsdam and +5.93 on DLRSD (+0.00 to +1.03 elsewhere). Its branch requires ONE
pre-registered rule, compared against a standard confidence-weighted fusion, and a stated share of
the ceiling.

### The rule, AG (agreement-gated), fixed here

1. **Feature (label-free at inference):** a tile's *agreement* `r` = share of its pixels where
   calibrated SAM 3's argmax (lever 2, before the threshold) and the student's argmax agree.
2. **Table (fitted on the 200 calibration tiles, cross-fitted student scores):** quartile edges
   of `r` over the calibration tiles; in each of the 4 bins, the option among {every α of the
   grid 0, 0.25, 0.5, 1, 2, 4 with its own fitted (w, τ); the student alone} that labels the most
   calibration pixels correctly. Ties go to the deployed α.
3. **Inference:** compute `r`, look up the bin, apply that option. The per-class threshold is
   applied as in FS (the raw SAM 3 score); the student-alone option applies none.

Seven numbers per dataset (3 edges, 4 choices), nothing trained.

### Baselines it must beat

- **FS**: the deployed rule, one α per dataset.
- **FS+**: FS, or the student alone, whichever scores better on the calibration tiles. Tests
  whether simply allowing "student alone" captures the gain.
- **CW (confidence-weighted fusion)**: the student term is multiplied per pixel by
  `g = 2·c_s / (c_s + c_t)`, `c = 1 − H/log(nc)` each model's normalised confidence; α and (w, τ)
  fitted on the same grid and tiles as FS. The standard per-pixel adaptive baseline.

### Protocol

Saved SegFormer-B2 students only, no retraining: draws 0, 1, 2 × seeds 0, 1 on Potsdam, Vaihingen,
LoveDA and DLRSD (6 runs per dataset). Land cover. "Ceiling" = tile oracle − max(FS, SS, best
fixed α on evaluation), as in A1. Gates as before: per-pixel = histogram path, FS reproduces.

| | prediction | bar |
|---|---|---|
| **D1** ⭐ *the success criterion* | AG captures a real share of the ceiling where one exists | AG − max(FS, FS+, CW) ≥ 0.25 × ceiling on Potsdam AND on DLRSD (6-run means) |
| **D2** | AG does no harm where there is no ceiling | AG ≥ FS − 0.30 on LoveDA and Vaihingen |
| **D3** | allowing "student alone" fixes most of DLRSD | FS+ − FS ≥ +1.0 on DLRSD |
| **D4** | per-pixel confidence weighting does not beat a fitted α | CW ≤ FS + 0.30 on ≥ 3 of 4 datasets |
| **D5** | AG is not a lucky draw | AG − FS > 0 in ≥ 5 of 6 runs on DLRSD |

Branches: **D1 holds** → AG enters the paper as the method's adaptive variant, beside FS.
**D1 fails** → adaptive fusion is closed for this project: the ceiling exists and one simple,
pre-registered rule did not reach it. ⛔ No second rule is tried after seeing the result.

## Part 2 — the student on UAVid

UAVid has a clean split already used by both levers: calibrate on the 200 real **train** frames
(20 flights; the 400 augmented copies excluded), evaluate on the 70 **val** frames (7 other
flights). Caches are stored at stride 4 (960×540); the student sees each frame resized to that
grid. τ 0.3. The corrected-vocabulary caches (`low vegetation`) are used when present, else the
published vocabulary; the runner prints which.

- ResNet-18: N = 200 with the PL student; N = 25, 50, 100 SUP only. SegFormer-B2: N = 200 with
  `--analysis --adaptive`. Two seeds.
- ⚠️ Sub-200 calibration sets are random frames from 20 flights of 10 consecutive frames, so their
  effective size is smaller than N.
- **Gate U0**: rung A full mIoU reproduces the recorded value of its vocabulary (published 56.87,
  corrected 60.40, ±0.10). Otherwise stop.

| | prediction | bar |
|---|---|---|
| **U1** | the student alone beats both levers at 200 frames | SS − C > 0 (land cover), both seeds |
| **U2** | fusion beats both | FS − C > 0 and FS − SS > 0, both seeds |
| **U3** | break-even within the curve | SS − C > 0 at N = 100 |
| **U4** | the fused rule is never below C | FS − C ≥ −0.3 at every N |

⚠️ 70 evaluation frames from 7 flights is the weakest evaluation set in the project; the levers'
own val 5-fold was underpowered there. Read the two seeds, not a mean alone.

## Outcome, part 2 — UAVid (10 Oct 2026)

U0 ✅ (60.40) · U1 ⛔ for ResNet-18 (SS −3.89, 0/2), ✅ for SegFormer-B2 (+1.69, 2/2) · U2 ✅
(FS +2.33 / +4.20, both seeds) · U3 ⛔ (SS −4.46 at 100) · U4 ✅ at every N (+0.71, +1.20,
+2.44, +2.33 at 25/50/100/200). Table and reading in `STUDENT_RESULTS.md` (UAVid section).
Adaptive rule on UAVid (not part of D1–D5): AG 68.74 vs FS 69.09, tile oracle 68.38, no room.

## Outcome, part 1 — the adaptive rule (10 Oct 2026) — ⛔ D1 fails, adaptive fusion is CLOSED

Saved SegFormer-B2 students, 3 draws × 2 seeds per dataset, land cover, 6-run means:

| dataset | FS | FS+ | CW | **AG** | SS | ceiling | AG − max(FS, FS+, CW) | AG > FS |
|---|---|---|---|---|---|---|---|---|
| Potsdam | 81.02 | 81.02 | 81.05 | **80.88** | 79.20 | +2.36 | **−0.18** | 0/6 |
| Vaihingen | 81.44 | 81.44 | 81.47 | **80.89** | 79.62 | +1.07 | −0.58 | 0/6 |
| LoveDA | 61.68 | 61.68 | 61.73 | **59.90** | 60.84 | −0.77 | −1.84 | 0/6 |
| DLRSD | 68.01 | 68.01 | 68.23 | **67.28** | 68.53 | +5.76 | **−0.96** | 1/6 |

| | bar | result | |
|---|---|---|---|
| **D1** ⭐ | AG − max(FS, FS+, CW) ≥ 0.25 × ceiling on Potsdam AND DLRSD | −0.18 and −0.96 | ⛔ **FAIL** |
| **D2** | AG ≥ FS − 0.30 on LoveDA and Vaihingen | −1.78 and −0.55 | ⛔ FAIL |
| **D3** | FS+ − FS ≥ +1.0 on DLRSD | +0.00 (FS+ chose fusion in 6/6) | ⛔ FAIL |
| **D4** | CW ≤ FS + 0.30 on ≥ 3 of 4 | +0.03 / +0.03 / +0.05 / +0.22 | ✅ 4/4 |
| **D5** | AG − FS > 0 in ≥ 5 of 6 on DLRSD | 1 of 6 | ⛔ FAIL |

**Branch reached: D1 fails → adaptive fusion is closed for this project.** The per-tile ceiling is
real (+2.36 Potsdam, +5.76 DLRSD) and the one pre-registered rule reaches none of it: AG is below FS
on every dataset. ⛔ No second rule.

- ⛔ **D3:** on DLRSD the student alone beats FS on average (68.53 against 68.01), yet the calibration
  tiles chose fusion in all 6 runs. The 200 calibration tiles cannot tell when to drop SAM 3.
- ✅ **D4:** standard per-pixel confidence weighting is worth +0.03 to +0.22, so the single fitted α
  is already as good as the usual adaptive baseline. FS stays the method.

Land cover by rung, 6-run means (A = published τ, C = both levers):

| dataset | A | C | SS (SegFormer-B2 alone) | FS |
|---|---|---|---|---|
| Potsdam | 65.98 | 72.17 | 79.20 | 81.02 |
| Vaihingen | 71.63 | 74.06 | 79.62 | 81.44 |
| LoveDA | 47.68 | 49.90 | 60.84 | 61.68 |
| DLRSD | 37.90 | 43.81 | 68.53 | 68.01 |
