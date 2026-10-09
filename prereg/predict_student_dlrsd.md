# Pre-registration: the student and the break-even budget on DLRSD

**Written 9 Oct 2026, before any DLRSD student was trained.** Commit hash is the timestamp.

## Why DLRSD

The student result (`STUDENT_RESULTS.md`) and the break-even budget rest on three datasets that
all have broad classes (6–7) and large tiles (512²–1024²). DLRSD is the opposite case on both
axes, and the only dataset here with no catch-all:

- **17 fine-grained classes**, 21 UC Merced scene categories x 100 images;
- **256² tiles**, so 200 labelled tiles are 13.1 M pixels, a quarter of Potsdam's 200;
- an **unscored sink** (`bg_idx=17`): full mIoU is land-cover mIoU, and a discarded pixel costs
  only its own class.

## Fixed in advance

- Teacher cache: the published-vocabulary DLRSD `--cache-full` (2100 tiles, `_meta.json` with
  `bg_idx` 17). Published τ 0.1. Not the corrected-vocabulary (v2) cache.
- **Calibration draw: stratified by scene category** (`--stratify-re '^([a-z]+)'`), the same
  number of tiles from every category. ⛔ Not scene-disjoint: five classes live in at most two
  categories (`airplane`, `dock`, `tanks` in exactly one), so holding categories out would leave
  classes with no labelled pixel (DLRSD_RESULTS §7). Each DLRSD image is its own UC Merced scene,
  so no evaluation tile has a near-duplicate neighbour in calibration. ⚠️ This is a weaker
  separation than Potsdam's held-out source images; it is the separation the levers used.
- Budgets N = 25, 50, 100, 200, 400; split seed 0; student seeds 0 and 1; ResNet-18 + FPN,
  2000 iterations, batch 8, crop 512 (so the whole 256² tile). Everything else as the recorded
  student runs.
- At N = 200 the PL student is also trained (FP, SP), as in the recorded runs. Below and above
  200, SUP only.
- SegFormer-B2 at N = 200, SUP only, the recorded SegFormer recipe.
- **Gate G0**: rung A on the evaluation tiles within ±1.0 of the all-tile published-vocabulary
  baseline 37.89. Otherwise the cache or the split is wrong. **Stop.**

## Predictions (land-cover mIoU = full mIoU here; Δ vs C at the same N, mean of 2 seeds)

| | prediction | bar |
|---|---|---|
| **T1** ⭐ | the student alone breaks even LATER than on the other three datasets | SS − C ≤ +2.0 at N = 200, and SS − C < 0 at N = 100 |
| **T2** | it does break even within the budgets tested | SS − C > 0 at N = 400 |
| **T3** | the fused rule is never below calibrated SAM 3 | FS − C ≥ −0.3 at all five N |
| **T4** ⭐ | SAM 3 adds more here than anywhere else | FS − SS at N = 200 above +2.75 (the largest of the three ResNet values) |
| **T5** | SAM 3's share shrinks with labels | FS − SS at N = 25 > FS − SS at N = 400 |
| **T6** | label-free distillation pays here too | FP − C > 0 at N = 200, both seeds |
| **T7** | a stronger student is stronger | SS(SegFormer-B2) > SS(ResNet-18) at N = 200 |

Reasoning: 17 classes from ~12 images per category is a thin training set, and rare classes
(`airplane`, `ship`, `tanks`) get ~10 tiles each, so a student needs more labels than on 6–7
broad classes. SAM 3 brings the vocabulary for free, so its share should be larger.

## Not predicted, reported only

The **discard rate** (real-class pixels sent to the discard target) of A, C, FP and FS. The
fused argmax still applies the raw-score threshold of the class it picks, so the rate can move
either way. On LoveDA the same column answers "how much is still discarded after the new
method?" (WEEK1 §7: 29.68% at the published τ); the LoveDA SegFormer and ResNet runs are
re-evaluated from their saved checkpoints to report it.

## Branches

- **G0 fails.** Stop; nothing is read.
- **T1 holds, T2 holds.** The break-even budget depends on the label space: more classes,
  more labels before a small network wins. The paper's "50–100 tiles" becomes a range with a
  stated dependence.
- **T1 fails (the student beats C at 100 or below).** The break-even budget is not driven by
  class count; report it as such, and do not explain it after the fact.
- **T2 fails (still below C at 400).** On a fine-grained 17-class dataset, 400 small tiles are
  not enough for the student alone. Report the fused rule as the only arm that pays.
- **T3 fails.** The α fit is unreliable on this dataset; read the fitted α values and report.

## Outcome (9 Oct 2026) — G0 ✅; T2, T3, T5, T6, T7 hold; ⛔ T1 and T4 fail

G0: rung A on the evaluation tiles 37.52–38.08 across the five draws, against 37.89 all tiles ✅.

Land cover (= full mIoU, no catch-all), Δ vs C at the same N, mean of 2 seeds, both seeds the
same sign unless noted. ResNet-18 unless marked.

| N | C | SS | FS | FS − SS | α (2 seeds) | discard A → C → FS |
|---|---|---|---|---|---|---|
| 25 | 41.13 | −8.63 | **+0.00** (falls back) | +8.63 | 0, 0 | 6.15 → 13.22 → 13.22% |
| 50 | 41.75 | **+5.26** | +7.81 | +2.55 | 0.25, 0.5 | 6.18 → 13.10 → 10.76% |
| 100 | 41.71 | +15.50 | +12.66 | ⛔ **−2.84** | 0.5, 0.25 | 6.13 → 11.41 → 4.91% |
| 200 | 44.06 | +20.01 | +21.53 | +1.52 | 1, 1 | 6.29 → 13.49 → 4.92% |
| 400 | 45.71 | +21.42 | +22.63 | +1.21 | 1, 1 | 6.23 → 10.27 → 2.16% |
| 200, SegFormer-B2 | 44.06 | **+25.57** | +23.18 | ⛔ **−2.39** | 1, 1 | → FS 2.46% |

At N = 200 the label-free arms: FP **+5.35** (2/2), SP −0.71 (0/2). At N = 100 the two seeds
disagree widely (FS 59.31 vs 49.44 at α 0.5 vs 0.25).

| | bar | result | |
|---|---|---|---|
| T1 ⭐ | SS − C ≤ +2.0 at 200 and < 0 at 100 | **+20.01** and **+15.50** | ⛔ **FAIL** |
| T2 | SS − C > 0 at 400 | +21.42 | ✅ |
| T3 | FS − C ≥ −0.3 at every N | +0.00 / +7.81 / +12.66 / +21.53 / +22.63 | ✅ |
| T4 ⭐ | FS − SS at 200 > +2.75 | +1.52 | ⛔ FAIL |
| T5 | FS − SS at 25 > at 400 | +8.63 > +1.21 | ✅ (not monotone: −2.84 at 100) |
| T6 | FP − C > 0 at 200, both seeds | +5.35, 2/2 | ✅ |
| T7 | SS SegFormer > SS ResNet at 200 | +25.57 > +20.01 | ✅ |

**Branch reached: T1 fails.** The student alone breaks even between **25 and 50** labelled tiles,
EARLIER than on Potsdam/Vaihingen (50–100) and LoveDA (100–200), the opposite of the prediction.
Per this pre-registration the break-even budget is reported as **not driven by class count**, and
no explanation is offered after the fact.

⚠️ **One caution that is not an explanation:** DLRSD's calibration draw is stratified, not
scene-disjoint. Every UC Merced image is a separate scene, but images of one category may come from
neighbouring areas; on Potsdam a random (non-disjoint) split inflated the student alone by 2.6.
The gap here (+15 to +20) is far larger than that, but the separation is weaker than on the other
three datasets and must be stated beside the number.

⛔ **New: on DLRSD the fused rule falls BELOW the student alone** at N = 100 (−2.84) and with
SegFormer at N = 200 (−2.39). The SegFormer pre-registration's branch named this mechanism in
advance: α is fitted against C and the grid {0 … 4} cannot express "student alone", so once the
student is far stronger than calibrated SAM 3, fusion can only add SAM 3's errors. This is the
first dataset where a fixed α is the wrong shape, and the measured case for adaptive fusion.

⭐ The fused rule is still never below calibrated SAM 3 (T3), and falls back exactly at N = 25.
