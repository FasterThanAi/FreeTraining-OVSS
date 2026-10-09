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
