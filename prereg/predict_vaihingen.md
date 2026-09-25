# Pre-registration — Vaihingen, the sixth dataset

**Committed 25 Sep 2026, BEFORE any cache exists.** The baseline has been reproduced
(**60.76** against a published **60.8**) and the ground truth has been counted — both are
model-free or reproduction-only, and neither involves the method. Everything below is fixed
before a single threshold or scale is fitted.

⭐ **Why this dataset can be predicted sharply:** `cls_vaihingen.txt` is **byte-identical** to
`cls_potsdam.txt` — `road · building · grass · tree · car · clutter` — with the same `prob_thd`
(0.1), the same catch-all and the same 6-class definition. **Potsdam is a measured reference.**
The sensor is not: 9 cm **IRRG**, near-infrared replacing blue.

---

## 0. The protocol, fixed now

| | |
|---|---|
| tiles | **398** val, 512², from **17 areas**; 344 train tiles held in reserve |
| τ | **0.1**, theirs, and `confidence_threshold=0.4`, theirs |
| folds | ⭐ **5-fold GROUP-DISJOINT by area** (`--group-re '(area\d+)(?=_)'`) |
| objective | `real` — the catch-all is excluded from the fit, as everywhere |
| `w` grid | **0.40–2.50, 11 points** — the method's range. 0.10–10 is a separate sensitivity |
| primary metric | ⭐ **catch-all-excluded mIoU**, with full mIoU reported beside it (see below) |

### ⭐ Why group-disjoint here, when DLRSD needed the opposite

UAVid's frame-level folds leaked **+0.54 mIoU and two folds**; DLRSD needed *stratified* folds
because three classes lived in a single scene category and group-disjoint folds would have left
them with no calibration pixels. **Vaihingen looks like the DLRSD case and is not:**

| class | areas containing it | most-concentrated area |
|---|---|---|
| impervious surface | **17/17** | 9.9% |
| building | **17/17** | 11.6% |
| low vegetation | **17/17** | 12.4% |
| tree | **17/17** | 10.2% |
| car | **17/17** | 17.9% |
| ⛔ **clutter** | ⛔ **6/17** | **28.3%** (area33) |

> ⭐ **The only sparse class is the catch-all, and `--objective real` does not score it.** So no
> class the fit optimises can be starved by a group-disjoint split. All five real classes appear
> in every area and none exceeds 17.9% concentration. **Group-disjoint is safe and correct.**

### ⛔ And that is why the primary metric is catch-all-excluded

`clutter` is absent from **11 of 17 areas**, so a fold can contain little or none of it. Full
mIoU then either counts a 0 for a class with no ground truth or **drops it from the denominator**
— the denominator artefact caught in @SCENE_ADAPTIVE_RESULTS.md §7. ⭐ Reporting the real-class
mean as primary is this project's own recommendation (`WEEK3 §9h`), and Vaihingen is the
strongest case for it yet: **`clutter` is 0.90% of labelled pixels and 16.7% of the metric, and
it already costs the published baseline 10.88 mIoU.**

---

## 1. The predictions

| | prediction | reasoning | bar |
|---|---|---|---|
| **V1** | discard rate at τ=0.1 is **2.0–7.0%**, point **4.0%** | catch-all 0.90% sits beside OEM's 0.84% (3.78%); Potsdam 4.29% → 4.69%. ⚠️ DLRSD at 0.00% gave **6.16%** and broke the extrapolation, hence the wide bracket | bracket |
| **V2** | lever 1 (B−A) is **< +1.5** and may fail the project gate | Potsdam, same words and τ: **+0.59 ± 0.50, 4/5, gate FAIL** | one-sided |
| **V3** | lever 2 (C−B) is **> +3.0** | Potsdam **+4.86 ± 0.35**; and Vaihingen has a class with a **+28.49** P−R gap plus a two-green competition | one-sided |
| ⭐⭐ **V4** | **`low vegetation` is the single largest per-class ΔIoU under lever 2, gaining ≥ +8 IoU — and it beats `tree`** | ⭐ **the decisive one.** Potsdam's gain is `tree` (+21.17), the class with the largest P−R gap (+54.7). On Vaihingen `tree` is healthy (R 90.18, gap −9.52) and **`low vegetation` is the under-firing class** (P 85.59 / R 57.10, gap +28.49). If the mechanism is real, the gain must move with it | named class |
| **V5** | `low vegetation` fits **w > 1.5**, plausibly clamped at 2.50 | Potsdam's `tree` clamped at 2.50 and wanted 6.17 unclamped | one-sided |
| **V6** | `clutter`'s fitted parameters are **NOT identified** and are not to be quoted; its IoU **falls** under the fit | `--objective real` does not score it; Potsdam's `clutter` fits at the grid ceiling and is recorded as unidentified | qualitative |
| **V7** | lever 1 moves `aAcc` by **less than ±1.0** | §4's theory: the catch-all is **scored** (so no forced negative as on DLRSD) but **tiny** at 0.90% (so no large negative as on LoveDA's 36%) | bracket |
| **V8** | the 0.40–2.50 range **binds** on `low vegetation` in ≥ 3 of 5 folds | it bound on Potsdam's `tree` in 5/5 | one-sided |

⚠️ **V4 is the prediction this pre-registration exists for.** It names a class and a direction
from the baseline's precision/recall table alone, before any fit — the same shape as UAVid's U2,
which named `vegetation` w<1 and `tree` w>1 in advance and was confirmed at a 6.4× separation.

---

## 2. The branch table — written before the numbers

| outcome | what is reported |
|---|---|
| ⭐⭐ **V3 and V4 both hold** | **the strongest result available**: lever 2 repairs whichever class is under-firing, and *which* class that is depends on the **sensor**, not the method. Two datasets, identical prompts, mirror-image failures, gain follows the failure |
| **V3 holds, V4 fails** | lever 2 works but not through the predicted class. ⛔ Report as a miss and read the per-class table for what did carry it. `WEEK3 §9g`'s P−R-gap mechanism (ρ +0.713, p 0.013) weakens and must be re-stated |
| ⛔ **V3 fails** | lever 2 does not generalise across sensor modality. **Before concluding, run the UAVid U4 suspect-check**: gauge (geometric mean of `w` ≈ 1), subsample-vs-exact gate, lever 1 reproduces its own value, and the decisive classes stable across the five disjoint area groups. A null from a broken fit is not a null |
| **V2 fails high** (lever 1 ≥ +1.5) | a genuine difference from Potsdam on identical prompts, and interesting. Report it; do **not** retrofit a reason |
| **V1 outside its bracket** | `WEEK3 §7`'s share→residual relation fails a **third** time (DLRSD was the first). Record it; the relation is already labelled as holding only inside its measured range |

⛔ **No arm is added after the fact.** A vocabulary arm (`grass` → `low vegetation`, which cost
**−2.71** on Potsdam) is an obvious follow-up and is **explicitly a separate pre-registration**,
not part of this one.

⚠️ **The configuration trap to check before any deployment run, not after:**
`cfg_vaihingen.py` sets **`confidence_threshold=0.4`** where LoveDA and Potsdam use 0.5. That is
SAM 3's *decoder* threshold and changes `seg_logits` themselves, so a generated config that
hardcodes 0.5 runs a **different model**. The templates were fixed to inherit from `_base_`, but
**that fix has never been exercised on a dataset whose base value differs.** Read the generated
configs.

---

## 3. What is already on the record, and is not a prediction

- reproduction **60.76** vs published **60.8**
- `clutter` **0.90%** of labelled pixels, IoU **6.39**, precision **6.67%**, costing the published
  headline **10.88** mIoU — an **18.5×** leverage of metric share over pixel share
- **9.04%** of pixels are eroded no-label and excluded, so 60.8 is computed over 91% of the image
- train/val class shares agree within ~1.5 pp, so **train→val transfer is a fair test here**
