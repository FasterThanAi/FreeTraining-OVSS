# Vaihingen — the sixth dataset, reproduced at 60.76 against a published 60.8

**25 Sep 2026.** 398 val tiles at 512², `cfg_vaihingen.py` unchanged — its own vocabulary,
`prob_thd=0.1`, `confidence_threshold=0.4`, `bg_idx=5`.

---

## 1. ✅ The gate passed first try

| | published | ours | Δ |
|---|---|---|---|
| LoveDA | 47.4 | 47.38 | 0.02 |
| Potsdam | 57.8 | 57.83 | 0.03 |
| ⭐ **Vaihingen** | ⭐ **60.8** | ⭐ **60.76** | ⭐ **0.04** |
| UAVid | 54.7 | 56.86 | ⚠️ **+2.16, unexplained** |
| DLRSD | ⛔ *none published* | 37.89 | — |

`aAcc 81.26 · mAcc 78.41 · mPrecision 72.40 · mRecall 78.41`

⭐ **This is the gate DLRSD never had.** Its standing weakness is that SegEarth-OV3 publishes no
DLRSD row, so its 37.89 rests on internal consistency alone. Vaihingen has a published number and
reproduces to **0.04**, which makes it the *second-best* reproduction in the project.

## 2. How it was prepared — and three traps avoided

mmsegmentation v1.2.2's own `tools/dataset_converters/vaihingen.py`, at
**`--clip_size 512 --stride_size 512`**. ⭐ The stride is not the converter's default (256); it
matches how Potsdam was prepared, which is provable from Potsdam's tile count: 2016 val tiles ÷ 14
areas = **144 = 12×12**, which is 6000 px at stride 512. Stride 256 would give 529 per area.

⛔⛔ **Three traps in that converter, all silent:**

1. ⭐ **It requires the ERODED ground truth.** Its colour map reserves index **0 for black
   (0,0,0)**, which exists only in the eroded file, and `ISPRSDataset` sets
   `reduce_zero_label=True` to turn that 0 into *ignore*. **The whole encoding is built around it,
   and the published 60.8 is therefore an eroded-GT number.**
2. ⛔⛔ **Feeding it the non-eroded `ground_truth_COMPLETE.zip` overwrites the imagery.** It
   decides image-vs-label by `if 'noBoundary' in src_path`. The eroded files are
   `..._areaN_noBoundary.tif`; the COMPLETE ones are `..._areaN.tif`, so they are written into
   **`img_dir/`**, on top of the aerial photos, with matching names. The run then completes and
   produces a full, plausible, meaningless table.
3. ⛔ **`glob('*.zip')` takes everything in the folder**, and the branch test is a substring match,
   so `'ISPRS_semantic_labeling_Vaihingen' in zipp` is true for three of the five zips ISPRS
   ships. They all extract into one shared temp dir and trample each other.

✅ All three are avoided by giving the converter a directory holding **exactly two** zips:
`ISPRS_semantic_labeling_Vaihingen.zip` and `..._ground_truth_eroded_COMPLETE.zip`.

⚠️ **The "verified to the pixel" claim is WEAKER here than on DLRSD.** There, `2100 × 256 × 256`
closed against the original rasters because tiles were whole images. Vaihingen's converter
**shifts edge tiles back to fit**, so boundary pixels appear in two tiles. The total closes against
`tiles × 512²` and **not** against the source area. Say so.

| | val | train |
|---|---|---|
| tiles | **398** | 344 |
| areas | 17 | 16 |

## 3. ⭐⭐ The catch-all depresses the published headline by 10.87 — the largest in the project

| class | IoU | precision | recall | **P − R** |
|---|---|---|---|---|
| building | 87.20 | 90.47 | 96.02 | −5.55 |
| impervious surface | 76.00 | **94.54** | 79.49 | **+15.05** |
| tree | 74.15 | 80.66 | 90.18 | −9.52 |
| car | 68.73 | 76.48 | 87.15 | −10.67 |
| ⭐ **low vegetation** | **52.10** | **85.59** | **57.10** | ⭐ **+28.49** |
| ⛔ **`clutter`** *(catch-all)* | ⛔ **6.39** | ⛔ **6.67** | 60.51 | −53.84 |

| | |
|---|---|
| full mIoU *(published metric)* | **60.76** |
| ⭐ real-class mean | ⭐ **71.64** |
| ⛔ **what the catch-all costs the headline** | ⛔ **−10.87** |

⛔ **`clutter` fires at 6.67% precision and owns 1/6 = 16.7% of the metric.** Compare Potsdam's
`clutter` at 16.96 IoU (−8.18 on its headline) and OpenEarthMap's `background` at 17.13 (−3.38).
**Vaihingen is the most extreme case of the artefact this paper is about, measured on a published
baseline we did not produce.**

## 4. ⭐⭐⭐ POTSDAM AND VAIHINGEN SHARE SIX IDENTICAL PROMPTS AND FAIL IN MIRROR IMAGE

`cls_vaihingen.txt` is byte-identical to `cls_potsdam.txt`:
`road · building · grass · tree · car · clutter`.

Same model, same prompts, same class definitions, same catch-all, same `prob_thd=0.1` —
**different sensor** (9 cm **IRRG**, near-infrared replacing blue) and different city.

| the under-firing class *(high precision, low recall)* | |
|---|---|
| ⭐ **Potsdam** | **`tree`** — P 93.34 / R **38.63**, gap **+54.7** |
| ⭐ **Vaihingen** | **`low vegetation`** — P 85.59 / R **57.10**, gap **+28.49** |
| and the other green class | Potsdam `grass` is healthy; Vaihingen `tree` is healthy (R 90.18) |

> ⭐⭐ **The two green classes swap roles between the two datasets.** On Potsdam the method's whole
> lever-2 gain is `tree` (+21.17 IoU); if the mechanism is real rather than a Potsdam quirk, the
> gain on Vaihingen must land on **`low vegetation` instead**. That is a sharp, falsifiable,
> mechanism-driven prediction available *before any fit*, and it is what the pre-registration
> commits to.

⚠️ **Plausible cause, unmeasured:** in IRRG both grass and trees are NIR-bright, so the two greens
separate differently than they do in Potsdam's RGB. Stated as a hypothesis, not a finding.

⛔ **And I was once wrong about this dataset in the opposite direction.** I advised dropping
Vaihingen because IRRG would break SAM 3. `BASELINE_NUMBERS.md` records that as refuted by their
published 60.8 — and now by our own 60.76, above both Potsdam and LoveDA.

## 5. What is NOT done

- ⏳ the ground-truth class histogram over all 398 tiles (values ⊆ {0..6}, class shares, eroded
  no-label fraction)
- ⏳ the **pre-registration**, which must be committed before any cache exists
- ⏳ the cache, the oracle bound, and both levers
- ⛔ ⚠️ **`cfg_vaihingen.py` sets `confidence_threshold=0.4`** where LoveDA and Potsdam use 0.5.
  That is SAM 3's *decoder* threshold and changes `seg_logits` themselves, so a generated config
  that hardcodes 0.5 would run a **different model**. The templates were fixed to inherit from
  `_base_`, but **that fix has never been exercised on a dataset where the base value differs** —
  read every generated config here before deploying it.
