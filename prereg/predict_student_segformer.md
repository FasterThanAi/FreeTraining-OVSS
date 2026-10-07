# Pre-registration: a stronger student (SegFormer-B2) at 200 labelled tiles

**Written 7 Oct 2026, before any SegFormer student was trained.** Commit hash is the timestamp.

## Why

Idea 3 (`STUDENT_RESULTS.md`) showed that a ResNet-18 + FPN student trained on the 200 labelled,
scene-disjoint calibration tiles beats calibrated SAM 3, and that fusing the two beats both. The
obvious reviewer question: *"ResNet-18 is a 2016 backbone. With a modern segmenter, does SAM 3
still add anything?"* This run answers it with SegFormer-B2 (Xie et al., NeurIPS 2021: a Mix
Transformer encoder, ImageNet-1k pretrained `nvidia/mit-b2`, and an all-MLP decoder; ~27 M
parameters against ResNet-18 + FPN's ~11 M).

## Fixed in advance

- `scripts/student_distill.py --arch segformer-b2 --skip-pl`. SUP students only. PL is not re-run.
- **Same everything else as the recorded scene-disjoint ResNet-18 rows**:
  - same caches;
  - same split seed and the same group rules (Potsdam `--group-re '^(\d+_\d+)_'`, LoveDA
    `--group-block 100`, Vaihingen calibration from the train split);
  - same seeds (0, 1), 2000 iterations, crop 512, effective batch 8, flip-TTA.
  - The teacher arms A and C must reproduce the recorded values exactly (C 71.94 / 73.73 / 50.08).
    If they do not, the split differs and the comparison is void. **Stop.**
- **The only differences are the student and its optimiser**: the standard SegFormer recipe,
  AdamW at 6e-5 with the decoder at 10x, weight decay 0.01, 150-iteration warm-up, then poly.
  This was not tuned on any result.
- If batch 8 does not fit in 16 GB, use batch 4 x 2 accumulation (same effective batch).
- The encoder implementation (`scripts/segformer_lite.py`) matches the Hugging Face reference
  to 2e-6 on encoder features and decoder logits (`scripts/test_segformer_lite.py`), and its
  weights load strictly. A partial load is fatal.

## Reference values (ResNet-18, scene-disjoint, land cover, Δ vs C)

| dataset | C | SS | FS | FS − SS |
|---|---|---|---|---|
| Potsdam | 71.94 | +6.09 | +8.84 | +2.75 |
| Vaihingen | 73.73 | +4.26 | +7.00 | +2.74 |
| LoveDA | 50.08 | +9.17 | +10.89 | +1.72 |

## Predictions

| | prediction | bar |
|---|---|---|
| **G1** | the SegFormer student alone beats the ResNet-18 student alone | SS(SegFormer) > SS(ResNet) on **≥ 2 of 3** datasets |
| **G2** | fusion stays at or above calibrated SAM 3 | FS(SegFormer) ≥ C on **3 of 3** |
| **G3** ⭐ | a stronger student leaves less for SAM 3 to add | FS − SS smaller than ResNet's on **≥ 2 of 3** |
| **G4** | SAM 3 still adds something on top of the stronger student | FS − SS > 0 on **≥ 2 of 3** |
| **G5** | both metrics agree | full and land-cover Δ have the same sign for SS and FS on 3 of 3 |

Point guesses: SS +1 to +3 above ResNet on Potsdam and Vaihingen; FS − SS about +1 to +2.

## Branches (written now, read after)

- **G1 fails on all three datasets.** 2000 iterations at this budget are not enough for a
  transformer (published SegFormer recipes run 40k to 160k iterations). Report it as "at an
  equal training budget the stronger architecture does not help". Do **not** report "SegFormer
  is weaker", and do **not** re-run with more iterations to get a different answer.
- **G1 holds, G3 holds, G4 holds.** The expected result. The paper says SAM 3's added value
  shrinks with student strength but survives. The break-even claim gains a sentence.
- **G1 holds, G4 fails.** With a modern student at 200 tiles, SAM 3 adds nothing on land cover.
  The paper must say so: the foundation model's value is confined to budgets below 200 tiles.
  ⚠️ FS can fall below SS, because α is fitted against C and the α grid cannot express
  "student alone".
- **G1 holds, G3 fails (FS − SS does not shrink).** SAM 3's contribution is robust to student
  strength. That strengthens the fusion claim.
- **G2 fails.** The α fit is unreliable at this budget. Report it, and read the fitted α values.

## What this run cannot say

Two seeds, three datasets, one stronger architecture. It is not a survey of segmenters, and the
student-alone numbers are cross-fitted (each student sees 100 tiles), as in the ResNet runs.

## Outcome

*(appended after the run)*
