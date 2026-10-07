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

## Outcome (7 Oct 2026, run 1) — Potsdam and LoveDA scored; Vaihingen VOID, re-run pending

Land cover, Δ vs C, 2 seeds, every Δ the same sign in both seeds. Full mIoU in brackets.

| dataset | C | SS SegFormer | SS ResNet | FS SegFormer | FS ResNet | FS − SS SegFormer | FS − SS ResNet | α |
|---|---|---|---|---|---|---|---|---|
| Potsdam | 71.94 ✅ | **+7.12** [+5.33] | +6.09 | **+9.18** [+7.28] | +8.84 | +2.06 | +2.75 | 2, 2 |
| LoveDA | 50.08 ✅ | **+10.78** [+12.07] | +9.17 | **+11.59** [+12.23] | +10.89 | +0.81 | +1.72 | 2, 2 |
| Vaihingen | ⛔ 77.21 ≠ 73.73 | *void* | +4.26 | *void* | +7.00 | — | +2.74 | — |

⛔ **Vaihingen is void, and the cause is my runner, not the data.** `run_student_segformer.sh` found
the Vaihingen caches with a simpler glob than `run_student.sh` and lost its exclusion filter, so it
took `~/outputs/vaihingen_ctx_full` (context-padding windows, `CONTEXT_PADDING_RESULTS.md` §3) for
both splits. The C gate caught it exactly as designed (77.21 against 73.73). The students trained on
labels that do not line up with the image tiles (SS 18.68), and the fusion fell back to α = 0.
Fixed: the runner now uses `run_student.sh`'s selector verbatim, and `student_distill.py` refuses to
reuse an output directory produced from different caches. **The Vaihingen re-run is an input fix
of a run that never reached its data, not a re-run after seeing a result**; Potsdam and LoveDA are
unaffected (their C reproduces to the hundredth).

| | bar | Potsdam | LoveDA | Vaihingen | status |
|---|---|---|---|---|---|
| **G1** | SS SegFormer > SS ResNet on ≥ 2 of 3 | ✅ +1.03 | ✅ +1.61 | pending | ✅ **holds already** |
| **G2** | FS ≥ C on 3 of 3 | ✅ | ✅ | pending | ⏳ |
| **G3** ⭐ | FS − SS smaller than ResNet's on ≥ 2 of 3 | ✅ 2.06 < 2.75 | ✅ 0.81 < 1.72 | pending | ✅ **holds already** |
| **G4** | FS − SS > 0 on ≥ 2 of 3 | ✅ | ✅ (0.59, 1.02 per seed) | pending | ✅ **holds already** |
| **G5** | full and land cover agree in sign, SS and FS, 3 of 3 | ✅ | ✅ | pending | ⏳ |

**Branch reached: "G1 holds, G3 holds, G4 holds", the expected one.** A stronger student is
stronger (+1.0 to +1.6 alone). It shrinks what SAM 3 adds on top (Potsdam +2.75 → +2.06, LoveDA
+1.72 → +0.81) but does not remove it, and the fused rule is still the best arm on both datasets.
⭐ Per class, SAM 3's surviving contribution is visible where the student is weak: on LoveDA the
SegFormer student alone loses `building` (−1.30) and the fusion turns it into +2.49.
⚠️ LoveDA's FS − SS of +0.81 is small (+0.59 and +1.02 per seed): at 200 tiles from two scenes, with
a modern student, SAM 3 is close to its break-even on that dataset.
Cost: ~12 min per student on Potsdam/Vaihingen and ~20 min on LoveDA, peak 7.6 GiB at batch 8.

## Outcome, complete (7 Oct 2026, Vaihingen re-run with the correct caches) — ✅ 5 of 5

| dataset | C | SS ResNet | **SS SegFormer** | FS ResNet | **FS SegFormer** | FS − SS ResNet → SegFormer | α |
|---|---|---|---|---|---|---|---|
| Potsdam | 71.94 ✅ | +6.09 | **+7.12** [+5.33] | +8.84 | **+9.18** [+7.28] | +2.75 → +2.06 | 2, 2 |
| Vaihingen | 73.73 ✅ | +4.26 | **+5.94** [+7.35] | +7.00 | **+7.80** [+9.61] | +2.74 → +1.86 | 2, 1 |
| LoveDA | 50.08 ✅ | +9.17 | **+10.78** [+12.07] | +10.89 | **+11.59** [+12.23] | +1.72 → +0.81 | 2, 2 |

| | bar | result | |
|---|---|---|---|
| G1 | SS SegFormer > SS ResNet on ≥ 2 of 3 | **3 of 3** (+1.03, +1.68, +1.61) | ✅ |
| G2 | FS ≥ C on 3 of 3 | 3 of 3 | ✅ |
| G3 ⭐ | FS − SS smaller than ResNet's on ≥ 2 of 3 | **3 of 3** | ✅ |
| G4 | FS − SS > 0 on ≥ 2 of 3 | **3 of 3** | ✅ |
| G5 | full and land cover agree in sign | 3 of 3 | ✅ |

**Branch: G1, G3, G4 hold — the expected one.** A modern student is +1.0 to +1.7 stronger; SAM 3's
contribution on top shrinks by a third to a half (to +0.81–2.06) but stays positive on every dataset,
and the fused rule remains the best arm everywhere. ⭐ SAM 3's surviving value sits on the classes the
student handles worst: Vaihingen `car` +0.66 alone → +5.41 fused, LoveDA `building` −1.30 → +2.49.
