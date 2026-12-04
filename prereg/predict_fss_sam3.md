# Pre-registration: a released example-image method on our tiles (FSS-SAM3, Tsai et al.) at equal labels

**Written 4 Dec 2026, before any code for this arm exists.** The commit hash is the timestamp. User's request 4 Dec
("do all fixes from 1 to 7", item 3b; GPU queue approved; `docs/SUBMISSION_PLAN.md` step 3). Queued after LoRA.

## 1. Why, and what is run

The equal-label paper lists the example-image (visual-support) SAM 3 methods as not run. Tsai, Lin and Wang (arXiv
2604.05433; code `github.com/WongKinYiu/FSS-SAM3`, commit `b82ba83`, read 4 Dec) are training-free. They paste a
support image and the query on one 1008 × 1008 canvas (vertical, support on top, 60 % of the height, both resized),
then prompt frozen SAM 3 with the class word and a positive box around the support object. The prediction is the
query part of the canvas (`model/evaluate.py`, `PairwiseSam3Evaluator`). Their benchmarks are object classes
(COCO-20i, PASCAL-5i), one class per episode. Ours are land-cover legends. The adaptation below is fixed now and
named as ours.

| choice | why | alternative not taken, and its status |
|---|---|---|
| inside SegEarth-OV3's scoring: for each class word, the view is replaced by FSS-SAM3's canvas (their layout and ratio, 1-shot) prompted with the word and the support box; SegEarth-OV3's fusion (instance × score, semantic head, presence) runs on the canvas, and the query part is cropped and resized back to the view | the comparison then differs from the zero-label model only in the example image; every other arm is scored by this pipeline | their binary per-episode masks: no rule to merge classes into one map (rejected) |
| support for class c: of the draw's 25 labelled tiles (FT(25)'s tiles), the one with the most pixels of c (first in order on ties); box = bounding box of the largest 8-connected region of c in it | land-cover classes are regions, not objects; a box around all pixels of a class is the whole tile | k-shot layouts (their 5-shot L-shape): not run (one adaptation) |
| a class absent from all 25 tiles keeps the plain text query | nothing to show | – |
| the catch-all class (LoveDA and UAVid `background`, Potsdam and Vaihingen `clutter`) keeps the plain text query | it is the below-threshold sink of SegEarth-OV3's rule, not a concept with an example; DLRSD has no catch-all, so all 17 classes get a support | an example for the catch-all: not run |
| decision: SegEarth-OV3's published threshold, no fit (FSA) | the method fits nothing; with labels, the decision-rule arms are measured separately | τ refitted on the 25 tiles: the support tile would score itself (leak), not run |
| five datasets, three draws, EV300 tiles (UAVid 70 frames), bars from the records (P_A, P_C, FS, FT on the same tiles) | the equal-label protocol | – |

The query occupies 40 % of the canvas height, so it is seen at lower resolution than in the published path. That is
their method; the cost is reported, not corrected.

## 2. Closed results that could predict failure

1. **Tsai et al. §7 report that a frozen SAM 3 memory across disjoint images fails, and negative prompts hurt.** Our
   memory-propagation phase 0 (arm D, other area) agreed. The canvas is their working alternative; it is untested on
   aerial images.
2. **Resolution matters here:** on LoveDA the context window's resolution cost cancelled its content gain
   (`docs/PROJECT_HISTORY.md`, context). The canvas halves the query's height, which predicts losses on LoveDA and
   DLRSD's small objects.
3. **Textual inversion, the other frozen few-shot method, stays below zero labels on LoveDA** (Stage D). This
   predicts that V1 fails on LoveDA.
Three closed results lean against V1. The run answers a named reviewer request with released code, so it is run, and
V2 and V3 are the paper's claims.

## 3. Gates (hard stops)

- **G-self:** CPU self-test of the canvas geometry (rectangles, box normalisation, crop and resize back), the support
  and box rule, and the merge.
- **G-pub:** with no support for any class, the patched view function reproduces the published scores bit for bit
  on 5 evaluation tiles (it is a copy of the published fusion; this checks the copy).
- **G-sup:** every chosen support tile is one of the draw's 25 labelled tiles, and its box has a positive area.
- **G-zero:** the published decision on the published cache equals Stage C's recorded P_A for the evaluation tiles.
- **Budget:** the runner stops at 14 h.

## 4. Predictions (land-cover mIoU, mean of three draws, 95 % scene-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| V1 | | example images help the zero-label model: FSA − P_A > 0 with interval > 0 on ≥ 3 of 5 |
| V2 | ⭐ | the fine-tune beats the example-image method at 25 tiles: FT − FSA > 0 with interval > 0 on ≥ 4 of 5 |
| V3 | | the frozen fused model also beats it: FS − FSA > 0 with interval > 0 on ≥ 3 of 5 |

Consequence: the limitation "visual-support methods were not run" is replaced by the measured arm. If V2 fails, the
paper's recommendation says on which datasets an example-image method is the better use of 25 tiles.

## 5. Files

`scripts/fss_sam3.py` (`selftest`, `run`, `card`), runner `scripts/run_fss_sam3.sh`, log `~/logs/fss_sam3.log`,
outputs `~/fable_outputs/fss_sam3/`, results `results/fss_sam3/SCORECARD.md`, `fss_sam3.json`. The released code is
read, not imported: the canvas is re-implemented in our script (about 30 lines of theirs) and checked by G-self.
