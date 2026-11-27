# ConceptBank (Pei et al., arXiv 2602.06333): reading notes and baseline plan (27 Nov 2026)

## How it was read

- **Paper:** arXiv HTML, the full text verbatim (three offset reads; only ~42 characters of a link were unread),
  including appendices A–F. Repo title: "Taming SAM3 under Distribution Shift: ConceptBank for Support-Assisted
  Open-Vocabulary Segmentation".
- **Code:** github.com/PGSmall/ConceptBank, main at `3c890c7` (14 Aug 2026). Read through GitHub's web pages only;
  nothing was downloaded. A `git clone` was declined by the user on 27 Nov.
- **License:** none. LICENSE returns 404, so treat the code as all rights reserved: we may run it for evaluation, but
  must not redistribute it.

## What it does

1. **Prototype per class.** Mask-pooled SAM 3 image embeddings of ground-truth crops from the **whole training split**
   (LoveDA: 2,522 images).
2. **Representative mining.** K crops per class nearest the prototype (paper default K = 10). The released configs use
   `calib_per_class` 10 for LoveDA and 50 for Potsdam and Vaihingen.
3. **Concept pooling.**
   - Candidate phrases per class come from a hand- or LLM-written list. The paper uses GPT-5.2 with a rule to "avoid
     introducing new visual concepts".
   - The code has **no LLM call**: it reads `configs/ext_cls/cls_*.txt`.
   - LoveDA's list already contains sub-types and confusable things, for example barren = "construction site,
     wasteland, sand, mud, excavation area"; building = "factory, warehouse".
   - Each phrase is scored by mean soft-Dice on the K crops. The phrases' text tokens are fused with
     softmax(score / τ_w), τ_w = 0.15 in the build script (the paper gives no value), giving one embedding per class
     that replaces the text encoder at inference.
4. **Background thresholds** are also set from labels (`bg_thr_mode dice`, a per-class map).
5. **Inference:** whole image, no slide window; argmax, then per-class background thresholds.

## Numbers it reports (`paper_equal/numbers_cited.tex`)

- LoveDA 49.4, Potsdam 60.5, Vaihingen 63.0, iSAID 35.4.
- Its own vanilla SAM 3 (class names only): 35.6 / 54.1 / 49.1 / 17.7.
- SegEarth-OV3 as it reproduced it (appendix Table 12): 47.4 / 57.8 / 60.8 / 27.6.
- **So against SegEarth-OV3 the gain is +2.0 / +2.7 / +2.2 / +7.8.** The +13.0 headline is against a vanilla SAM 3
  without SegEarth-OV3's rewritten names.
- No per-class numbers, no few-shot ablation, no unseen classes, no cross-dataset transfer.
- Defaults K, J and the use of Dice were swept on the reported benchmarks. The paper does not say whether these
  choices were selected there.

## What it means for us

- **Equal-label paper:**
  - It is a label-using step on frozen SAM 3, on our benchmarks, with thousands of labelled images.
  - Our price list predicts that a step worth +2 over SegEarth-OV3 costs a handful of labelled tiles. At 25 tiles,
    fine-tuning and the fused model are already several points above the published model, but that is a different
    protocol (our tiles, land-cover mIoU).
  - The only fair statement comes from running it at 5 / 25 / 200 of our tiles. Cited 27 Nov in Related Work and
    Limitations (`pei2026conceptbank`).
- **Concept-bank candidate (`prereg/predict_concept_bank.md`):**
  - Its "non-legend concepts" distinction is **weaker than stated on 27 Nov afternoon**: ConceptBank's own lists
    already include sub-types and some confusable classes.
  - What remains different:
    - concepts of other classes and of non-classes (shadow, greenhouse for agricultural), combined on output score
      maps;
    - fitted from a few tiles;
    - no class-specific list written by anyone.
  - Stage 1 still answers the measurable question: is there room?

## Baseline plan (needs the user's go-ahead: download plus a new environment)

1. Do not install into `segov3`.
   - Their stack is Python 3.12, torch 2.9.1+cu126, and mmcv 2.2.0 built from source. Building from source is
     forbidden here, because system nvcc 13.3 does not match.
   - Two options:
     - (a) a new conda env `conceptbank` with a prebuilt mmcv wheel, if one exists for torch 2.9 (unverified);
     - (b) run their two files (`sam3_concept_bank.py`, `sam3_ovss.py`) in `segov3`, with `compile=False`. They call
       only `sam3` plus mmseg, so this may work with torch 2.4 (untested).
2. Give their builder our labelled tiles as the "train" split: a folder holding only the n tiles of each draw. The
   code takes the split from the config's `data_prefix`.
3. Score their output on EV300 with our scorer, at the same grid. Arms: CB(n) − P_C(n), CB(n) − FT(n), and CB with
   their full training split as a ceiling.
4. A pre-registration is needed before any run (CLAUDE.md rule).
