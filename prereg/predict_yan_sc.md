# Pre-registration: does Yan's text predictor rank which never-labelled classes lose after fine-tuning SAM 3?

**Written 4 Dec 2026, before any text vector is computed and before the script exists.** The commit hash is the
timestamp. User's request 4 Dec ("do all fixes from 1 to 7", item 4 of the self-review; `docs/SUBMISSION_PLAN.md`
step 0). CPU only, recorded per-class tables; no GPU, no training. Descriptive by size (14 classes per budget).

## 1. Why

Yan (arXiv 2611.11926v1, Sec. 4, Tab. 2; read in full 3 Dec, `docs/PRIOR_ART_CONTINUAL.md` §1) ranks which classes a
trained readout loses by s_c = max_j cos(t_c, t_j^train), the text similarity of a class name to the nearest trained
name (AUROC 0.69-0.96 over nine families, natural images). The equal-label paper cites Yan for the collapse. If the
same text statistic, computed with SAM 3's own text encoder, ranks our per-class losses after a few-label fine-tune of
SAM 3 on remote-sensing tiles, the citation becomes a measured carry-over; if it does not, that is one sentence too.

| choice | why | alternative not taken, and its status |
|---|---|---|
| outcome Δ_c = IoU_FT(c) − IoU_P(c), never-labelled class c, mean of the three recorded draws, from `results/sam3ft/sam3ft_anchor25.json` (25 tiles, `per_class` FT and P) and `results/sam3ft/sam3ft_scope.json` (200 tiles, `per_class` FT and P) | the plain fine-tune's loss is what Yan's statistic is about; recorded, no rerun | a collapse indicator (IoU < 1 %) as Yan: almost none of our classes reach it (argued from the tables; not used) |
| text vector of a phrase: SAM 3's language backbone as used by the detector (`VETextEncoder`, published weights), output `text_memory_resized` (256-d, what the decoder reads), mean over the non-padding tokens, L2-normalised | it is the representation SAM 3's fine-tuned decoder actually sees; SAM 3 has no pooled text vector (`pool_type='none'`) | the end-of-text token of the 1024-d encoder output, CLIP-style: secondary (Y4) |
| class vector: the L2-normalised mean of its phrases' vectors (published vocabulary files `cls_<ds>.txt`; e.g. LoveDA `forest,tree`) | one vector per class, as Yan; uses exactly the words that were queried | max over phrase pairs: not used |
| s_c = max over the labelled classes j of the dataset (`seen` in the record) of cos(t_c, t_j) | Yan's definition, with "trained names" = the labelled words of the unit | mean similarity: not Yan's statistic (rejected) |
| primary statistic: Spearman ρ over the 14 never-labelled classes (LoveDA 2, Potsdam 2, Vaihingen 2, UAVid 2, DLRSD 6) after centring s_c and Δ within each dataset; p one-sided (ρ < 0), 10,000 permutations of s_c within each dataset, seed 0 | dataset-level differences (Potsdam gains overall) would otherwise dominate 14 points | the raw pooled ρ with free permutations: reported as secondary |

## 2. Closed results that could predict failure

1. **Where the lost pixels go.** At 25 tiles most of the never-labelled loss goes to the catch-all, not to labelled
   classes (UAVid FT: 23.2 % of never-labelled pixels discarded against 5.7 % to labelled classes; `flow` in
   `sam3ft_anchor25.json`). Yan's mechanism is loss to near-name labelled classes; a loss to the catch-all need not
   follow name similarity. This predicts a weak ρ.
2. **Scope recovers little** (`results/sam3ft/SCORECARD_scope.md`): the loss is labelled classes taking pixels, which
   is Yan's mechanism, and predicts a negative ρ.
3. Size: 14 classes; |ρ| ≈ 0.46 is needed for p < 0.05. One closed result points each way; the test is cheap and
   descriptive, so it is run.

## 3. Gates (hard stops)

- **G-load:** every `detector.backbone.language_backbone.*` tensor of `weights/sam3/sam3.pt` loads into the
  standalone `VETextEncoder` with no missing and no unexpected key (strict).
- **G-det:** two encodings of the same phrases are identical (max |Δ| = 0).
- **G-rec:** the mean of Δ_c over each dataset's never-labelled classes equals the record's `room.line[ds].FT_P_U`
  (25 tiles) within 0.01, on 5 of 5. At 200 tiles, the same against the scope record's per-dataset FT − P on U if the
  record stores it; otherwise the per-class values are used as read.
- **G-self:** the script's CPU self-test passes (Spearman, centring and the stratified permutation checked on toys).

## 4. Predictions

| id | | prediction |
|---|---|---|
| Y1 | ⭐ | 25 tiles: primary ρ(s_c, Δ_c) < 0 with stratified permutation p < 0.05 |
| Y2 | | 200 tiles: the same |
| Y3 | | within each of the four two-class datasets, the never-labelled class with the higher s_c has the lower Δ at 25 tiles on ≥ 3 of 4 |
| Y4 | | the secondary text vector (end-of-text token) gives a ρ of the same sign as the primary at both budgets |

Branch: Y1 ✅ → one sentence in Sec. V-C and a supplement table ("Yan's text statistic, computed with SAM 3's
encoder, ranks the losses"); Y1 ⛔ → one sentence with ρ and its p, and cause 1 of §2 checked on the flow tables.
Either way no method claim and no other text vector, statistic or class set is tried on these records.

## 5. Files

`scripts/yan_sc.py` (`selftest`, `run`), output `results/yan_sc/yan_sc.json` and `SCORECARD.md` generated from this
prediction list. Run on CPU with `CUDA_VISIBLE_DEVICES=` in env segov3 (nothing installed).
