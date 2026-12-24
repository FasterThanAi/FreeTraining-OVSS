# Prior art for the anchor, the negatives and "specify the rest" (full texts read 3 Dec 2026)

Read on the user's request of 3 Dec ("then do the reading of the work you said to me"). These six papers had been
read only at abstract level, or through a summarising fetch, in `reports/Novel SAM 3 few label methods.md` and
`docs/NOVELTY_ROUND2.md` / `docs/PRIOR_ART_SCOPE.md` ("MiB, PLOP, LwF: not read"). Each was read from the arXiv PDF
(text extraction). Sections read are stated per paper. Venues are given only where the PDF states them.
Earlier reading (ZiRa, DitHub, FC-CLIP, WiSE-FT, calibrated stacking): `docs/PRIOR_ART_SCOPE.md`.

Our arms, for reference (unit: a fixed third of the classes is never labelled; their pixels are ignored by FT):
FT = plain fine-tune; N = never-labelled pixels are negatives for the labelled words; A = on never-labelled pixels the
labelled words are trained towards the published model's score (soft BCE); Ev = the same teacher term on every
pixel; S* = scope (never-labelled words scored with the published weights); D* = deferral to the published decision
where it is a never-labelled class.

## 1. Yan, "Text Alone Predicts Which Classes a Segmentation Readout Keeps", arXiv 2611.11926v1 (9 Nov 2026). Read in full.

- Setting: a frozen spatially aware encoder (TIPSv2) with a trained readout. The readout has a frozen branch and a
  learning branch added through a zero-initialised residual; both score pixel–class pairs by scaled cosine to the
  class's text vector (Sec. 3). Trained once on COCO-Stuff-171 with full labels; deployed on ADE-150, PC-59/459,
  A-847, VOC, Cityscapes vocabularies.
- **Diagnosis.** "Vocabulary-support collapse": after training, a deployed class that is far from the training names
  wins no pixel (adapter-only IoU < 1%). ADE-150: 51 of 150 classes collapse; 28 of the 51 were above 10 IoU before
  training (Sec. 4). The collapse risk is ranked by s_c = max_j cos(t_c, t_j^train) at AUROC 0.69–0.96 over nine
  families (Tab. 2). The collapsed class's pixels go to a near-vocabulary neighbour in 93%/96% of cases (a palm's to
  tree); an oracle linear probe on the same frozen features reaches 28.6 IoU on the collapsed classes, against 0.11
  for the trained readout (Sec. 5.4).
- **The same unit as ours, on natural images (Sec. 4.2, Fig. 5, Tab. 4).** COCO-171 is split into two halves; one
  readout is trained per half "on the same images with the other half's pixels ignored". For a deployment class whose
  COCO counterpart is in or out of the trained half, the paired gain difference is +9.2 to +21.8 IoU. Membership holds
  the class at the frozen level (+2.6), absence destroys it (−18.2). Far names appended without pixels all collapse.
  Removing one name from training drops that class by 39 to 86 IoU points.
- **Mechanism they give (Sec. 5).** Under softmax CE the update lies in the span of the training text vectors; the
  readout's amplitude keeps growing; far classes lose every argmax vote to near names. "A BCE readout with no softmax
  competition collapses every far class and halves the near ones (two families)" (Sec. 5.3).
- **Remedies (Sec. 6, Tab. 5), far-band IoU vs the full head, L/14, ADE-150 / PC-459 / A-847.** Early stopping
  (epoch 1) +16.2 / +8.1 / +8.3; amplitude projection +15.3 / +6.5 / +8.1; residual-amplitude constraint
  +15.3 / +7.1 / +8.0; quadratic penalty +8.7 / +3.3 / +4.3; during training, an L2 brake on the residual (no labels)
  +8.4 / +3.1 / +4.0; a KL towards the frozen predictions over 900 held-out names +15.4 / +6.6 (A-847 column not
  extracted cleanly); test-time entropy minimisation −2.0 / −0.5 / −0.4. "Prevention cannot buy information": the
  stronger arm reaches only the frozen level on A-847. "One global fusion turn beats per-class oracle tuning."
  A label-free gate between the two branches, set once on source held-out classes, is within 0.3 mIoU of the
  per-vocabulary oracle (Sec. 3).
- SAM 3 appears once, as a target of the near-name decoy attack (Sec. 5.3), not as a fine-tuned model.
- **What this takes from us.** The finding "training on some classes, with the others' pixels ignored, makes the
  others lose, and their pixels go to labelled neighbours" is Yan's Sec. 4.2 in general form, with a text predictor and
  a mechanism. Our UAVid `tree`/`vegetation` collapse and the competition route (scope recovers little, so the loss is
  labelled classes taking the pixels) are instances of it. Yan must be cited wherever the equal-label paper states
  this finding.
- **What it does not cover.** A model that is fine-tuned, not a residual readout (our 40.5M parameters after SAM 3's
  encoders, per-word sigmoid and presence scores); few labels (25/200 tiles; Yan trains on all of COCO-Stuff); the
  never-labelled classes inside the same images and the same legend, scored as a harmonic mean with the labelled ones;
  remote sensing; and the remedies we compared (deferral, scope, WiSE-FT, negatives, the pixel-restricted anchor) at
  equal labels. Yan's KL-to-frozen on held-out names is applied on every pixel; our Ev arm is that form (without a
  name bank) and was worse than the pixel-restricted A on all four losing datasets at 200 tiles
  (`results/sam3ft/SCORECARD_anchor.md`; UAVid SA − SEv on H +4.37).
- **A cheap check it suggests (not run; would need a pre-registration):** does s_c, computed with SAM 3's text encoder
  between each never-labelled class and the labelled ones, rank our per-class FT − P losses in the U25 / U200 records?
  CPU only, recorded per-class tables. Few cells (2–6 never-labelled classes × 5 datasets × 3 draws), so it can only be
  descriptive.

## 2. MiB: Cermelli et al., "Modeling the Background for Incremental Learning in Semantic Segmentation", arXiv 2002.00718v2. Read: Sec. 1, 3.

- Class-incremental segmentation: at step t only the new classes C^t are labelled; everything else is "background",
  which may hold old classes (seen earlier) or future ones.
- **Unbiased cross-entropy (Eq. 3–4):** a background-labelled pixel is scored against the probability of
  "background or any old class", so the new model is not pushed to call old classes background. The text states that
  ignoring background pixels in the CE "is a sub-optimal solution".
- **Unbiased distillation (Eq. 5–7):** the old model's softmax over old classes is distilled into the new model on all
  pixels; the old model's background probability is matched to the new model's "background or new class".
- **Initialisation (Eq. 8–9):** new classifiers start from the old background classifier with bias − log|C^t|.
- **Relation to ours.** In our unit the label map is complete for the labelled classes: a never-labelled pixel is
  certainly none of them. So MiB's first problem (old classes hidden in the background) does not arise for the
  labelled words, and our N (never-labelled pixels as negatives for the labelled words) is the plain supervised loss,
  not MiB's unbiased one. MiB's statement that ignoring those pixels is sub-optimal applies to our FT, which ignores
  them. MiB's distillation of the old model's outputs is the LwF family (Sec. 4 below), in softmax form with a
  background re-grouping we do not have (SAM 3 scores each word with its own sigmoid).

## 3. PLOP: Douillard et al., "PLOP: Learning without Forgetting for Continual Semantic Segmentation", arXiv 2011.11390v3. Read: Sec. 3.

- **Local POD (Eq. 1–5):** L2 between width- and height-pooled feature statistics of the old and new models, at
  several layers and on a spatial pyramid of sub-regions.
- **Pseudo-labels (Eq. 6–8):** background pixels get the old model's argmax among old classes as their target, kept
  only where the old model's entropy is below a per-class threshold (the median entropy of that class's predicted
  pixels); the CE is re-weighted by the share of accepted pixels.
- **Relation to ours.** Our A is a soft-target counterpart for the *labelled* words only (their target on
  never-labelled pixels is the published score). PLOP's form would instead give the never-labelled words hard
  pseudo-labels from the published model on their own unlabelled pixels, i.e. train those words; we never trained the
  never-labelled words (P3's design keeps them untouched). That arm, and feature distillation of the Local POD kind,
  are untested here. Both are known remedies, not candidates for a claim.

## 4. LwF: Li and Hoiem, "Learning without Forgetting", arXiv 1606.09282v3. Read: Sec. 3 (method, Fig. 3, implementation).

- Record the original network's outputs Y_o for the old tasks on the new task's images, then train all parameters on
  L_new + λ_o · L_old, where L_old is Hinton's distillation with temperature T = 2 (Eq. 1–4), λ_o = 1 in most
  experiments. "It is important to constrain outputs for original tasks to be similar to the original network, but
  the similarity measure is not crucial."
- **Relation to ours.** The anchor is an LwF-type term: the teacher is the original (published) model's recorded
  output on the new data. Two differences, both choices rather than new mechanisms: it is restricted to the pixels
  nobody labelled, and it targets the scores of the *labelled* words (the new task's outputs), not the old tasks'
  outputs. The LwF-faithful form, distilling the published scores of the never-labelled words, is bounded by scope:
  scope uses exactly the published weights for those words at inference, i.e. a perfect distillation of their own
  scores, and scope did not recover the loss (paper macros scScopeRecLo/Hi: −4.75 to −0.48 of it at 200 tiles), because
  the loss comes from labelled classes taking the pixels.
- **Consequence:** the anchor is "an LwF-type distillation restricted to never-labelled pixels and to the labelled
  words". This is how the paper may describe it; no novelty claim (as already stated in
  `prereg/predict_sam3ft_anchor.md`).

## 5. OGEN: Zang et al., "Overcoming the Pitfalls of Vision-Language Model Finetuning for OOD Generalization", ICLR 2024 (stated on the PDF), arXiv 2401.15914v2. Read: Sec. 1–4.1, Tab. 1, 3–4.

- Image classification with CLIP prompt learning (CoOp and others), base-to-new split on 11 datasets.
- Finding: long prompt tuning without regularisation overfits the base classes and lowers the new ones; CoOp
  (200 epochs) new-class accuracy 63.22, with OGEN 69.54 (Tab. 1, mean of 11 datasets). They state that early stopping
  "seems insufficient" (Fig. 1b: no checkpoint with a good trade-off), which disagrees with Yan's early-stopping repair
  in a different regime.
- Method: a class-conditional feature generator (one cross-attention layer + LayerNorm) synthesises image features of
  unknown classes from their names by extrapolating from the K nearest known classes (text similarity), and the
  prompts are trained on a joint softmax over known + synthesised unknown classes (Eq. 5–6); plus "adaptive local
  mean teacher" self-distillation from recent checkpoints (Eq. 7–8).
- **Relation to ours.** Uses the names of classes without labels during fine-tuning, which is the idea class of
  "specify the rest". It is classification, needs a known/unknown split of the training classes to train the
  generator, and works in CLIP's image-embedding space. Not a segmentation remedy; nothing in it addresses pixels of
  unlabelled classes inside labelled images.

## 6. AttrSeg: Ma et al., "Open-Vocabulary Semantic Segmentation via Attribute Decomposition-Aggregation", NeurIPS 2023 (stated on the PDF), arXiv 2309.00096v2. Read: Sec. 1–3, Sec. 4 setup.

- Frozen CLIP encoders; class names are replaced by attribute descriptions (LLM-generated for PASCAL/COCO; manual
  for a new "Fantastic Beasts" set of 20 invented creatures). "Category names (and synonyms) are strictly not
  contained in this set" (Sec. 3.2). A trained hierarchical aggregator (fusion + slot-attention clustering, L = 4
  stages) groups the attribute embeddings into one class token; mask = similarity with visual tokens, sigmoid,
  threshold. Trained with CE on base classes; evaluated on held-out folds of PASCAL-5i / COCO-20i and on PAS-20, PC-59.
- **Relation to ours.** "Train on some classes, describe the others in words at test time" is AttrSeg's protocol, with
  a module trained to *read* descriptions. Our spec-after-fine-tune run (`results/spec_ft/SCORECARD.md`) fine-tuned
  SAM 3 on class *names* and then added definition nouns: never-labelled classes lost (D − P −10.07). The difference
  that matters is that AttrSeg trains with descriptions throughout. A "specify the rest" method for SAM 3 would have to
  do the same, which makes it AttrSeg's design on another model, not a new idea.

## 7. What changes in our claims (3 Dec)

- **Diagnosis:** not ours. Fine-tuning on some classes with the others ignored makes the others collapse into near
  labelled neighbours: Yan Sec. 4.2 (natural images, trained readout, full labels). The equal-label paper must cite
  Yan where it states this and keep only the measurement: SAM 3 fine-tuned at 25 and 200 tiles, remote sensing, the
  known remedies compared at equal labels.
- **Anchor:** an LwF-type distillation (Li and Hoiem; MiB's distillation term in segmentation) restricted to the
  never-labelled pixels and the labelled words. Not a method claim (already the paper's position).
- **Negatives:** the plain supervised loss once the label map is complete for the labelled classes; MiB's argument
  against ignoring unlabelled pixels covers it.
- **Untested known remedies:** PLOP's confident pseudo-labels for the never-labelled words; feature distillation
  (Local POD); Yan's amplitude knob (early stopping, residual L2 brake) and name-bank KL; OGEN-style synthesised
  unknowns. None is a novelty candidate. If a reviewer asks "did you try X", these are the names.
- **"Specify the rest" (candidate 2 of the 3 Dec report):** AttrSeg's protocol; our own spec-after-fine-tune result is
  negative. Downgrade it.
- **Corrections to `reports/Novel SAM 3 few label methods.md`** (written from abstracts and a summarising fetch):
  - Yan's numbers in that report (AUROC 0.69–0.96, nine families, name-bank KL, label-free gate, SAM 3 only as an attack
    target, "one global fusion turn beats per-class oracle tuning") are confirmed by the PDF.
  - Missing there: Yan's Sec. 4.2 half-split with ignored pixels, which is our unit, and the BCE-readout collapse
    sentence.
  - "MiB's marginal targets": confirmed (Eq. 3–4, 7). MiB's text also argues against ignoring unlabelled pixels.
  - OGEN's CoOp new-class figure 63.22 is confirmed (Tab. 1). The PromptSRC 76.10 and CLIP 74.22 figures could not be read
    off OGEN's Tab. 1 as extracted (the average row is scrambled) and stay unverified.
