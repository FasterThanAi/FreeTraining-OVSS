# Novelty, round 3: a method we could call ours? (27 Nov 2026)

The user asked (27 Nov): "find the solid research work or experiment which we can do and claim our novelty, and that we
call a method ... make sure no one has done before, think in a different direction." This file records the search and
what survives. It is a proposal, not a pre-registration. Rounds 1-2: `docs/NOVELTY_ROUND2.md`, `docs/PRIOR_ART_SCOPE.md`.

## Short answer

No search can prove that nothing like a method exists. After this round, **no candidate survives as "never done
before" with confidence**; one narrow candidate (A) found no direct match in two searches and is the only one worth a
pre-registration. Two new papers bear directly on the equal-label paper and must be read before submission (§3).

## 1. Candidates, in different directions

| | candidate | what would be new | closest prior work found | verdict |
|---|---|---|---|---|
| A | **Threshold-condition questions**: calibrate SAM 3 (or a fine-tuned copy) from a few hundred yes/no answers on pixels placed by the IoU condition q(τ) = IoU/(1+IoU), score-stratified, instead of dense tiles | per-class thresholds chosen in a multi-class argmax with abstention from answers placed where the condition says the information is | Sawade et al., NeurIPS 2010 (active estimation of F-measures, importance sampling); OASIS (Marchant & Rubinstein, arXiv 1703.00617); Poms et al., ICCV 2021 (low-shot validation, ~100 labels for F1). They *estimate* a metric of a fixed classifier; none chooses thresholds. **Search summaries only; not read.** | narrow gap; the only candidate to consider |
| B | Tags (which classes are in a tile, seconds per tile) to adapt SAM 3's presence head, at equal human time with dense tiles | — | **TAG**, arXiv 2610.14651: calibrates SAM 3 with image-level labels only (adapter, BCE + ranking loss on presence) | taken |
| C | Fine-tune without losing never-labelled classes | — | DitHub, FC-CLIP, ZiRa, WiSE-FT, calibrated stacking (read 25 Nov); MiB/PLOP background shift (not read); kNN-CLIP (forgetting in OV segmentation) | prior art; our queued scope and negatives runs measure the known remedies |
| D | Labels that travel between regions (fine-tune adapts the legend, the network learns the look) | a finding, not a method | CrossEarth (domain generalisation, source-trained); ELFSS-AR (arXiv 2607.29278, training-free few-shot with SAM 3 on FLAIR's cross-region shift; summary only) | wait for `predict_sam3ft_region.md` (running) |
| E | Correction-based labels (the user fixes SAM 3's map; untouched regions count as verified) | — | iSAGE (arXiv 2606.10136); SAM 3 §A.3 verification; Benenson & Ferrari (round 2) | taken |
| F | Thresholds without labels for a *fine-tuned* model: BCE fine-tuning may make scores calibrated, then the IoU-optimal τ follows from expected counts on unlabelled tiles | removes the cross-fit/halves cost | decision-theoretic F-optimal thresholds from calibrated probabilities (Lipton et al. 2014; Nan et al. 2012) | the rule is known; whether SAM 3 becomes calibrated after fine-tuning is an untested empirical question, not a method |

## 2. Candidate A in more detail (only if the user wants it)

- **Why it might work:** the threshold condition says the IoU-optimal τ depends on the local precision at τ and on the
  IoU. The local precision is a one-dimensional, roughly monotone curve per class; the score histogram that weights
  it is known without labels. So the labels are needed only to pin down a few points of that curve, near the crossing.
- **Closed results that predict failure (CLAUDE.md rule):**
  - point budget P1 ⛔: 1000 class-stratified random points reach 50-92% of the dense tuned gain; 3,000-10,000 needed;
  - Idea 1 (amortcal): the curve under a 20-bin approximation gives only ~70-85% of lever 1 even when exact.
  - What is different this time: answers are placed by score and by the condition, not at random; the curve is
    fitted per class from the target's own answers, not transferred from other datasets.
- **Value if it works:** a zero-tile calibration that costs minutes of yes/no answers. **Limit:** it improves the
  decision rule, which fine-tuning now dominates (paper Table II); it would be a cheap first step, not the paper's
  best arm.
- **First test (CPU, recorded caches, answers simulated from dense masks; needs a pre-registration):** for
  K = 100, 300, 1000 answers per dataset, the share of the dense 200-tile tuned gain recovered, against the recorded
  random-point arms of the point-budget study on the same draws.
- **Before any claim:** read Sawade et al., OASIS and Poms et al. in full.

## 3. New papers the equal-label paper must answer (found 27 Nov; not yet read)

- **TAG**, arXiv 2610.14651: SAM 3 calibrated with image-level labels. A cheaper label type than our tiles; Related Work
  should cite it once read.
- **"Parameter-Efficient Adaptation of SAM3 for Remote Sensing Segmentation Beyond Single-Domain Prompting"** (LoRA on
  iSAID, LoveDA, WHU-CD): seen as a paperswithcode listing only; an exact-title search found no arXiv record. Not
  cited until the paper itself is found and read.
- **ConceptSeg**, Frontiers in Earth Science 2026 (doi 10.3389/feart.2026.1922826): a decoder trained on a frozen SAM
  3-style backbone with 285,100 patches from seven benchmarks (summary only).
- **ActiveSAM**, arXiv 2606.16996: training-free OVSS with frozen SAM 3 (summary only).

## 4. Recommendation

1. Do not write "first" or "novel method" anywhere yet.
2. Let the queued runs (region, pixels, scope, negatives) finish; they test the two weak points of the paper's claim
   (labels from one region; classes nobody labelled). If negatives remove the unlabelled-class loss, that is the
   paper's most useful new recommendation.
3. If the user wants a method line, pre-register candidate A (CPU only, ~hours) after reading its three prior papers.

## 5. Deeper round (27 Nov, afternoon): starting from what is special about SAM 3

The user asked again for a method nobody has done. Earlier candidates came from the generic menu (tags, verification,
remedies for forgetting, active learning) and each had a literature. This round starts from SAM 3's structure: one
query per class word, decoded independently, with competition only at the final argmax; a concept vocabulary of
millions of noun phrases; and our own measured facts.

| | candidate | searches | closest work found (how read) | own closed results that predict failure | verdict |
|---|---|---|---|---|---|
| X | concept-mask labelling: label (tile, class) pairs, many tiles one class at a time, for fine-tuning | 1 | Goswami et al., WACV 2025 (yes/no image-class queries); multi-class label query, NeurIPS 2023 (search summaries) | none direct; needs an annotation-time model we do not have | close prior work; measurement more than method |
| Y | per-class inference view (scale / context window) chosen with labels | 1 | none found; SegEarth-OV's larger input for `building` is one fixed choice | **MapCtx** (closed 6 Nov): a within-dataset arbiter with class identity gave +2.17 of a +4.58 room on Potsdam; per-pixel view arbitration closed | covered by our own closed work |
| Z | synonym sets per class chosen with labels | 1 | Heo & Park's name ensemble (max over names); synonym prompting (BMVC 2025 workshop) | VOCAB_CALIBRATION (26 Sep): words on top of both levers +0.25 on LoveDA | taken / closed |
| **C** | **dense concept-bottleneck decoding**: each legend class is a sparse, signed, weighted combination of the score maps of a broad bank of SAM 3 concept queries (not synonyms only: "greenhouse", "parking lot", "shadow", "paddy field"...), fitted on the n labelled tiles; SAM 3's weights are not touched | 5 | ActiveSAM (arXiv 2606.16996; HTML read in part by a fetch agent): nearest-signature decoding over the *vocabulary's own* class scores, signatures from unlabelled COCO, no labels, no extra concepts. Open-V (arXiv 2606.09474; read in part): bare class names, CLIP prototype rerank. Concept-bottleneck models (LaBo, LF-CBM, SALF-CBM, DCBM) are image classification. SAM3-LoRA (arXiv 2609.00469) fine-tunes. **No dense, label-fitted combination over a concept bank found.** | Stage 0 C1 (a probe on the legend's own scores adds +0.51 on LoveDA); VOCAB_CALIBRATION (+0.25); G3 (even thresholds and scales from one LoveDA region lose elsewhere, so "definitions transfer" is predicted to fail) | **the only clean literature gap this round; its accuracy is predicted to be small by two closed results** |

What would be different for C (the rule requires naming it): the closed results used only the legend's own words or
their synonyms; C adds channels the legend does not contain. Whether SAM 3's scores for non-legend concepts carry
information the legend's scores lack is the open question, and only a broad-bank cache answers it.

What C could claim if it works (none of it measured): adaptation with no weight change, so classes nobody labelled are
untouched; a legend can be changed or extended by refitting weights on cached concept maps, with no new SAM 3 pass;
the fitted weights are readable ("agricultural = +farmland +greenhouse −lawn"). It would not be expected to beat the
fine-tuned and fused model on labelled classes.

Staged test (each stage pre-registered; stop at the first failed gate):
1. **Peeking ceiling, GPU ~2-3 h after the current queue:** cache ~150 concept phrases (fixed before the run, from
   the five legends' definitions and SAM 3-style noun phrases) on LoveDA and Potsdam, draw 0, 200 calibration + 300
   evaluation tiles, stride 8 (disk: ~3-4 GB; the disk has 17 GB free). Fit the per-class combination on the
   *evaluation* tiles. Bar: ceiling − tuned (P_C) ≥ +3.0 on both, and ≥ +1.5 over the same fit restricted to the
   legend's own words. Below that, C is closed.
2. Only if 1 passes: honest fit on n = 5 / 25 / 200 labelled tiles, three draws, against P_C, the gated frozen fused
   model and FT, plus the never-labelled unit and a re-legend test.

Region result (`predict_sam3ft_region.md`) is due today; it decides whether fine-tuning carries across regions and
bears on C's transfer claim.

## 6. Cross-check of candidate C (27 Nov, evening): it is NOT new as first stated

The user asked whether C is novel and solid. Four more searches and three papers read in part (HTML, verbatim where
noted in `prereg/predict_concept_bank.md` §2) change the verdict:

- **ConceptBank** (Pei et al., arXiv 2602.06333, preprint, Feb 2026): frozen SAM 3. LLM-written synonyms and attribute
  variants per class are ranked by Dice against the target training split's masks, and the best are fused as text
  embeddings with softmax weights. It reports remote-sensing results on LoveDA, Potsdam, Vaihingen and iSAID. So
  "label-weighted concept combinations on frozen SAM 3" is **taken**. Their LLM is told not to add new visual
  concepts; their weights are non-negative; they use the full training split, not a few tiles; and they report nothing
  on never-labelled classes.
- **CoCo-SAM3** (arXiv 2604.19648): training-free; synonyms plus a semantic prior; "without introducing any new visual
  categories".
- **PCM / UNVEIL** (arXiv 2611.25747, 19 Nov 2026): SAM 3 concept maps for shadow, mirror and so on, with trained
  presence modules; it does not combine maps into classes.

**What could still be ours** (narrow, and only if measured):
1. The information comes from concepts that are *not* names of the class, combined on score maps.
2. At a few-label budget.
3. As a way to adapt without the never-labelled-class loss of fine-tuning.

**A design flaw found by the self-test:** "signed weights" cannot be a claim. In a multinomial argmax a negative weight
equals positive weights on the rivals.

**Decision:**
- Stage 1 (the peeking ceiling) is pre-registered (`prereg/predict_concept_bank.md`, K1 ≥ +3.0 over honest P_C and
  K2 ≥ +1.5 over the legend-only probe, both datasets).
- It is queued after the negatives run (`scripts/run_concept_bank.sh`, about 3 GPU-hours).
- ConceptBank must be read in full and cited in the equal-label paper's related work whatever the result. It is a
  label-using frozen-SAM 3 method on our benchmarks: a missing comparison today.
