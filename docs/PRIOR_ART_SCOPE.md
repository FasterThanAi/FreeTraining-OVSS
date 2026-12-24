# Prior art for keeping never-labelled classes after few-label fine-tuning (full texts read 25 Nov 2026)

Read for `docs/NOVELTY_PROPOSAL.md` (user's go-ahead 25 Nov: "read the full ZiRa and DitHub papers, then pre-register
phase 0"). Full texts from arXiv (PDF to text). What each paper does, then what it means for our claims.

## ZiRa: Deng et al., "Zero-shot Generalizable Incremental Learning for Vision-Language Object Detection", NeurIPS 2024, arXiv 2403.01680 (v3)

- Task (IVLOD): adapt Grounding DINO (and OV-DINO) to the 13 ODinW datasets one after another, while keeping its
  zero-shot ability, measured as zero-shot AP on COCO ("ZCOCO"), a different dataset from the adapted ones.
- Method: a parallel "reparameterizable dual branch" (RDB: a high- and a low-learning-rate branch, the high one merged
  into the low one after each task) on the language side (next to a linear layer) and the vision side (next to a
  conv layer); the original model is frozen. The "zero-interference loss" is the L1 norm of the RDB's output (and of
  the high-rate branch's output), times a weight λ (appendix Tab. 6: the λ = 0.10 row equals their main result;
  λ = 0.05 gives the best harmonic mean).
- They report hAP, the harmonic mean of ZCOCO and the downstream average (Tab. 3).
- Few-shot results (1, 5, 10 shots) are in Tab. 1: e.g. 10 shots, ZCOCO 45.70 vs 47.37 for the original model.
- **What it is not:** no routing by class name; the preserved ability is zero-shot on another dataset, not
  never-labelled classes inside the adapted images; no semantic segmentation; the penalty acts on an added branch's
  output norm everywhere, not on class scores of unlabelled pixels.

## DitHub: Cappellino et al., "DitHub: A Modular Framework for Incremental Open-Vocabulary Object Detection", NeurIPS 2025, arXiv 2503.09271 (v4)

- Same benchmark as ZiRa (ODinW-13 + ZCOCO), plus ODinW-O (classes that recur across tasks). Grounding DINO; LoRA on
  the encoder only (appendix A.1).
- Method: one LoRA A matrix per class ("class-specific expert modules"), one shared B matrix; a class-agnostic warmup
  phase, then per-class specialisation (for each image one present class is picked at random and its A is trained);
  a class seen again is fetched and merged (Eq. 3).
- **Inference (Sec. 4.3): modules are chosen by the class names in the query.** "For requests targeting individual
  classes ... the corresponding expert module can be directly selected"; for a prompt with several classes "we
  retrieve the corresponding class-specific modules from the library and merge them by computing an average of their
  weights" and run one forward pass. The introduction says selective activation keeps "the backbone's zero-shot and
  Open-Vocabulary capabilities". The paper does not say which modules are active for COCO classes that have no module
  (the ZCOCO protocol, appendix C.1, gives no module rule).
- They also show "class unlearning" by subtracting a class module (Fig. 8, appendix D.2).
- **Consequence:** adaptation selected by the query word, with the base model left for words that have no module, is
  DitHub's design (in detection, with averaging for multi-class prompts). Our "scope" (labelled words use the
  fine-tuned weights, other words the published ones) is the two-module special case. **Scope is not new.**

## FC-CLIP: Yu et al., "Convolutions Die Hard: Open-Vocabulary Segmentation with Single Frozen Convolutional CLIP", NeurIPS 2023, arXiv 2308.02487 (read for the ensemble only: Sec. 3 Eq. 7, Sec. 4.1, appendix Tab. 8)

- Open-vocabulary segmentation: an in-vocabulary classifier (trained on COCO) and an out-of-vocabulary classifier
  (mask pooling on the frozen CLIP backbone) are combined by a geometric ensemble with one weight for classes seen in
  training (α) and another for the rest (β), "following prior works [31, 29, 46, 89]"; defaults α = 0.4, β = 0.8.
- Tab. 8 includes the extreme (α = 0, β = 1): trained classifier for seen classes, frozen one for unseen classes
  (25.3 PQ on ADE20K, vs 26.8 at their defaults).
- **Consequence:** in open-vocabulary segmentation, a class-dependent mix of the trained and the frozen model, set by
  whether the class was in the training labels, is standard. Scope is its (α = 0, β = 1) case. The prior works
  FC-CLIP cites for this ensemble ([31, 29, 46, 89]) were not read; they are not cited by us.

## WiSE-FT: Wortsman et al., "Robust fine-tuning of zero-shot models", CVPR 2022, arXiv 2109.01903 (v3; main text read, appendices not)

- Fine-tune the zero-shot model, then interpolate weights: θ_α = (1 − α) θ_zero-shot + α θ_fine-tuned (Eq. 1).
- "α = 0.5 yields close to optimal performance across a range of experiments. Hence, we recommend α = 0.5 when no
  domain knowledge is available" (Sec. 4).
- Their target is robustness to distribution shift for the same classes (ImageNet variants, WILDS, ...), not classes
  absent from the fine-tuning labels. Also tested with little fine-tuning data (appendix C.5, not read).
- **Use here:** the standard way to keep a zero-shot model's behaviour after fine-tuning; a baseline arm at α = 0.5,
  fixed in advance, as they recommend.

## Calibrated stacking: Chao, Changpinyo, Gong and Sha, "An Empirical Study and Analysis of Generalized Zero-Shot Learning for Object Recognition in the Wild", ECCV 2016, arXiv 1605.04253 (v2)

- In generalized zero-shot learning, seen classes' scores dominate, so unseen-class images are labelled as seen
  classes. Rule (Eq. 2): ŷ = argmax_c f_c(x) − γ·1[c ∈ seen]. Varying γ traces the seen–unseen accuracy curve (AUSUC).
- For a single γ they suggest an F-score balancing seen and unseen accuracy, or "a prior probability of whether any
  instance is seen or unseen" (footnote, appendix).
- They also describe two-stage novelty detection (Socher et al.): first decide seen vs unseen with a novelty score,
  then classify within that group (Eq. 3); calibrated stacking is a special case of it for single-label prediction.
- **Use here:** a shift of the labelled classes' log scores before the argmax, (i) with γ fixed label-free by matching
  the share of pixels the published model gives to never-labelled classes (their "prior" suggestion), (ii) with γ
  chosen with the never-labelled labels (a peeking bound). Our deferral arm (keep the published decision wherever it is
  a never-labelled class) is a two-stage rule of the Socher type with the published model as the detector.

## Harmonic mean: Xian, Schiele and Akata, "Zero-Shot Learning — The Good, the Bad and the Ugly", CVPR 2017, arXiv 1703.04394 (v1; Sec. 4 read)

- Generalized zero-shot evaluation reports H = 2 · acc_seen · acc_unseen / (acc_seen + acc_unseen) (Eq. 16), "because
  in arithmetic mean if the seen class accuracy is much higher, it effects the overall results significantly".
- **Use here:** H of labelled-class mIoU and never-labelled-class mIoU, as the single trade-off number (ZiRa's hAP and
  DitHub's λ sensitivity use the same harmonic mean).

## What this leaves for us (25 Nov)

- **Not new:** scope (DitHub's per-class modules; FC-CLIP's α = 0, β = 1); weight interpolation (WiSE-FT); a shift of
  the labelled classes' scores (calibrated stacking); the harmonic mean.
- **Not found in what we read:** (1) a measurement, on dense remote-sensing segmentation with SAM 3, of what few-label
  fine-tuning does to never-labelled classes inside the same images, split into its routes (the class's own score
  drift vs labelled classes taking its pixels at the argmax), with these remedies compared at equal labels;
  (2) a training-time constraint on the labelled classes' scores over the pixels nobody labelled (the "anchor"). The
  anchor is related to distillation from the old model in class-incremental segmentation (MiB, PLOP) and to LwF.
  **Read 3 Dec (`docs/PRIOR_ART_CONTINUAL.md`): the anchor is an LwF-type distillation restricted to never-labelled
  pixels and labelled words; not new. The diagnosis itself is Yan (arXiv 2611.11926) Sec. 4.2.**
- So the method claim, if any, can only be the anchor, and only if it beats the best of the known remedies. Phase 0
  (`prereg/predict_sam3ft_scope.md`) measures whether there is room for it before it is built.
