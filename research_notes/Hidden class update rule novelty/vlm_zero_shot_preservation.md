# Fine-tuning VLM / open-vocabulary models while preserving unseen-class performance: prior art for "Direction A" (hidden-class episodes + learned update controller)

Scope note. Direction A has four parts:
- (a) episodic split of the LABELLED classes into update and hidden sets;
- (b) a small adapter step on update-set labels only;
- (c) measuring the damage to hidden classes (IoU and pixel competition);
- (d) a learned update controller (per-block magnitudes or gradient components) that avoids harmful updates.
One adapted model is deployed, for dense concept-promptable segmentation (SAM 3).

Reading depth is marked per paper:
- [method read]: the method section was read in full text (arXiv HTML or PDF).
- [abstract only]: only the arXiv abstract was read (arXiv API, 17 Dec 2026).

Tool budget limited full-text reads to OGEN, ProMetaR, MetaPrompt and "Learning to Learn Better Visual Prompts".

## Q1. OGEN (Zang et al., ICLR 2024): how does it use unknown classes, and does it simulate held-out classes?

### Takeaway
OGEN does not run class-held-out episodes, and it does not learn an update rule. It synthesizes image features for unknown classes from their class names, using a lightweight cross-attention generator that extrapolates from the k nearest known classes. The prompts are trained to discriminate known features against these synthesized "unknown" features. An EMA-of-past-checkpoints teacher (adaptive self-distillation) regularizes training. The generator is trained on a "known"/"unknown" class split of the downstream training set, so it does hold some training classes out as pseudo-unknown. The paper does not spell out how that split is drawn.

### Cited Findings
- Authors: Yuhang Zang, Hanlin Goh, Josh Susskind, Chen Huang. ICLR 2024, arXiv 2401.15914 [method read]. — [arXiv abs](https://arxiv.org/abs/2401.15914)
- Generator.
  - It generates "image features just given the name of an unknown class", using CLIP's aligned spaces.
  - It is "implemented by a lightweight attention module, with an 'extrapolating bias' on the unknown classes": one MHCA layer and one LN.
  - The query is the unknown class's text feature. Keys and values are the text features and one random image feature of each of the K most similar known classes (kNN by text cosine).
  - Default is "extrapolating jointly", which beats "per class" in its Table 4.
  — [OGEN HTML](https://arxiv.org/html/2401.15914v2)
- Use of the synthesized features. They "regularize prompt learning and perform joint discrimination of C_b known and C_n unknown class features": a softmax over the known plus unknown class text embeddings (Eq. 4/6). — [OGEN HTML](https://arxiv.org/html/2401.15914v2)
- Hold-out. "We train our class-conditional feature generator using the 'known' and 'unknown' class splits from the training set of downstream tasks." Also: "our feature generator synthesizes the same amount of OOD features as the 'unknown' class splits of the training set". The Fig. 3 caption says the generator "is not trained on the unknown classes" shown at test. — [OGEN HTML](https://arxiv.org/html/2401.15914v2)
- Adaptive self-distillation.
  - The teacher is a moving average of recent checkpoints over a window that grows on a cosine schedule (m from 2 to 9).
  - An MSE consistency loss is applied on the final prediction probabilities.
  - The CLIP encoders stay frozen; only prompts and the generator train.
  — [OGEN HTML](https://arxiv.org/html/2401.15914v2)
- Evaluation is base-to-new within a dataset (base / new / H) and cross-dataset. It reports no OOD-detection benchmark (listed as future work). — [OGEN HTML](https://arxiv.org/html/2401.15914v2)
- OGEN has no per-layer or per-block update control. — [OGEN HTML](https://arxiv.org/html/2401.15914v2)

### Inferences
- Closeness to Direction A: medium on (a), none on (c) and (d).
  - OGEN shares the idea of using training classes as stand-ins for the unknown.
  - It turns that into feature synthesis plus a joint softmax (a data-side remedy), not a measured-damage signal that controls the update.
- Its mechanism needs a single softmax over known and unknown classes. SAM 3 scores each class word independently (sigmoid per concept, then threshold and argmax), so the "joint discrimination" loss would need adapting.
- Pixel-level competition between hidden and update classes is absent: it is image classification.

### Gaps
- The exact protocol for the known/unknown split inside the training set (random per episode, or fixed; what proportion) is not stated in the text I read; Appendix A was not read. Treat "OGEN holds out training classes" as likely but under-specified.

## Q2. CoOp/CoCoOp base-to-novel line and its successors: does any method hold out base classes episodically to learn a prompt or update that generalizes to novel classes?

### Takeaway
Yes. This is the closest prior art to part (a), and to part (d) in one case.

Three image-classification prompt-learning papers split the labelled base classes into disjoint support/query (meta-train/meta-validation) sets within training, to simulate novel classes:
- MetaPrompt (Zhao et al.);
- ProMetaR (Park et al., CVPR 2024);
- LoL, "Learning to Learn Better Visual Prompts" (Wang et al., AAAI 2024).

ProMetaR also meta-learns a gradient-modulation network: an MLP gating the regularizer's gradient, which is a learned update controller. Its outer loss is measured on the held-out classes.

The regularized successors do not use held-out-class episodes:
- KgCoOp, ProGrad, PromptSRC, CoPrompt: anchor to the frozen or hand-crafted prompt;
- DePT: channel decoupling;
- MaPLe: architecture.

### Cited Findings
**ProMetaR**, "Prompt Learning via Meta-Regularization", Park, Ko, Kim, CVPR 2024, arXiv 2404.00851 [method read].
- Episode construction: "Motivated by the episodic training scheme, we divide the batch into the training and validation set based on the class of the sample." — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- Order of steps: "To maintain the in-domain performance, we first update the parameters with the conventional gradient descent. Then, we update the parameters with the meta-learning." — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- What is meta-learned: the soft prompts Θ and a gradient modulation function M^φ (an MLP over the loss gradient and the regularizer gradient, sigmoid-gated). The inner step is Θ̂ = Θ − α(g + M^φ(g_reg; g)). Θ and φ are updated on the (augmented) validation set. — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- The regularizer anchors to the original model: an L1 penalty between prompted and original embeddings. The paper frames this as balancing "task-specific knowledge by tuned prompts and task-agnostic general knowledge". — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- Task augmentation (manifold mixup of validation features and labels) counters meta-overfitting. The paper calls the setting "single-task meta-learning". — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- Results.
  - The supplement ablation reports base 84.39 / new 76.93 / H 80.49 on the 11-dataset average with manifold mixup, against H 79.40 without task augmentation. — [CVPR 2024 supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Park_Prompt_Learning_via_CVPR_2024_supplemental.pdf)
  - New-class 76.93 is also in the main Table 1. — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1)
- Encoders are frozen; IVLP (vision and text prompts) is the base method. Code: github.com/mlvlab/ProMetaR. — [ProMetaR HTML](https://arxiv.org/html/2404.00851v1); [code](https://github.com/mlvlab/ProMetaR)

**MetaPrompt**, "Learning Domain Invariant Prompt for Vision-Language Models", Zhao, Wang, Jiang, Shen, Song, Li, Miao; arXiv 2212.04196 [method read].
- Episodes are built across domains for domain generalization.
- "for base-to-new generalization, there is no explicit definition of which domain each sample belongs to. Hence, we randomly split the query and support set based on the class label of each sample."
- An alternated update (conventional step, then episodic step) keeps in-domain accuracy.
- Gradients on meta-test subtasks regularize the prompt "after every conventional update".
- It claims to be the first to incorporate episodic training in prompt tuning.
— [MetaPrompt PDF](https://arxiv.org/pdf/2212.04196v2)

**LoL**, "Learning to Learn Better Visual Prompts", Fengxiang Wang, Wanrong Huang, Shaowu Yang, Fan Qi, Long Lan, AAAI 2024 [method read: introduction and method from a text copy of the paper].
- It first runs CoOp on the base classes.
- It then fine-tunes "in the way of meta-learning, the training manner of dividing the base classes into many different subclasses", in N-way K-shot episodes sampled from base-class training data, and tests on new classes.
— [AAAI 2024 text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/AAAI/2024/learning_to_learn_better_visual_prompts__c13c12ca.txt)

**GRAM**, "Gradient-Regulated Meta-Prompt Learning", Li et al., ICCV 2023, arXiv 2303.06571 [abstract only].
- It jointly meta-learns a soft-prompt initialization and "a lightweight gradient regulating function for strong cross-domain generalizability".
- The abstract does not say the meta-tasks are held-out classes (I recall they come from unlabelled image-text data; unverified).
— [arXiv](https://arxiv.org/abs/2303.06571)

**Regularized successors without episodes** [abstract only]:
- KgCoOp (CVPR 2023) minimizes the discrepancy between learned-prompt and hand-crafted-prompt text embeddings. — [arXiv 2303.13283](https://arxiv.org/abs/2303.13283)
- ProGrad (ICCV 2023) "only updates the prompt whose gradient is aligned" to the zero-shot (hand-prompt) KL gradient. This is a fixed, hand-designed gradient-component filter, not learned. — [arXiv 2205.14865](https://arxiv.org/abs/2205.14865)
- PromptSRC (ICCV 2023): mutual agreement with the frozen model, a self-ensemble over the trajectory, and textual diversity. — [arXiv 2307.06948](https://arxiv.org/abs/2307.06948)
- CoPrompt (ICLR 2024): a consistency constraint between trainable and pre-trained model predictions, plus perturbed inputs and adapters. — [arXiv 2306.01195](https://arxiv.org/abs/2306.01195)
- DePT: the base-new trade-off "stems from a channel bias issue"; it decouples base-specific knowledge into an isolated feature space. — [arXiv 2309.07439](https://arxiv.org/abs/2309.07439)
- MaPLe (CVPR 2023): coupled vision and language prompts. — [arXiv 2210.03117](https://arxiv.org/abs/2210.03117)

**Meta-Adapter** (Cheng et al., NeurIPS 2023) [abstract only]: a residual adapter that refines CLIP features from few-shot samples "in an online manner" and "generalize[s] to unseen data or tasks without additional fine-tuning". The abstract does not detail its episode design. — [arXiv 2311.03774](https://arxiv.org/abs/2311.03774)

### Inferences
- Part (a) is not new in itself. MetaPrompt, ProMetaR and LoL split base classes by label into support/query to simulate novel classes during prompt tuning. ProMetaR's within-batch class split, with a conventional step followed by a meta step, is structurally very close to "update-set step, then evaluate on hidden set".
- Part (d) is partly anticipated.
  - ProMetaR meta-learns a gradient modulator, with its outer loss on held-out-class data. Its modulator only scales the regularizer gradient, not per-block update magnitudes.
  - GRAM meta-learns a gradient-regulating function (abstract only).
  - ProGrad is a non-learned gradient-component filter tied to zero-shot knowledge.
- What these do not cover (candidate novelty):
  1. Dense segmentation with per-class independent concept scores (SAM 3). All three are image-level softmax classification on CLIP.
  2. A damage signal defined as hidden-class IoU plus inter-class pixel competition (which pixels the updated classes steal from hidden ones). They use cross-entropy or accuracy on held-out-class samples.
  3. Applying this to LoRA on a large mask decoder or encoder rather than soft prompts.
  4. The deployment target: classes never labelled at deployment within the same legend, in a few-tile remote-sensing setting.
  5. A per-block, layer-wise controller over adapter updates. None of these papers learns block-wise magnitudes.
- Any novelty claim must say "in dense open-vocabulary segmentation" and must cite ProMetaR, MetaPrompt and LoL as the episodic held-out-base-class precedents.

### Gaps
- MetaPrompt's journal venue: I believe it is IEEE TIP (2024), but the arXiv page and PDF I read show no venue. It is unverified here.
- GRAM's meta-task construction and Meta-Adapter's training split were not read in full.
- I found no paper titled exactly "Learning to prompt with simulated novel classes". The concept is covered by the three papers above.

## Q3. WiSE-FT, FLYP, LP-FT, CLIPood, ZSCL, MoE-Adapters, ZiRa, DitHub, SPU: how do they preserve zero-shot ability, and do any use held-out-class episodes?

### Takeaway
None of these uses held-out-class episodes or learns an update controller from simulated-unseen damage. Each preserves zero-shot ability by one of these means:
- weight-space ensembling (WiSE-FT; CLIPood's Beta moving average);
- matching the pre-training objective (FLYP);
- protecting features by training order (LP-FT);
- distilling on reference data, plus parameter-space regularization (ZSCL);
- routing between adapter and frozen model (MoE-Adapters, DitHub's modular library);
- a zero-interference loss with reparameterization (ZiRa);
- sparse, localized parameter updates (SPU).

### Cited Findings
All entries below are [abstract only].
- WiSE-FT (CVPR 2022) ensembles the weights of the zero-shot and fine-tuned models. It gives +4 to 6 pp under distribution shift while raising ImageNet accuracy by 1.6 pp. — [arXiv 2109.01903](https://arxiv.org/abs/2109.01903)
- LP-FT, "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution" (ICLR 2022 oral). Fine-tuning gives on average "2% higher accuracy ID but 7% lower accuracy OOD than linear probing" on 10 shift datasets. The remedy is linear probing, then fine-tuning. — [arXiv 2202.10054](https://arxiv.org/abs/2202.10054)
- FLYP: "cast downstream class labels as text prompts and continue optimizing the contrastive loss" (contrastive fine-tuning). — [arXiv 2212.00638](https://arxiv.org/abs/2212.00638)
- CLIPood (ICML 2023) targets "both domain shifts and open classes" with a margin metric softmax that uses class-adaptive margins from text relations, plus a Beta moving average temporal ensemble of the zero-shot and fine-tuned models. — [arXiv 2302.00864](https://arxiv.org/abs/2302.00864)
- ZSCL (ICCV 2023) prevents zero-shot degradation in continual CLIP learning in feature space (distillation on a reference dataset between the current and initial models) and in parameter space. — [arXiv 2303.06628](https://arxiv.org/abs/2303.06628)
- MoE-Adapters (CVPR 2024) adds MoE adapters per task. A Distribution Discriminative Auto-Selector "routes in-distribution and out-of-distribution inputs to the MoE Adapter and the original CLIP". — [arXiv 2403.11549](https://arxiv.org/abs/2403.11549)
- ZiRa (NeurIPS 2024) handles incremental vision-language object detection while preserving zero-shot generalization, via a "Zero-interference Loss and reparameterization". — [arXiv 2403.01680](https://arxiv.org/abs/2403.01680)
- DitHub (NeurIPS 2025) maintains a library of adaptation modules (branches fetched and merged) for incremental open-vocabulary detection. It introduces ODinW-O for class reappearance. — [arXiv 2503.09271](https://arxiv.org/abs/2503.09271)
- SPU, "Overcoming Generic Knowledge Loss with Selective Parameter Update": "localizes the updates to a sparse set of parameters relevant to the task", reporting up to 7% new-task gain with a 0.9% drop in pre-training knowledge. — [arXiv 2308.12462](https://arxiv.org/abs/2308.12462)
- La-MAML (NeurIPS 2020; context, just outside the date range) meta-learns per-parameter learning rates to reduce interference in continual learning. This is the closest general precedent for a learned update-magnitude controller. — [arXiv 2007.13904](https://arxiv.org/abs/2007.13904)

### Inferences
- These are the natural baselines and controls for Direction A, each sharing a different part of it:
  - WiSE-FT, the anchor/distillation family (ZSCL, LwF-type) and scope/routing (MoE-Adapters, DitHub) are already in the repo's comparison set;
  - SPU's "update only a sparse relevant set" is the hand-designed counterpart of a learned per-block magnitude controller;
  - La-MAML is the meta-learned counterpart in continual learning, protecting old tasks rather than never-labelled classes.
- Their protection target is generic pre-training knowledge, measured on other datasets or tasks. Direction A targets specific never-labelled classes inside the same legend and image, where pixel competition is the failure mechanism. That target differs.

### Gaps
- Full method sections of ZiRa, SPU and DitHub were not read in this pass. The repo's `docs/PRIOR_ART_SCOPE.md` records full-text reads of DitHub and others (25 Nov).
- I did not verify whether any of these papers report a held-out-class ablation in an appendix.

## Q4. Open-vocabulary / zero-shot segmentation and detection trained with pseudo-unseen or simulated-novel classes

### Takeaway
I found no zero-shot or open-vocabulary segmentation paper that holds out seen classes episodically to learn an update rule. The segmentation line protects unseen classes in other ways:
- generative feature synthesis for unseen classes from seen-class-trained generators (ZS3Net, 2019, pre-range);
- self-training with unseen pseudo-labels;
- decoupled class-agnostic grouping (ZegFormer; Xu et al.'s two-stage baseline);
- restricting what is tuned on CLIP to avoid overfitting seen classes (ZegCLIP).

### Cited Findings
- ZegFormer (CVPR 2022) decouples zero-shot segmentation into class-agnostic grouping and segment-level zero-shot classification with a VLM. [abstract only] — [arXiv 2112.07910](https://arxiv.org/abs/2112.07910)
- "A Simple Baseline for Open-Vocabulary Semantic Segmentation" (Xu et al.): a two-stage pipeline with generalizable mask proposals, then CLIP classification of the masked regions. [abstract only] — [arXiv 2112.14757](https://arxiv.org/abs/2112.14757)
- ZegCLIP: a one-stage CLIP extension that "could heavily overfit the seen classes and fail to generalize to unseen classes", addressed with three designs. [abstract only] — [arXiv 2212.03588](https://arxiv.org/abs/2212.03588)
- ZS3Net (NeurIPS 2019; pre-range): a generator trained on seen classes synthesizes unseen-class features, with a later self-training extension. Seen via search snippet and NeurIPS listing only, not read. — [NeurIPS 2019 poster](https://nips.cc/virtual/2019/poster/13285); [arXiv 1906.00817](https://arxiv.org/abs/1906.00817v1)
- DetPro (CVPR 2022) learns continuous prompts for open-vocabulary detection, trained on base classes to detect new classes. The abstract mentions no held-out-base episodes. [abstract only] — [arXiv 2203.14940](https://arxiv.org/abs/2203.14940)
- A web search for zero-shot segmentation with pseudo-unseen splits and meta-learning returned only generative and self-training works, no class-split episodic scheme. — [search results incl. arXiv 2104.11692](https://arxiv.org/pdf/2104.11692)

### Inferences
- In dense open-vocabulary segmentation, "simulate unseen with held-out seen classes, measure the damage, learn how to update" appears unoccupied in the papers searched. This is the most defensible novelty location for Direction A.
- It is closed only with respect to the searches done here.
- Generative approaches (ZS3Net-style, OGEN) are the alternative "use the unseen during training" family. They synthesize unseen data rather than measuring damage to held-out real classes.

### Gaps
- Not searched, owing to the tool budget: open-vocabulary detection with meta-learning or pseudo-novel episodes (e.g., any work training on base-class subsets as pseudo-novel for detection), and generalized zero-shot segmentation with episodic or meta training (e.g., 2020-2023 GZS3 papers). A targeted Semantic Scholar pass on "pseudo-novel" + "open-vocabulary detection" and on "episodic" + "zero-shot segmentation" is still owed before any "first" claim.
- 2025-2026 open-vocabulary segmentation fine-tuning papers on SAM 3 specifically were not searched here (the repo has `docs/PRIOR_ART_*` files that may cover them).

## Q5. Few-shot segmentation meta-learning (PANet, HSNet): differences in goal

### Takeaway
Episodic few-shot segmentation trains a class-agnostic support-query matcher over many sampled class episodes so that it transfers to novel classes given support masks at test. Direction A instead wants one adapted model that keeps performance on classes with no labels or support at deployment, while improving labelled classes. The episodes serve a different purpose: learning to segment from support, versus learning how to update without harming the unlabelled.

### Cited Findings
- HSNet (ICCV 2021): "learning to segment a target object from a query image using only a few annotated support images of the target class". It uses multi-level 4D hypercorrelations, and is evaluated on PASCAL-5i, COCO-20i and FSS-1000 (fold-wise disjoint class splits). [abstract only] — [arXiv 2104.01538](https://arxiv.org/abs/2104.01538)
- PANet (ICCV 2019) is pre-range and was not read; it is cited only as the canonical prototype-alignment episodic baseline.

### Inferences
- Few-shot segmentation shares the class-disjoint split (PASCAL-5i folds) and episodic sampling with Direction A's part (a), but:
  - the hidden classes in Direction A get no support at deployment;
  - the model is not a matcher;
  - the learned object is an update policy, not a metric.
- The useful lineage to cite is "meta-learning with class-disjoint episodes", alongside MAML-type learned optimizers (La-MAML, GRAM, ProMetaR's modulator).

### Gaps
- PANet was not read; generalized few-shot segmentation, where base classes must be kept while novel ones are added (the closest framing to protecting unlabelled classes), was not searched.

---

### Overall closeness summary (for the report writer)

| work | (a) held-out labelled classes as pseudo-unseen | (b/c) damage measured on hidden set | (d) learned update controller | dense / seg | closeness |
|---|---|---|---|---|---|
| ProMetaR (CVPR'24) | yes, within-batch class split | yes, validation CE on held-out classes (outer loop) | yes, MLP gradient modulator (on the regularizer gradient only) | no (classification) | **highest** |
| MetaPrompt (arXiv 2212.04196) | yes, random class-label split for base-to-new | yes, meta-test gradients regularize the prompt | no (fixed regularization step) | no | high |
| LoL (AAAI'24) | yes, N-way K-shot over base-class subsets | implicit (episode loss) | no | no | medium-high |
| OGEN (ICLR'24) | partly, known/unknown split used to train the generator; protocol under-specified | no; synthesized unknown features in a joint softmax | no (EMA self-distillation) | no | medium |
| GRAM (ICCV'23) | not stated (abstract) | — | yes, gradient-regulating function | no | medium (abstract only) |
| ProGrad / KgCoOp / PromptSRC / CoPrompt / DePT | no | no | ProGrad: hand-designed gradient filter | no | low |
| WiSE-FT, LP-FT, FLYP, CLIPood, ZSCL, MoE-Adapters, ZiRa, DitHub, SPU | no | no | SPU: hand-chosen sparse updates | ZiRa/DitHub: detection | low (baselines) |
| ZegFormer / ZegCLIP / ZS3Net | no (ZS3Net: generative) | no | no | yes | low |

What remains new for Direction A, against what was read:
- the held-out-class meta-step applied to dense, per-concept-scored segmentation (SAM 3 LoRA);
- a damage signal built from hidden-class IoU and pixel stealing by updated classes, rather than held-out cross-entropy;
- a per-block or per-gradient-component controller over LoRA updates, rather than a scalar modulation of a regularizer;
- the target of classes never labelled at deployment within the same legend.

The episodic held-out-base-class idea itself, and a meta-learned gradient modulator, are prior art (ProMetaR, MetaPrompt, LoL, GRAM) and must be cited.
