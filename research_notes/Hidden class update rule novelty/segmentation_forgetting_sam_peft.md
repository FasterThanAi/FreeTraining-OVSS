# Forgetting of unlabelled / background classes and PEFT of SAM-family models: prior art for "Direction A" (episodic hidden-class update controller)

Searched 17 Dec 2026. Reading level is given for every paper. "Repo read" means the full text (sections stated) was
read earlier in this project and recorded in `docs/PRIOR_ART_CONTINUAL.md` (3 Dec 2026), `docs/PRIOR_ART_SCOPE.md`
(25 Nov 2026) or `docs/PRIOR_ART_LORA.md` (4-6 Dec 2026). I used those records and did not re-read the papers.
"Abstract-only" means only the arXiv/proceedings abstract page or a search snippet was seen.

Direction A, in brief: LoRA-adapt SAM 3 on a few labelled RS tiles. In each episode, split the LABELLED classes into an
update set U and a hidden set H. Take a small adapter step with U's labels only, then measure the damage to H (IoU, and
which class now wins H's pixels). Train a light controller (per-block step sizes or gradient components) to avoid
harmful steps, and deploy one adapted model. The aim is to protect classes that are never labelled at deployment.

---

## Q1. Incremental segmentation and background shift (MiB, PLOP, SDR, RCIL, SSUL, MicroSeg, CoMFormer, OV continual seg, Yan). Does any work simulate hidden classes from labelled ones to learn how to update?

### Takeaway
The class-incremental segmentation (CISS) literature defines the problem: unlabelled classes sit in the background
and get absorbed. Its remedies are all hand-designed: unbiased/marginal losses, distillation, pseudo-labels, frozen
backbones, unknown-class modelling, and expert interpolation. None of the segmentation papers found builds training
episodes in which labelled classes are hidden, so that an update rule can be learned. Episodic "pseudo-incremental"
simulation does exist in few-shot class-incremental CLASSIFICATION (MetaFSCIL, LIMIT). Yan (2611.11926) already
documents the exact failure that Direction A targets, with a held-out half of the classes. Yan uses the split as a
diagnosis, not as a training signal.

### Cited Findings
- **Yan, "Text Alone Predicts Which Classes a Segmentation Readout Keeps", arXiv 2611.11926 (9 Nov 2026). Repo read: full text, 3 Dec. Abstract page re-checked today.**
  - Deployed classes far from the training names "never win a pixel" even while the training loss falls and mIoU
    rises. Text similarity to the training vocabulary predicts which classes collapse (AUROC 0.69-0.96). The cause is
    near-name neighbours winning the votes, while the classes stay separable in the frozen features. Lowering the
    readout amplitude or stopping early recovers up to 16 IoU points. — [arXiv abs](https://arxiv.org/abs/2611.11926)
  - Sec. 4.2 splits COCO-171 into halves and trains one readout per half "with the other half's pixels ignored".
    Classes absent from the trained half lose about 18 IoU, and their pixels go to near-vocabulary neighbours in
    93-96% of cases. Remedies (Sec. 6) are early stopping, amplitude projection or constraint, an L2 brake, and KL to
    the frozen model over 900 held-out names. All are fixed rules. None is learned from the split. — `docs/PRIOR_ART_CONTINUAL.md` §1 (from the arXiv PDF, [arXiv](https://arxiv.org/abs/2611.11926))
- **MiB, Cermelli et al., CVPR 2020, arXiv 2002.00718. Repo read: Sec. 1, 3.** Background pixels can hold old or
  future classes. MiB adds an unbiased CE (a background pixel is scored as "background or any old class") and an
  unbiased distillation. The text says ignoring background pixels is "a sub-optimal solution". — [arXiv](https://arxiv.org/abs/2002.00718)
- **PLOP, Douillard et al., CVPR 2021, arXiv 2011.11390. Repo read: Sec. 3.** Local POD (multi-scale pooled-feature
  distillation) plus entropy-thresholded pseudo-labels from the old model on background pixels. The TPAMI extension
  (arXiv 2106.15287, abstract-only) adds segmentation rehearsal. — [arXiv 2011.11390](https://arxiv.org/abs/2011.11390); [arXiv 2106.15287](https://arxiv.org/abs/2106.15287)
- **SSUL, Cha et al., NeurIPS 2021, arXiv 2106.11562. Abstract + search snippets (method section not read).**
  - SSUL adds an "unknown" label to background regions picked out by an off-the-shelf saliency detector, so that room
    is left for future classes.
  - It freezes the backbone and past classifiers, uses BCE with pseudo-labels, and keeps a tiny exemplar memory
    (SSUL-M).
  - Its authors say the saliency step is dataset-dependent and unneeded on ADE20K.
  - [arXiv](https://arxiv.org/abs/2106.11562); [code](https://www.github.com/clovaai/SSUL)
- **MicroSeg, Zhang et al., arXiv 2211.06866. Abstract-only via search.** It mines unseen classes in the background
  with mask proposals ("regional objectness") instead of saliency. The NeurIPS 2022 venue was not confirmed from the
  pages seen. — [arXiv](https://arxiv.org/pdf/2211.06866v1)
- **CoMFormer, Cermelli et al., arXiv 2211.13999. Abstract-only via search.** Continual semantic and panoptic
  segmentation as mask classification, with adaptive distillation and mask-based pseudo-labelling against background
  shift. — [arXiv](https://arxiv.org/pdf/2211.13999)
- **RCIL (CVPR 2022): not read.** Only a third-party description was seen: a two-branch reparameterised network, with
  the old branch frozen and distillation between intermediate layers. — (secondary snippet via [CVPR 2025 Yin et al.](https://arxiv.org/pdf/2503.22136); primary not opened)
- **SDR (Michieli and Zanuttigh, CVPR 2021): not found or read in this session.** Listed as a gap.
- **Yin et al., "Beyond Background Shift: Rethinking Instance Replay in CSS", CVPR 2025. Snippet-only.** This is
  instance replay with placement. Its authors say it "cannot accurately cover all background shift regions". It also
  notes that SSUL-M and MicroSeg-M deviate from the protocol by replaying old annotations. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Yin_Beyond_Background_Shift_Rethinking_Instance_Replay_in_Continual_Semantic_Segmentation_CVPR_2025_paper.pdf)
- **ConOVS, Hwang et al., "OVS Meets Continual Learning", NeurIPS 2025, arXiv 2410.11536. HTML main text read to about 70% (via fetch summary).**
  - It fine-tunes only the decoder of fc-clip / X-Decoder per incremental dataset (one "expert" per dataset).
  - At inference it mixes the task vectors, weighted by a softmax over each dataset's MVN likelihood of the input's
    image and text embeddings (temperature 0.01).
  - It evaluates zero-shot on LVIS, PC, PAS and A-847, and separately on ADE classes not in COCO.
  - It has no held-out-class simulation during training. Its authors state that CL methods assume a finite class set
    and so suit OVS poorly.
  - [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/184cfed554856b4812b19cd0235a0f6a-Paper-Conference.pdf); [arXiv](https://arxiv.org/html/2410.11536)
- **kNN-CLIP, arXiv 2404.09447. Snippet-only.** A naive continual baseline loses about 6 mIoU on ADE20K and about 24
  on COCO-Panoptic. kNN-CLIP avoids this with training-free retrieval. — [arXiv](https://arxiv.org/pdf/2404.09447)
- **MetaFSCIL, Chi et al., CVPR 2022 (classification). Snippet from the CVF paper; not read in full.** It samples
  sequences of pseudo-incremental tasks from the BASE classes (non-overlapping pseudo-base / pseudo-incremental
  subsets) and meta-learns, through bi-level optimisation, how to learn incrementally. LIMIT (arXiv 2203.17030)
  samples "fake-incremental" multi-phase tasks the same way. — [CVF](https://openaccess.thecvf.com/content/CVPR2022/papers/Chi_MetaFSCIL_A_Meta-Learning_Approach_for_Few-Shot_Class_Incremental_Learning_CVPR_2022_paper.pdf); [arXiv 2203.17030](https://arxiv.org/html/2203.17030v1)

### Inferences
- The failure Direction A targets (labelled neighbours take unlabelled classes' pixels) is not new. Yan 2611.11926
  Sec. 4.2 shows it in general form, using the same "hide half the classes, ignore their pixels" construction. Our
  UAVid tree → vegetation collapse is an instance of it. Any write-up must cite Yan for the diagnosis.
- Hiding some known classes to train a learner that copes with unseen ones is also not new as a training idea. It is
  the pseudo-incremental episode of MetaFSCIL / LIMIT (classification) and the class-split episode of ProMetaR (Q4).
- What I did not find in segmentation: episodes that hide LABELLED classes inside the same images and score the
  hidden classes' IoU and pixel winners after an adapter step, used to train an update controller. MiB, PLOP, SSUL,
  MicroSeg, CoMFormer, RCIL and ConOVS all use fixed rules.

### Gaps
- SDR (CVPR 2021) and RCIL (CVPR 2022) primary papers were not opened. MicroSeg's and CoMFormer's method sections were
  not read. Few-shot class-incremental SEGMENTATION papers with pseudo-sessions (e.g. PIFS and successors) were not
  searched, for lack of budget. They are the most likely place for a closer segmentation precedent. A search on
  "few-shot incremental semantic segmentation meta-learning" is owed before any novelty claim.
- X-Agent Attention (ACM MM 2025) and "Revisiting CSS with pre-trained vision models" (forgetting = classifier drift)
  were seen only as aggregator snippets. They are not cited as facts.

---

## Q2. Partially-labelled / missing-class segmentation training: do these treat inter-class competition for unlabelled classes?

### Takeaway
Partial-label segmentation (mostly medical, multi-organ) does treat competition explicitly. The marginal loss folds
unlabelled classes into background, and the exclusion loss uses mutual exclusivity to push labelled-organ pixels away
from predictions of unlabelled organs. These are fixed losses. They assume every class is labelled in SOME training
dataset, unlike our never-labelled classes, and nothing in them is learned per update.

### Cited Findings
- **Shi, Xiao, Chen, Zhou, "Marginal loss and exclusion loss for partially supervised multi-organ segmentation", Medical Image Analysis 2021, arXiv 2007.03868. Abstract + search snippets.**
  - Marginal loss: pixels of unlabelled organs are merged with the background label through marginal probabilities.
    It can be plugged into CE or Dice.
  - Exclusion loss: since organs do not overlap, it penalises overlap between the labelled organs and the estimated
    segmentation of unlabelled organs. It works best as an auxiliary to the marginal loss.
  - nnU-Net on the union of five datasets; gains come "without introducing any extra computation".
  - [arXiv](https://arxiv.org/abs/2007.03868); [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1361841521000256)
- **Federated Multi-organ Segmentation with Inconsistent / Partially Labelled data, arXiv 2206.07156 (PMC10592562). Snippet-only.**
  Federated clients have partial labels, and the marginal and exclusion losses are reused as the client objective. — [arXiv](https://arxiv.org/pdf/2206.07156); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10592562/)
- MiB's unbiased CE is the same marginalisation idea in incremental form (Q1). — [arXiv](https://arxiv.org/abs/2002.00718)

### Inferences
- The exclusion loss is the closest fixed-rule analogue to "do not let labelled classes win unlabelled-class pixels".
  It needs an estimate of where the unlabelled class is (a model trained on another dataset). Our "N" arm
  (never-labelled pixels as negatives) and the anchor arm are of this family (see `docs/PRIOR_ART_CONTINUAL.md` §2-4).
- None of these papers measures, after an update, which labelled class took the unlabelled class's pixels, or learns
  to adjust the update from that. That measurement-as-training-signal is the part of Direction A not covered here.

### Gaps
- Only abstracts of the partial-label papers were seen. Later variants (e.g. DoDNet, CLIP-driven universal models,
  conditional-head partial-label nets) were not searched.

---

## Q3. SAM / SAM 2 / SAM 3 PEFT and forgetting (2024-2026): does any measure loss on unprompted / unlabelled concepts, and what remedies exist?

### Takeaway
SAM-family PEFT papers optimise in-domain accuracy. "Forgetting" in the SAM continual papers means earlier DOMAINS, or
zero-shot on natural images. None found measures damage to concepts that were never prompted or labelled inside the
adapted images. SAM 3-specific adaptation work (2025-2026) studies capacity, update geometry and supervision scale. It
does not study preservation of unlabelled concepts.

### Cited Findings
- **Conv-LoRA, Zhong et al., "Convolution Meets LoRA: PEFT for Segment Anything Model", ICLR 2024, arXiv 2401.17868. Abstract-only.**
  It adds convolutional (MoE) parameters inside LoRA to inject image inductive biases into SAM's ViT encoder. It is
  evaluated on natural images, agriculture, remote sensing and healthcare, and reports beating other PEFT methods.
  No forgetting measurement is mentioned in the abstract. — [arXiv](https://arxiv.org/abs/2401.17868); [ICLR](https://proceedings.iclr.cc/paper_files/paper/2024/hash/71914867b30fd52452dd0129d1ddbed5-Abstract-Conference.html)
- **CoSAM / MoDA, Yang et al., "Continual Learning for Segment Anything Model Adaptation", arXiv 2412.06418 (Dec 2024; no venue listed). Abstract-only.**
  It defines a benchmark of 8 task domains learned in sequence and proposes a Mixture of Domain Adapters (Global
  Feature / Assistant Tokens). After sequential training it "stays competitive on natural images, close to the
  original SAM's zero-shot performance". Forgetting is defined over domains. — [arXiv](https://arxiv.org/abs/2412.06418)
- **RegCL, arXiv 2507.12297. Abstract + ResearchGate snippet.** Non-replay continual adaptation of SAM by merging
  per-domain LoRA modules with RegMean-style feature statistics. It is domain-incremental, with no task id at test
  time. A third-party summary reports 0.775 vs 0.691 mIoU against sequential LoRA. That figure was NOT verified
  against the paper. — [arXiv](https://arxiv.org/html/2507.12297)
- **Kazakov, Javat, Cakir, "How Does SAM-3 Adapt? Capacity, Update Geometry, and Domain Transfer", arXiv 2611.27142 (20 Nov 2026; "ECCV 2026 MEDFMB Workshop"). Abstract-only.**
  - Compares LoRA, HiRA, KRAdapter, QuanTA and full FT on SAM 3 over five datasets (medical, remote sensing incl.
    LoveDA, materials).
  - An SVD of the updates shows full-FT updates are spectrally compressible, and successful PEFT methods change
    different subspaces.
  - A LoveDA Urban/Rural transfer study shows methods with similar in-domain scores react differently to shift.
  - The abstract says nothing on unlabelled-concept forgetting.
  - [arXiv](https://arxiv.org/abs/2611.27142v1)
- **Blushtein-Livnon et al., "On the Effectiveness of Textual Prompting with Lightweight Fine-Tuning for SAM3 RS Segmentation", arXiv 2512.15564. Abstract-only (already cited in the project).**
  Text, geometric and hybrid prompts under lightweight fine-tuning at several supervision levels. Gains from
  zero-shot to fine-tuned, then diminishing returns. — [arXiv](https://arxiv.org/abs/2512.15564)
- **Dabaja et al., "Promptable Concept Segmentation from Above", arXiv 2607.09583. Snippet-only.** A zero-shot SAM 3 RS
  evaluation that names LoRA-type PEFT as future work. — [arXiv](https://arxiv.org/html/2607.09583)
- **Biderman et al., "LoRA Learns Less and Forgets Less", TMLR 2024. Repo read: Sec. 1-4.3.** LoRA "better maintains
  the base model's performance on tasks outside the target domain", and forgetting is controlled by rank. This is in
  LLMs, not segmentation. — [arXiv](https://arxiv.org/abs/2405.09673)
- Medical SAM Adapter and SAM-Adapter: not retrieved in this session (search returned nothing usable). Not cited.

### Inferences
- In the SAM-family PEFT literature found here, no paper treats "concepts that share the adapted images but are never
  prompted or labelled" as the thing to protect. The remedies on offer protect earlier domains (MoDA, RegCL merging) or
  general zero-shot ability.
- Kazakov et al. is the nearest SAM 3 work on *where* updates go (update geometry). It is analysis only, not a
  learned controller, and it should be cited as context for per-block or subspace control.
- Our own LoRA result (`results/sam3ft/SCORECARD_lora.md`: L2/L3 ⛔, LoRA loses never-labelled classes MORE than full
  FT) contradicts the transfer of Biderman et al.'s "forgets less" to this unit. That is worth stating with the
  citation.

### Gaps
- SAM 2 continual and PEFT papers, and SAM-Adapter / Medical SAM Adapter primary texts, were not read.
- The full texts of 2611.27142 and 2412.06418 were not read. Whether either reports per-class or unprompted-concept
  damage is unconfirmed.

---

## Q4. Open-vocabulary detectors/segmenters fine-tuned on few labels with zero-shot preservation (ZiRa, DitHub, etc.): any episodic held-out-class training, or learned update control?

### Takeaway
ZiRa and DitHub preserve zero-shot ability with fixed mechanisms: a zero-interference norm penalty with dual branches
(ZiRa), and class-specific LoRA modules selected by the query name (DitHub). Neither uses held-out-class episodes. The
closest prior art to Direction A's MECHANISM is in CLIP prompt learning for classification. ProMetaR (CVPR 2024)
splits each batch into train/validation sets BY CLASS, takes an inner step with a meta-learned gradient-modulation
network, and meta-updates that modulator on the held-out-class split. GRAM (TPAMI 2025, abstract-only) meta-learns a
gradient-regulating function.

### Cited Findings
- **ZiRa, Deng et al., NeurIPS 2024, arXiv 2403.01680. Repo read.**
  - Grounding DINO adapted in sequence on ODinW-13 while keeping zero-shot COCO AP.
  - It adds a reparameterisable dual branch (high and low learning rate) on the language and vision sides, plus an
    L1 "zero-interference loss" on the branch output, weighted by λ.
  - No class routing. The preserved ability is zero-shot on another dataset.
  - [arXiv](https://arxiv.org/abs/2403.01680); `docs/PRIOR_ART_SCOPE.md`
- **DitHub, Cappellino et al., NeurIPS 2025, arXiv 2503.09271. Repo read.**
  - One LoRA A matrix per class with a shared B. The module is selected (or averaged) by the class names in the query.
  - Its authors credit selective activation with keeping zero-shot ability, and they show class unlearning by
    subtracting a module.
  - No episodic held-out-class training.
  - [arXiv](https://arxiv.org/abs/2503.09271); `docs/PRIOR_ART_SCOPE.md`
- **ProMetaR, Park, Ko, Kim, "Prompt Learning via Meta-Regularization", CVPR 2024, arXiv 2404.00851. Read today from the arXiv PDF (pdftotext): abstract, Sec. 3.2 incl. Eq. 14-21, "Overall procedure".**
  - Problem: prompt tuning loses CLIP's new-class (unseen) accuracy. Evaluation is base-to-new: training on base
    classes only, "the model cannot see new classes in the training phase".
  - Gradient modulation: Mϕ(g_reg; g) = σ(mϕ) ⊙ g_reg, where mϕ = MLPϕ(g ‖ g_reg). A learned network rescales the
    regulariser's gradient element-wise, based on both the task and the regulariser gradients (Eq. 14-15).
  - Episodes: "Motivated by the episodic training scheme, we divide the batch into the training and validation set
    based on the class of the sample."
    - Inner step: Θ̂ = Θ − α(g + Mϕ(g_reg; g)) on the training classes (Eq. 19).
    - Outer step: Θ and ϕ are updated to minimise the loss on Aug(D_val), the held-out-class split, augmented by
      manifold mixup (Eq. 16-18, 20-21).
    - A conventional gradient step is taken first "to maintain the in-domain performance".
  - Its authors call the setting "single-task meta-learning" and add task augmentation against meta-overfitting.
  - [arXiv PDF](https://arxiv.org/pdf/2404.00851); [CVF](https://openaccess.thecvf.com/content/CVPR2024/papers/Park_Prompt_Learning_via_Meta-Regularization_CVPR_2024_paper.pdf)
- **GRAM, "Structure-Induced Gradient Regulation for Generalizable Vision-Language Models", TPAMI 2025. Search snippet only.**
  It meta-learns a soft-prompt initialisation and a gradient-regulating function. — [DOI](https://doi.org/10.1109/tpami.2025.3604454)
- **OGEN, Zang et al., ICLR 2024, arXiv 2401.15914. Repo read: Sec. 1-4.1.** It synthesises features of unknown classes
  from their names, extrapolating from text-similar known classes, to regularise CLIP prompt tuning. CoOp new-class
  accuracy 63.22 → 69.54 (Tab. 1). Its authors state that early stopping "seems insufficient". — [arXiv](https://arxiv.org/abs/2401.15914)
- **Episodic domain-invariant prompt tuning, arXiv 2212.04196. Snippet-only.** Argues that episodic training gives
  prompts generalisation, and regularises against the frozen representation. — [arXiv](https://arxiv.org/pdf/2212.04196v2)

### Inferences
- **Direction A's core mechanism has a direct precedent: ProMetaR.** Both split the known classes into an update part
  and a held-out part per episode, take an inner step, judge it on the held-out classes, and meta-learn a
  gradient-modulating function (ProMetaR: an element-wise sigmoid mask from an MLP over gradients; Direction A:
  per-block magnitudes or gradient components). A reviewer who knows ProMetaR will call Direction A "ProMetaR for SAM 3
  segmentation", and the write-up must cite it and position against it.
- MetaFSCIL / LIMIT (Q1) supply the other half of the precedent: pseudo-incremental episodes built by hiding base
  classes.
- What remains different, as far as this search reaches (unverified as new until the gaps below are closed):
  1. Dense segmentation, where hidden classes share the SAME images and pixels as the update set, so damage is
     inter-class pixel competition (who wins H's pixels). ProMetaR's held-out classes are separate images.
  2. The outer signal is an IoU / pixel-winner damage measure on hidden classes, after a LoRA step on a ViT +
     detector stack (SAM 3), with per-word sigmoid scores, threshold and argmax. ProMetaR uses CLIP softmax
     classification and soft prompts.
  3. The few-label RS regime, with a deployment target of classes never labelled (not "new classes with their own
     images").
  4. Its exact baselines: Yan's fixed amplitude rules, ZiRa's interference penalty, DitHub/scope routing, and
     MiB/PLOP/LwF distillation. All are fixed rules a learned controller must beat at equal labels.
- Predictive risk from closed project results (CLAUDE.md rule): the project has repeatedly found that what is learned
  on one set of classes or datasets does not transfer (combiner X1-X9 ⛔, Stage 0 C2 ⛔, cross-dataset student). A
  controller trained on hidden LABELLED classes must transfer to never-labelled classes, often with different
  geometry (e.g. UAVid vegetation vs tree). Yan's finding that collapse is predicted by text proximity suggests
  episodes should hide classes whose names are near those of other labelled classes, or the episodes will not
  resemble deployment. This is an inference, not a tested claim.

### Gaps
- GRAM's method was not read (snippet only). If it is episodic by class with a learned gradient regulator, it is a
  second direct precedent.
- No search was done for meta-learned update rules in DENSE prediction (e.g. "meta-learning continual semantic
  segmentation", "learning to fine-tune segmentation without forgetting", few-shot incremental segmentation with
  pseudo-sessions). These are the most likely sources of a closer precedent and should be searched before any novelty
  sentence.
- A general search for "meta-learned gradient projection for held-out classes in OV segmentation" returned no
  matching paper (closest: Learning to Unlearn, ECCV 2024, meta-optimisation with gradient harmonisation for unlearning;
  SFAO selective gradient projection; snippets only). — [ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06863.pdf); [OpenReview SFAO](https://openreview.net/forum?id=I29Wtu3bEX)
