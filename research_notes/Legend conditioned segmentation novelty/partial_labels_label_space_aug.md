# Prior art for "Direction B": partial / merged labels, label-space transformations, and legend-conditioned decoding

Scope: (a) segmentation trained on partial, coarse or merged labels where "not annotated" does not mean "negative";
(b) training with synthetic label-space changes (merging, hiding, regrouping) to get models that cope with any label
space or can switch taxonomy; plus task-conditioned medical models and generalized few-shot segmentation.
Searched 17 Dec 2026 (arXiv, CVF, ECVA, MedIA/TMI pages, PMC).

How deeply each source was read: "abstract+method" means the arXiv/HTML page was opened and the method section was
read. "Abstract/snippet only" means only the abstract or search-engine summaries were seen. Very few full method
sections were read in this pass. Treat closeness ratings for snippet-only items as provisional.

## Q1. Partial-label and merged-label segmentation losses (unannotated is not negative)

### Takeaway
How to train on a fixed, dataset-given merge or omission of classes is solved and well cited, in medical imaging
(marginal / exclusion loss, label-set / leaf-Dice, TAL, DoDNet, the CLIP-driven universal model) and in multi-dataset
driving scenes (Bevandić et al.'s universal concepts with NLL+ "log-sum-prob" over unions). Direction B's training
loss components are therefore known: "parent = union of children", an "unspecified" state, and labels that are
unions of fine concepts. In every case found, the merges come from real datasets and are fixed. None samples them as
augmentation.

### Cited Findings
- **Shi, Xiao, Chen, Zhou, "Marginal loss and exclusion loss for partially supervised multi-organ segmentation",
  MedIA 70:101979 (2021), arXiv 2007.03868** (abstract/snippet only):
  - In a partially labelled image, the background label merges the unlabelled organs with true background, so its
    probability is a marginal (summed) probability that plugs into CE or Dice ("marginal loss").
  - The "exclusion loss" uses the fact that organs do not overlap: it penalises overlap between labelled organs and
    the predicted unlabelled ones.
  - Data: a union of five datasets (liver, spleen, kidneys, pancreas).
  - [arXiv](https://arxiv.org/pdf/2007.03868); [alphaXiv](https://alphaxiv.org/abs/2007.03868)
  - Closeness: HIGH for the loss (the "unspecified/merged = sum of members" state); NONE for conditioning or synthetic legends.
- **Fang & Yan, "Multi-organ Segmentation over Partially Labeled Datasets with Multi-scale Feature Abstraction",
  IEEE TMI 39(11):3619–3629 (2020), arXiv 2001.00208** (abstract/snippet only):
  - Introduces the "target adaptive loss" (TAL), so that one model learns from several partially labelled datasets.
  - Later work describes TAL as treating unlabelled channels as background in the loss.
  - Evaluated on BTCV, LiTS, KiTS and Spleen.
  - [arXiv](https://arxiv.org/abs/2001.00208v1); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7665851)
  - Closeness: MEDIUM (an early form of the marginal idea).
- **Fidon et al., "Label-set Loss Functions for Partial Supervision: Application to Fetal Brain 3D MRI Parcellation",
  MICCAI 2021, arXiv 2107.03846** (abstract/snippet only):
  - Gives an axiomatic definition of label-set losses for annotations that group several classes together.
  - Shows that a classical loss converts into a valid label-set loss in only one way; leaf-Dice generalises Dice.
  - The FeTA 2021 follow-up (arXiv 2111.02408) merges public datasets with *different annotation protocols*, using
    leaf-Dice plus marginalised CE.
  - Sources: [arXiv abs](https://arxiv.org/abs/2107.03846?context=cs); [ar5iv](https://ar5iv.labs.arxiv.org/html/2107.03846);
    [FeTA follow-up](https://arxiv.org/pdf/2111.02408v1.pdf)
  - Closeness: HIGH for "a label is a set of leaves" and for heterogeneous annotation protocols. It still outputs one
    fixed leaf taxonomy and is not legend-conditioned.
- **Bevandić, Oršić, Grubišić, Šarić, Šegvić, "Weakly supervised training of universal visual concepts for
  multi-domain semantic segmentation", arXiv 2212.10340 (IJCV per search listing)** (abstract+method read, HTML v3):
  - Each dataset label is a union of disjoint "universal" classes, built by merging identical classes and splitting
    superset or partially overlapping ones. Example: Cityscapes `car` is a partial label for {uni:car, uni:van}.
  - The NLL+ loss is −log of the summed universal probabilities.
  - At inference, a dataset class posterior is the sum of the posteriors of its universal classes. Universal classes
    foreign to a dataset map to void.
  - One model can therefore emit any *trained* dataset's taxonomy by projection, with no per-dataset head.
  - No synthetic merge or hide augmentation is used (flip, scale and crop only).
  - The paper notes that a universal class is unlearnable if another class always co-occurs with it.
  - Earlier versions: WACV 2022 "Multi-domain semantic segmentation with overlapping labels"; "Automatic universal
    taxonomies", arXiv 2207.08445, which detects subset/superset relations automatically.
  - Sources: [arXiv HTML](https://arxiv.org/html/2212.10340v3); [WACV 2022](https://openaccess.thecvf.com/content/WACV2022/papers/Bevandic_Multi-Domain_Semantic_Segmentation_With_Overlapping_Labels_WACV_2022_paper.pdf);
    [2207.08445](https://arxiv.org/pdf/2207.08445)
  - Closeness: VERY HIGH to Direction B's part (1), "concept evidence + parent = union of children + switch output
    taxonomy by projection". The differences:
    - the taxonomy set is closed, with hand- or auto-built mappings;
    - there is no legend input, so the projection is a fixed lookup, not a learned decoder;
    - there are no synthetic legends;
    - there are no inclusion/exclusion rule changes;
    - the setting is not open-vocabulary.
- **Multi-dataset label-unification family** (abstract/snippet only):
  - MSeg (Lambert et al.; arXiv 2112.13762, journal version) merges a class into its superset when one dataset's class
    strictly contains another's ([arXiv](https://arxiv.org/pdf/2112.13762)).
  - "Learning Semantic Segmentation from Multiple Datasets with Label Shifts" (ECCV 2022) adds multi-class labels when
    a pixel's class has related classes in the unified space ([ECVA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880019.pdf)).
  - "Training Segmentation on Heterogeneous Datasets" (arXiv 2301.07634) defines 118 "semantic atoms" from 174
    classes of 4 datasets ([arXiv](https://arxiv.org/pdf/2301.07634)).
  - Yin et al., "The devil is in the labels: semantic segmentation from sentences" (arXiv 2202.02002) replaces class
    ids with embeddings of class descriptions ([arXiv](https://arxiv.org/pdf/2202.02002v1)).
  - GNN-based automated label unification (NeurIPS 2024) ([proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/92af0c8c2664429de2bb44c2692d84ae-Paper-Conference.pdf)).
- **Li, Zhou, Wang, Li, Yang, "Deep Hierarchical Semantic Segmentation" (HSSN), CVPR 2022, arXiv 2203.14335**
  (abstract/snippet only):
  - Treats hierarchical segmentation as pixel-wise multi-label classification over a class tree.
  - The focal tree-min loss enforces hierarchy consistency through positive and negative "T-constraints"; a
    tree-triplet loss shapes the embedding space.
  - Evaluated on Mapillary 2.0, Cityscapes, LIP and PASCAL-Person-Part.
  - [arXiv](https://arxiv.org/pdf/2203.14335)
  - Closeness: HIGH for the "overlapping memberships + parent/child consistency" evidence layer. The tree is fixed
    and there is no legend conditioning.
- **HieraRS (Ai, Liu, Jiang, Gu), arXiv 2507.08741, remote sensing** (abstract only):
  - Hierarchical land-cover/land-use segmentation; the BHCCM module gives flat classifiers multi-granularity
    predictions with bidirectional hierarchy consistency.
  - The TransLU framework transfers models to tasks with *heterogeneous* tree hierarchies (e.g. land use → crop types),
    with dynamic category expansion.
  - New MM-5B dataset.
  - [arXiv](https://arxiv.org/abs/2507.08741)
  - Closeness: HIGH in domain (remote-sensing multi-granularity, changing hierarchies). Transfer is by adaptation,
    not by switching from a legend specification at inference without refitting. The mechanism was not read.

### Inferences
- The loss side of Direction B is prior art: the union/marginal likelihood for merged or hidden classes (Shi;
  Fidon; Bevandić NLL+), hierarchy consistency (HSSN; HieraRS), and the exclusion of known-other classes (Shi). The
  paper must cite these and cannot claim the loss.
- Bevandić et al. is the closest single paper: it already does "fine concept evidence, then sum to any trained
  taxonomy". Direction B differs in three ways:
  - (i) the output convention is an *input* (a legend or examples), not a fixed lookup;
  - (ii) conventions not seen in training are requested at test time;
  - (iii) training legends are synthesised, including changes to inclusion/exclusion rules, which a pure sum-of-atoms
    projection cannot express if an atom is split differently.
- Bevandić's "unlearnable if always co-occurring" remark is a direct warning for synthetic merges: merging cannot
  teach a split that never appears in the masks.

### Gaps
- Full method sections of Shi, Fang & Yan, Fidon and HSSN were not read; only abstracts and summaries were.
- The ECCV 2022 label-shift paper's authors and exact method were not confirmed (snippet only).
- IJCV volume/pages for Bevandić et al. were not confirmed; the arXiv page did not name the venue.

## Q2. Training with synthetic label-space transformations (random merging, hiding, regrouping)

### Takeaway
No paper was found that trains a semantic segmenter on *randomly synthesised legends* (random class merges, hidden
classes, changed inclusion rules) to get a model that switches conventions at test time. Several searches, including
one extended, returned none. The nearest mechanisms are:
- SegGPT's random colour mapping, which randomises label *identity* per sample so that the task must be read from the
  context;
- multi-granularity training (Semantic-SAM, UnSAMv2, GraCo), which samples granularity but for class-agnostic or
  part/whole masks, not for user-defined legends;
- taxonomy-adaptive domain adaptation (TACS, DynAlign, CSI), which adapts to one new target taxonomy.
This is the most likely remaining novelty for Direction B. It is an absence-of-evidence finding from a limited search,
not a proof.

### Cited Findings
- **SegGPT (Wang et al., ICCV 2023, arXiv 2304.03284)** (abstract/snippet only):
  - Training is cast as in-context colouring with a *random colour mapping per sample*. Painter's fixed colour-per-task
    scheme collapses into multi-task learning, and random colours force the model to read the context.
  - "Mix-context" training stitches several images with the same mapping.
  - One model then handles instance, stuff, part, contour and text segmentation, chosen by examples.
  - [arXiv](https://arxiv.org/pdf/2304.03284); [ICCV](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_SegGPT_Towards_Segmenting_Everything_in_Context_ICCV_2023_paper.pdf)
  - Closeness: HIGH to "legend from examples + label-space randomisation as training augmentation". It randomises
    names and colours, not groupings; whether its context sampling merges classes was not confirmed. There are no
    explicit legend text or inclusion rules and no remote-sensing evaluation.
- **Semantic-SAM (Li, Zhang et al., ECCV 2024, arXiv 2307.04767)** (abstract/snippet only):
  - Multi-choice learning: each click produces masks at several granularities, matched to a set of ground-truth masks.
  - Trained on SA-1B, COCO, ADE20k, PASCAL-Part, PACO, PartImageNet and Objects365, with decoupled object and part
    classification.
  - [arXiv](https://arxiv.org/html/2307.04767v1)
  - Closeness: LOW–MEDIUM. Its granularity is spatial part/whole, not a semantic legend convention.
- **UnSAMv2 (arXiv 2511.13714)** (abstract/snippet only):
  - Self-supervised "segment anything at any granularity", with a granularity-aware mask token.
  - Granularity pseudo-labels come from a part-whole hierarchy.
  - [arXiv](https://arxiv.org/pdf/2511.13714)
  - Closeness: LOW, for the same reason.
- **GraCo (arXiv 2405.00587)**: granularity-controllable interactive segmentation. An "any-granularity mask
  generator" produces mask–granularity pairs automatically ([arXiv](https://arxiv.org/html/2405.00587v2)).
  Closeness: LOW.
- **TACS (Gong et al., ECCV 2022, arXiv 2109.04813)** (abstract/snippet only):
  - Taxonomy-adaptive cross-domain segmentation: the target taxonomy may be finer (e.g. person → pedestrian/rider)
    or open.
  - Uses bilateral mixed sampling, relabelling and uncertainty-rectified contrastive learning.
  - [arXiv](https://arxiv.org/abs/2109.04813v3)
  - Closeness: MEDIUM. It adapts once per target taxonomy with target labels, not by a legend input.
- **DynAlign (ICLR 2025)** uses an LLM for taxonomy mapping and SAM for finer masks, for finer or renamed target
  taxonomies ([ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/file/c23fdcb9f8e28af705a87de1375a705c-Paper-Conference.pdf)).
  **CSI (arXiv 2408.02261)** uses VLMs for open and coarse-to-fine taxonomies without target labels
  ([arXiv](https://arxiv.org/html/2408.02261v1)). Both are abstract/snippet only. Closeness: MEDIUM. Both are
  training-free remapping of a fixed source model and do not learn a legend-conditioned decoder.
- **LandSegmenter (arXiv 2511.08156), remote sensing** (snippet only):
  - An LULC foundation model with a shared text-embedding label space for heterogeneous dataset labels.
  - Label names are standardised (e.g. "water", "open water", "water body" become one class).
  - [arXiv](https://arxiv.org/pdf/2511.08156)
  - Closeness: MEDIUM in domain. It merges synonyms; it does not condition on conventions.

### Inferences
- "Train with synthetic legends from existing masks" is the strongest novelty candidate in Direction B. Its closest
  conceptual ancestor is SegGPT's random colouring (randomise the label space so the model must read the
  specification). The pitch must say what differs: semantic regrouping and inclusion rules, not only identity, plus
  an exclusive-partition output with an explicit "unspecified" state.
- Q1's prior art supplies the loss for each synthetic legend: a merged class is the union of its members (marginal
  likelihood); a hidden class is "unspecified" and must not be penalised as negative (Shi, Fidon).

### Gaps
- No exhaustive search was done for "label-space augmentation", "class-hierarchy augmentation" or
  "random superclass training" in classification or detection. Something like it may exist in hierarchical
  classification or meta-learning across label spaces; this pass did not find it.
- PartGLEE, HIPIE and "open-vocabulary segmentation at any granularity" were named in the brief but not searched or read.
- Whether SegGPT's in-context sampling ever merges classes was not checked in the full text.

## Q3. Task-conditioned medical segmentation (a prompt or token selects which structures to output)

### Takeaway
This is the closest analogue of a legend-conditioned decoder, and it is mature. DoDNet (a task code generates a
dynamic head), the CLIP-driven universal model (text embeddings per class), UniSeg (a universal task prompt), Hermes
(learned task and modality priors), SAT (497 text-prompted classes) and label-style-conditioned models all select
*which* structures to output. Two things remain unseen in what was read:
- (i) conditioning on a whole *legend*, i.e. the joint convention, with merges, exclusions and an exclusive partition;
- (ii) training-time synthesis of legends.
Each of these models conditions on a single class or task id drawn from a fixed catalogue.

### Cited Findings
- **DoDNet (Zhang, Xie, Xia, Shen, CVPR 2021, arXiv 2011.10217)** (abstract/snippet only):
  - A shared encoder-decoder plus a task-encoding module; a controller generates the kernels of a single dynamic
    head from the image and the task.
  - Each partially labelled task is treated as single-class segmentation, so unlabelled organs are not background.
  - TransDoDNet (arXiv 2211.06894) extends it and adds the MOTS benchmark.
  - [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_DoDNet_Learning_To_Segment_Multi-Organ_and_Tumors_From_Multiple_Partially_CVPR_2021_paper.html);
    [arXiv](https://arxiv.org/abs/2011.10217)
  - Closeness: HIGH (a conditioned decoder). It uses a one-hot task over a fixed set and produces binary output, not
    a partition.
- **CLIP-Driven Universal Model (Liu et al., ICCV 2023, arXiv 2301.00785)** (abstract/snippet only):
  - CLIP text embeddings of class names condition the segmentation; 25 organs and 6 tumour types.
  - Loss only on classes with available labels; 14 public CT datasets (3,410 scans).
  - Claims extension to new classes without catastrophic forgetting.
  - [arXiv](https://arxiv.org/abs/2301.00785v5)
  - Closeness: HIGH (text-conditioned output, unannotated ≠ negative). Classes are independent, with no legend
    semantics.
- **UniSeg (arXiv 2304.03493)**: a learnable universal task prompt that captures correlations between tasks
  ([arXiv](https://arxiv.org/pdf/2304.03493)). **Hermes (arXiv 2306.02416)**: a pool of learned task and modality
  priors fused with image features; it argues that CLIP text conditioning struggles with medical concepts; 2,438
  scans from 11 datasets ([arXiv](https://arxiv.org/html/2306.02416v3)). Both snippet only. Closeness: MEDIUM. Their
  task tokens come from a closed set.
- **SAT (Zhao et al., arXiv 2312.17183; npj Digital Medicine)** (abstract/snippet only):
  - A text-prompted 3D medical segmenter for 497 classes from 72 datasets (SAT-DS).
  - The text encoder is knowledge-enhanced through contrastive learning.
  - SAT-Pro is comparable to 72 nnU-Nets.
  - [arXiv](https://arxiv.org/abs/2312.17183v5); [README](https://raw.githubusercontent.com/zhaoziheng/SAT/main/README.md)
  - Closeness: MEDIUM–HIGH (open vocabulary by terminology). Queries are per class, not per convention.
- **Annotation-style conditioning** (abstract only):
  - Zepf, Petersen, Frellsen, Feragen, "That Label's Got Style" (arXiv 2303.15850) conditions segmentation
    uncertainty models on *labelling style*, so that annotation conventions are kept apart from real variability
    ([arXiv](https://arxiv.org/abs/2303.15850)).
  - A MELBA paper learns per-dataset conditional instance normalisation to capture each dataset's annotation style
    ([MELBA](https://www.melba-journal.org/papers/2022:029.html)).
  - Label-conditioned segmentation, arXiv 2203.10091: the label is an input that selects which structure the mask
    shows ([arXiv](https://arxiv.org/pdf/2203.10091)).
  - Closeness: HIGH in spirit ("switch annotation convention" as a conditioning variable). The styles are fixed and
    were seen in training; this is boundary style, not class grouping.
- MultiTalent (multiple task-specific heads, per Hermes) was not read.

### Inferences
- Direction B must cite DoDNet, the CLIP-driven universal model, SAT and the style-conditioned models. "A decoder
  conditioned on what to output" is not new.
- What is new is conditioning on a *relational* specification and producing one exclusive partition consistent with
  it. The relational specification covers which concepts are merged, which are excluded and which are unspecified.
  The prior models output independent per-class masks.

### Gaps
- The MultiTalent, UniSeg-medical and Hermes methods were not read. MultiTalent's handling of conflicting label
  definitions across datasets might be close and should be checked.

## Q4. Few-shot / generalized few-shot segmentation that reuses base knowledge when the label set changes

### Takeaway
GFS-Seg (Tian et al., CVPR 2022) is the standard setting: a base-trained model registers novel classes from a few
supports and is evaluated on base and novel together. It changes the label set by *adding* classes. It does not
re-partition existing classes (merge, split, redefine), which is what a convention switch needs.

### Cited Findings
- **Tian, Lai, Jiang, Liu, Shu, Zhao, Jia, "Generalized Few-shot Semantic Segmentation", CVPR 2022 (arXiv
  2010.05210)** (abstract/snippet only):
  - Three phases: base learning, registering novel classes from few supports, and evaluation on base and novel.
  - Context-Aware Prototype Learning (CAPL); Pascal-VOC and COCO.
  - [arXiv](https://arxiv.org/abs/2010.05210v4); [CVF](https://openaccess.thecvf.com/content/CVPR2022/papers/Tian_Generalized_Few-Shot_Semantic_Segmentation_CVPR_2022_paper.pdf)
- Hajimiri et al., "A Strong Baseline for GFSS" (CVPR 2023, arXiv 2211.14126), is a follow-up ([arXiv](https://arxiv.org/abs/2211.14126v2)).
- SegGPT (Q2) is the in-context analogue: examples define the task at test time.

### Inferences
- The "legend from examples" route of Direction B overlaps GFSS and in-context segmentation (SegGPT). Its distinctive
  test would be a re-partition evaluation, e.g. LoveDA's convention vs OpenEarthMap's, or merged versus split
  vegetation, which GFSS benchmarks do not measure.

### Gaps
- Few-shot segmentation with class-hierarchy changes (e.g. "few-shot coarse-to-fine" or "hierarchical GFSS") was not
  searched.

---

### Summary table (closeness to Direction B)

| work | what it does | closeness | what Direction B adds |
|---|---|---|---|
| Bevandić et al. (arXiv 2212.10340; WACV 2022) | universal disjoint concepts, NLL+ over unions, any trained taxonomy by summing | very high (part 1) | legend as input, unseen conventions, synthetic legends, exclusion rules, open vocabulary |
| Shi et al. MedIA 2021; Fidon MICCAI 2021; Fang & Yan TMI 2020 | marginal / label-set / TAL losses for merged and unlabelled classes | high (loss) | conditioning and synthetic legends (loss reused) |
| HSSN CVPR 2022; HieraRS 2025 | hierarchy-consistent multi-label pixels; RS hierarchy transfer | high (parent = union) | switching without refitting; legend-defined hierarchy |
| SegGPT ICCV 2023 | random label-colour mapping so context defines the task | high (augmentation idea) | semantic regrouping and inclusion rules, explicit legend, exclusive partition with "unspecified" |
| DoDNet, CLIP-Universal, UniSeg, Hermes, SAT | task/text-conditioned output of chosen structures | high (conditioned decoder) | relational legend → one partition; synthetic legends |
| Label-style conditioning (Zepf 2023; MELBA 2022) | condition on annotation style | medium–high | grouping conventions, unseen at test time |
| TACS, DynAlign, CSI | adapt to a new / finer target taxonomy | medium | no per-target adaptation |
| Semantic-SAM, UnSAMv2, GraCo | spatial multi-granularity masks | low–medium | semantic convention, not part/whole |
| GFS-Seg | add novel classes from few shots | medium | re-partition, not addition |
