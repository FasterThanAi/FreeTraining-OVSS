# Prior art for Direction B: separating concept recognition from the label taxonomy (multi-dataset taxonomies, hierarchical and ontology-conditioned segmentation, remote-sensing legend harmonisation), 2018-2026

Scope note. Researched 17 Dec 2026 with web search plus primary pages (arXiv abstract pages, arXiv HTML full text, CVF/ECVA pages). Depth of reading per item is marked:
- **[full text]**: method section read;
- **[abstract]**: only the abstract page or a search snippet;
- **[snippet]**: only search-engine summaries of the paper. Treat these as leads, not verified facts.

Direction B, as given, has these parts:
- (1) concept evidence: overlapping, non-exclusive memberships that do not depend on the vocabulary;
- (2) a legend-conditioned decoder that turns that evidence into the exclusive partition a given legend asks for, conditioned on an explicit legend specification or on support examples;
- (3) training on synthetic legends made from existing masks: merging classes, hiding labels, changing inclusion and exclusion, an "unspecified" state, and parent = union of children consistency;
- (4) the claim: one model switches annotation conventions without refitting and without erasing concepts.

The setting is SAM 3 on remote-sensing land cover.

---

## Q1. Multi-dataset semantic segmentation with conflicting taxonomies: which papers learn a shared concept space plus per-dataset mappings or decoders, and which handle "one dataset's class = union of another's"?

### Takeaway
The "universal disjoint concepts + each dataset's class = union of concepts, trained with a partial-label (summed-probability) loss" half of Direction B is well established:
- Bevandić et al., WACV 2022, then BMVC 2022, then IJCV 2024;
- automatic and learned versions: Ma et al., NeurIPS 2024 (GNN); UniDet, ECCV 2020 / CVPR 2022;
- the ancestor in medical imaging: Shi et al.'s marginal loss.

Conditioning the decoder on class names is also established (LMSeg, ICLR 2023: text embeddings plus category-guided decoding).

No work found does all of the following together:
- (a) conditions on a *legend specification that states inclusion and exclusion relations*, as opposed to a list of class names or a learned per-dataset matrix;
- (b) trains on *synthetic legends* generated from existing masks;
- (c) is evaluated on switching to an unseen legend at test time without refitting.

In every multi-dataset paper found, the dataset-to-universal mapping is fixed by hand or learned per *training* dataset. A new legend means a new mapping or retraining.

### Cited Findings

**MSeg (Lambert, Liu, Sener, Hays, Koltun, CVPR 2020) [abstract + search summary of full text]**
- Unifies 7 datasets (COCO, ADE20K, Mapillary, IDD, BDD, Cityscapes, SUN RGB-D) into one hand-made taxonomy.
- Resolves conflicts by *relabelling*: more than 220,000 masks in more than 80,000 images, via Mechanical Turk. — [Princeton record](https://collaborate.princeton.edu/en/publications/mseg-a-composite-dataset-for-multi-domain-semantic-segmentation-2/); [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.13762)
- Naive merging gives a zero-shot harmonic mean of 33.1; MSeg gives 59.2; MSeg without relabelling gives 57.6. — [arXiv PDF](https://arxiv.org/pdf/2112.13762)
- The MSeg taxonomy has 194 classes; its partial relabelling dropped 100 classes to limit effort. — [Bevandić et al. arXiv 2108.11224](https://arxiv.org/pdf/2108.11224)
- Closeness to B: low. A single fixed flat taxonomy, with conflicts resolved by human relabelling and no conditioning.

**Multi-domain semantic segmentation with overlapping labels (Bevandić, Oršić, Grubišić, Šarić, Šegvić, WACV 2022) [snippet; the CVF PDF returned 403]**
- Trains across datasets of different granularity by treating a coarse dataset label as the *set* of possible fine universal classes.
- The NLL+ loss sums the probabilities of every universal class that could correspond to the dataset label. — [CVF PDF (search snippet)](https://openaccess.thecvf.com/content/WACV2022/papers/Bevandic_Multi-Domain_Semantic_Segmentation_With_Overlapping_Labels_WACV_2022_paper.pdf); [arXiv 2108.11224](https://arxiv.org/pdf/2108.11224)
- Its taxonomy is built by hand (as described by Ma et al., NeurIPS 2024). — [arXiv 2407.10534 HTML](https://arxiv.org/html/2407.10534v3)

**Weakly supervised training of universal visual concepts for multi-domain semantic segmentation (Bevandić et al., IJCV 132(7):2450-2472, 2024; arXiv 2212.10340) [full text, method]**
- Each dataset label is a union of disjoint "universal classes" (visual concepts). Example: pickups are grouped with trucks in VIPER, with cars and vans in Vistas, and with vans in ADE20k. — [paperswithcode/abstract summary](https://cs.paperswithcode.com/paper/weakly-supervised-training-of-universal); [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Loss: L = −ln Σ_{u′∈m(y)} P(U=u′|x), where m(y) is the set of universal classes that dataset label y maps to. — [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Dataset-specific prediction: the dataset class posterior is the sum of its universal posteriors. Universal classes foreign to the evaluated taxonomy go to a special void class. — [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Formal learnability condition: u cannot be learned if another universal class u′ is a subset of every dataset class that contains u. Such classes are filtered out. — [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Claims to learn concepts "not explicitly labeled in any of the datasets": cars were recovered in a Cityscapes experiment where cars never appear as a standalone label (Sec. 5.4, Table 7). — [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Universal taxonomy over 10 datasets (MSeg + RVC); state of the art or competitive on WildDash 2. — [arXiv abstract](https://arxiv.org/abs/2212.10340v3)
- Adding a new dataset through a mapping alone, without retraining, is not addressed. — [arXiv HTML](https://arxiv.org/html/2212.10340v3)
- Closeness to B: **high on part (1) and the union constraint.** Concepts are disjoint (an exclusive universal softmax), not overlapping memberships. The mapping is fixed, not an input.

**Automatic universal taxonomies for multi-domain semantic segmentation (Bevandić & Šegvić, BMVC 2022; arXiv 2207.08445) [abstract]**
- Recovers disjoint universal classes and links each dataset class to one or more of them.
- Candidate relations come from co-occurrence analysis and are disambiguated by mIoU on all training sets.
- Subset/superset relations let sub-class logits be learned with super-classes as partial labels.
- Automatic taxonomies are about as good as hand-made ones. — [arXiv](https://arxiv.org/abs/2207.08445v2); [BMVC page](https://bmvc2022.mpi-inf.mpg.de/63)
- Ma et al. describe it as working only between two datasets at a time. — [arXiv 2407.10534 HTML](https://arxiv.org/html/2407.10534v3)

**Automated Label Unification for Multi-Dataset Semantic Segmentation with GNNs (Ma, Chen, Xue, Pu, NeurIPS 2024; arXiv 2407.10534) [full text, method]**
- N learnable unified label nodes.
- Dataset label nodes start from LLaMA-2-7B encodings of ChatGPT-expanded label descriptions, plus a learnable dataset embedding.
- A 3-layer GraphSAGE runs over both kinds of node.
- A learnable per-dataset adjacency is hardened to a 0/1 mapping by unbalanced optimal transport plus a greedy step.
- Pixel embeddings are projected onto the unified embeddings and mapped to dataset classes. — [arXiv HTML](https://arxiv.org/html/2407.10534v3)
- Unions: one dataset class can link to several unified nodes. Example: IDD "curb" = Mapillary curb + barrier. — [arXiv HTML](https://arxiv.org/html/2407.10534v3)
- Trained on 7 datasets; state of the art on WildDash 2. — [arXiv abstract](https://arxiv.org/abs/2407.10534)
- Unseen datasets (KITTI, CamVid, VOC) are handled by *searching* label mappings using training-set accuracy, without updating parameters. It does not describe consuming a new taxonomy specification. — [arXiv HTML](https://arxiv.org/html/2407.10534v3)
- Closeness to B: **high.** It is the closest "language description of a label → mapping to shared concepts" work. It differs from B in three ways:
  - the mapping is per training dataset and learned, not decoded from a legend given at test time;
  - there are no synthetic legends;
  - unified nodes are exclusive.

**LMSeg: Language-guided Multi-dataset Segmentation (Zhou, Liu, Yu, Li, Wang, Wang, ICLR 2023; arXiv 2302.13495) [full text, method]**
- Frozen CLIP text encoder on each dataset's class names, with a shared learnable prompt (8 vectors) and a linear adapter.
- A category-guided decoding module (6-layer transformer; queries cross-attend to text embeddings) steers predictions to the current dataset's label set.
- Each image is scored only against its own dataset's K_k + 1 classes, with no relabelling. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2302.13495); [ICLR poster](https://iclr.cc/virtual/2023/poster/11679)
- Conflict example: ADE20K "person" vs Cityscapes "person" + "rider". The decoder resolves it by redirecting to each taxonomy. The union case is **not** addressed, and no unseen-taxonomy experiment is run (left as future work). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2302.13495)
- Closeness to B: **high on part (2) in form.** It is a decoder conditioned on the legend's class names. But the legend is a list of names: no inclusion or exclusion relations, no support examples, no synthetic legends, and no separate non-exclusive concept output.
- Name clash: a different "LMSeg" (arXiv 2412.00364, 2024) is about LLM-generated prompts for open-vocabulary segmentation and is unrelated. — [arXiv](https://arxiv.org/abs/2412.00364v1)

**UniSeg: Learning Semantic Segmentation from Multiple Datasets with Label Shifts (Kim, Tsai, Suh, Faraki, Garg, Chandraker, Han; arXiv 2202.14030; Ma et al. list it as ECCV 2022) [abstract]**
- Names the gradient conflict from mismatched label spaces.
- Uses class-independent binary cross-entropy, a per-class (multi-label-like) output, to reduce it, plus a loss modelling cross-dataset class co-occurrence.
- More than +8% IoU on KITTI on average. — [arXiv](https://arxiv.org/abs/2202.14030); venue per [Ma et al.](https://arxiv.org/html/2407.10534v3)
- Closeness to B: medium. Per-class sigmoid outputs resemble B's non-exclusive concept evidence, but there is no legend conditioning.

**Training Segmentation on Heterogeneous Datasets / HTSS (Meletis & Dubbelman, arXiv 2301.07634) [abstract]**
- One network over datasets with conflicting label spaces and weak annotations, organised into a universal taxonomy.
- Hundreds of classes at inference; gains on unseen datasets. — [arXiv](https://arxiv.org/abs/2301.07634)
- The "semantic atoms" description comes from a search snippet only and was not verified on the abstract page. — [arXiv PDF (snippet)](https://arxiv.org/pdf/2301.07634)

**The Missing Link: Finding label relations across datasets (Uijlings, Mensink, Ferrari, ECCV 2022) [abstract]**
- Classifies cross-dataset label pairs as identity, parent/child, overlap, or no link, using language, vision, or both.
- Finds that **label names alone are not enough**: the relations depend on how each dataset was built.
- Evaluated on COCO, ADE20k and BDD, with MSeg as ground truth. — [arXiv](https://arxiv.org/abs/2206.04453); [ECVA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/7043_ECCV_2022_paper.php)
- Relevance to B: direct evidence for B's premise that a legend must be specified beyond its names (cf. the project's own legend-swap and definition-query results).

**TACS: Taxonomy Adaptive Cross-Domain Semantic Segmentation (Gong et al., ETH; ECCV 2022, LNCS 13694; arXiv 2109.04813) [abstract]**
- Unsupervised domain adaptation in which source and target taxonomies differ.
- Three settings: open taxonomy, coarse-to-fine, and implicitly overlapping.
- Uses uncertainty-rectified contrastive learning, bilateral mixed sampling, and *relabelling* to align label spaces, with a few target labels. — [ECVA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/4977_ECCV_2022_paper.php); [arXiv](https://arxiv.org/abs/2109.04813v3); [code](https://github.com/ETHRuiGong/TADA)
- Closeness to B: medium. It treats the coarse-to-fine and overlapping relations explicitly, but adapts to one target taxonomy by training. It does not switch legends.

**DynAlign (Sun, Gong, Nejjar, Fink, arXiv 2501.16410, Jan 2025) [abstract]**
- Unsupervised taxonomy alignment: foundation models map source categories to novel, finer or renamed target categories (example: "vehicle" → car / truck / bus).
- Supports "retraining or direct inference". — [arXiv](https://arxiv.org/abs/2501.16410)
- Closeness: medium. Foundation-model priors bridge taxonomies, but the target taxonomy is a name list.

**Detection analogues [abstract/snippet]**
- *Object Detection with a Unified Label Space from Multiple Datasets* (Zhao, Schulter, Sharma, Tsai, Chandraker, Wu, ECCV 2020) unifies label spaces for detection with partial annotations. — [arXiv](https://arxiv.org/pdf/2008.06614)
- *Simple Multi-Dataset Detection / UniDet* (Zhou, Koltun, Krähenbühl, CVPR 2022) shares one detector with dataset-specific outputs. arXiv v1 learned a unified taxonomy by 0-1 integer programming. It handles unseen datasets without fine-tuning. — [CVF](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Simple_Multi-Dataset_Detection_CVPR_2022_paper.html); [arXiv](https://arxiv.org/pdf/2102.13086)

**Other multi-dataset items cited by Ma et al. (names only, not read)**
- Masaki et al. 2021: dataset-specific heads;
- Wang et al., AAAI 2022: dataset-specific batch norm;
- Knowledge-distillation label unification, arXiv 2502.19177 (teacher pseudo-labels other datasets, with related taxonomies as constraints). — [Ma et al. HTML](https://arxiv.org/html/2407.10534v3); [arXiv 2502.19177](https://arxiv.org/html/2502.19177)

**Partial-label ancestor (medical): Shi, Xiao, Chen, Zhou, "Marginal loss and exclusion loss for partially supervised multi-organ segmentation" (Medical Image Analysis 2020/21; arXiv 2007.03868) [abstract]**
- In a partially labelled image, "background" is a merged label of the unlabelled organs plus true background.
- The marginal loss sums the probabilities of the classes the merged label can mean.
- The exclusion loss uses the fact that organs do not overlap. — [arXiv](https://arxiv.org/pdf/2007.03868)
- This is exactly B's "unannotated ≠ negative / parent = union of children" training signal, in 2020.

**Annotation-style conditioning (medical) [abstract/snippet]**
- A MELBA 2022 paper conditions one network on dataset identity (conditioned instance normalisation) so that it reproduces each dataset's annotation style. It shows adaptation to a modified protocol that ignores small lesions. — [MELBA](https://www.melba-journal.org/papers/2022:029.html)
- An ICLR 2023 paper conditions on "label style" (ISIC). — [arXiv 2303.15850](https://arxiv.org/pdf/2303.15850)
- Closeness: the *idea* of switching annotation conventions with one model exists. The condition is a dataset or style ID, not a legend specification, and there is no concept layer.

### Inferences
- Parts (1) and (3)'s union consistency are prior art: union-of-concepts with summed-probability partial-label loss (Bevandić 2022/2024; Shi 2020). Direction B cannot claim "parent = union of children" or "unannotated ≠ negative" as new; it must cite NLL+ and the marginal loss.
- Part (2) in its name-list form is prior art: LMSeg (ICLR 2023), plus open-vocabulary segmenters generally. What is not found anywhere:
  - a decoder that takes a *relational* legend (inclusion/exclusion, "vegetation excludes trees") or *support examples of the legend's convention*;
  - training on *synthetically generated legends* made from existing masks by merging, hiding and re-scoping.
- Uijlings et al. (ECCV 2022) is citable evidence that names do not determine label relations. This is the motivation for B's relational or example-based legend input.
- The multi-dataset papers all use an **exclusive** universal softmax over disjoint concepts. B's **non-exclusive** concept memberships (tree ⊂ vegetation as overlapping outputs) are closer to HSSN's multi-label hierarchy (Q2) and UniSeg's per-class BCE.
- The known risk from this literature: Bevandić's learnability condition says a concept that is always merged with a sibling in every legend cannot be learned. B's synthetic legends built from existing masks can only *coarsen or hide* the given classes. They cannot create concepts finer than the finest source mask, so "vegetation excludes trees" needs a source with tree and non-tree vegetation masked separately.

### Gaps
- WACV 2022 full text not read (403). The NLL+ description comes from the snippet and its IJCV successor.
- Not checked: whether any 2025-2026 MSeg successor conditions on a relational legend. Searches for "legend-conditioned", "annotation-protocol-conditioned" and "taxonomy-conditioned segmentation" found none. The citation graphs of MSeg and TACS were not walked exhaustively (no Semantic Scholar API call).
- HTSS "semantic atoms" detail unverified.

---

## Q2. Hierarchical and taxonomy-aware segmentation (HSSN, HIPIE, tree-constrained losses, open-vocabulary hierarchies)

### Takeaway
Hierarchy-respecting, multi-label pixel prediction (a pixel is both "tree" and "vegetation") is established:
- HSSN, CVPR 2022;
- remote-sensing descendants HieraRS 2025, SAHC 2025, HierU-Net.

In all of these the hierarchy is **one fixed tree** known at training time. None conditions on a different hierarchy per legend, or lets the same concept sit under different parents in different legends. Open-vocabulary hierarchical work (HIPIE, Semantic-SAM) is about *granularity* (part / object / scene), not about *legend conventions*.

### Cited Findings

**HSSN, Deep Hierarchical Semantic Segmentation (Li, Zhou, Wang, Li, Yang, CVPR 2022; arXiv 2203.14335) [abstract]**
- Hierarchical segmentation is posed as **pixel-wise multi-label classification**.
- A hierarchy-aware training objective makes predictions obey the class tree.
- Hierarchy-induced margin constraints shape the pixel embedding.
- Datasets: Mapillary Vistas 2.0, Cityscapes, LIP, PASCAL-Person-Part. — [arXiv](https://arxiv.org/abs/2203.14335)
- It reduces "mistake severity". — [arXiv PDF](https://arxiv.org/pdf/2203.14335)
- Closeness to B: **high on part (1)'s form** (non-exclusive memberships consistent with a tree). The tree is fixed, and there is no legend switching.

**HIPIE, Hierarchical Open-vocabulary Universal Image Segmentation (Wang, Li, Kallidromitis, Kato, Kozuka, Darrell, NeurIPS 2023; arXiv 2307.00764) [abstract]**
- Open-vocabulary segmentation at semantic, instance and part levels, with decoupled text-image fusion for things vs stuff.
- Over 40 datasets. — [arXiv](https://arxiv.org/abs/2307.00764)
- "Hierarchy" here means granularity (scene → object → part). Closeness to B: low-medium.

**Semantic-SAM (arXiv 2307.04767) [snippet]**
- Multi-granularity SAM: each prompt embedding stands for a semantic level. — [arXiv](https://arxiv.org/pdf/2307.04767)
- Low closeness (granularity, not legend).

**Hierarchical Open-vocabulary Part-object Segmentation with Knowledge-guided SAM (Machine Intelligence Research, 2025) [snippet]**
- A category-level knowledge graph of part-whole relations guides prompt generation for SAM.
- Evaluated on PartImageNet and PASCAL-Part. — [MIR](https://www.mi-research.net/en/article/doi/10.1007/s11633-025-1610-0)
- Closeness: an external ontology conditions the SAM prompts. This is part-whole only, not legend conventions.

**UniLSeg, Universal Segmentation at Arbitrary Granularity with Language Instruction (arXiv 2312.01623) [title/snippet only]** — [arXiv](https://arxiv.org/html/2312.01623v4)
- Granularity is chosen by a language instruction. Not read.

**Label conditioned segmentation, LCS (Ma, Lee, Sabuncu, MIDL 2022; arXiv 2203.10091) [abstract]**
- A single-channel output conditioned on a class-label input.
- It can output fine labels at inference after training on coarse labels. — [arXiv](https://arxiv.org/abs/2203.10091)
- Closeness: medium (a label-as-input decoder plus coarse-to-fine). Medical, no legend relations.

**Evaluation-side recognition of taxonomy conflicts in open-vocabulary segmentation [abstract/snippet]**
- *What Holds Back Open-Vocabulary Segmentation?* (arXiv 2508.04211) recommends unifying or precisely mapping label sets. — [arXiv](https://arxiv.org/html/2508.04211)
- OpenBench (arXiv 2506.16058) removes parent/child duplicate labels ("door" vs "double door"). — [arXiv](https://arxiv.org/pdf/2506.16058)
- Mask-wise, category-preserving evaluation with a confusion vocabulary graph (Birmingham 2025). — [PDF](https://pure-oai.bham.ac.uk/ws/portalfiles/portal/259769214/HuangQ2025Revisit.pdf)
- OpenLex3D (arXiv 2503.19764) uses tiered grading of synonyms and related labels. — [arXiv](https://arxiv.org/pdf/2503.19764)
- A training-free open-vocabulary segmentation evaluation protocol (arXiv 2612.14218) notes sensitivity to vocabulary ambiguity. — [arXiv](https://arxiv.org/pdf/2612.14218)
- These treat legend mismatch as an *evaluation* problem. None proposes a legend-conditioned decoder.

### Inferences
- B's concept-evidence output (non-exclusive, tree-consistent) is HSSN-style. The novelty would have to be:
  - that the hierarchy is *not fixed*;
  - that the same concepts are re-partitioned per legend at inference, from a specification or support examples.
- B should cite HSSN for the multi-label hierarchical formulation, and Bevandić / Shi for union-of-children losses.

### Gaps
- HSSN's exact loss formulas were not read (abstract only).
- No search was done on hyperbolic or box-embedding hierarchical segmentation (e.g. hyperbolic pixel embeddings), or on "ontology-conditioned" decoders outside part-whole.
- UniLSeg not read.

---

## Q3. Remote sensing: legend harmonisation, cross-taxonomy land-cover mapping, multi-dataset remote-sensing segmentation

### Takeaway
In remote sensing, legend harmonisation is mostly done *outside* the model:
- crosswalks or voting;
- LDA over class co-occurrence;
- maximum-concordance matching;
- the ISO 19144-2 Land Cover Meta-Language (LCML) as a standard way to describe legends.

Deep-learning work either (a) collapses all datasets into one fixed unified taxonomy (UniGeoSeg's 117 classes; consensus-fusion work), or (b) learns one fixed hierarchy (HieraRS, SAHC, HierU-Net, MTL-SCH).

HieraRS's TransLU is the closest: transfer to heterogeneous hierarchies with category expansion, read at abstract level only. No remote-sensing work found conditions a segmenter on a legend specification so that it can switch conventions at inference.

### Cited Findings

**Classical legend harmonisation [abstract/snippet]**
- Crosswalks assign harmonised classes by voting over source labels.
- Conflict example: Dynamic World puts rice paddies under flooded vegetation, while WorldCover puts them under cropland. — [IJGI review](https://doi.org/10.3390/ijgi14060235)
- Harmonising two products with fundamentally different legends loses detail. — [IJGI review](https://doi.org/10.3390/ijgi14060235)
- LDA over regional class co-occurrence produces a harmonised pixel label. — [ResearchGate](https://www.researchgate.net/publication/343238377_Land_cover_harmonization_using_Latent_Dirichlet_Allocation)
- A maximum-concordance algorithm reaches 81% agreement between Brazilian maps. — [DOAJ](https://doaj.org/article/c10dff7a6e804212b1b8efea073f5404)
- ISO 19144-2 (LCML) is proposed for standardising and comparing legends. — [review](https://www.researchgate.net/publication/317118193_The_Standardization_and_Harmonization_of_Land_Cover_Classification_Systems_towards_Harmonized_Datasets_A_Review)
- There is a Land Cover Legend Registry. — [ResearchGate](https://www.researchgate.net/publication/362021987_An_International_Library_for_Land_Cover_Legends_The_Land_Cover_Legend_Registry)
- Relevance: LCML is a machine-readable *relational legend specification*, exactly the kind of input B's decoder could consume. No paper found uses it to condition a neural decoder.

**HieraRS (Ai, Liu, Jiang, Gu; arXiv 2507.08741, v3 Mar 2026) [abstract]**
- A Bidirectional Hierarchical Consistency Constraint Mechanism (BHCCM) plugs into flat classifiers to give tree-consistent hierarchical land-cover / land-use predictions.
- TransLU, a dual-branch transfer with cross-domain knowledge sharing and semantic alignment, transfers to *heterogeneous hierarchies* (e.g. land cover → crop) with dynamic category expansion.
- New dataset: MM-5B. — [arXiv](https://arxiv.org/abs/2507.08741)
- Closeness to B: **medium-high in goal.** Transfer across hierarchies, but by training a transfer branch, not by conditioning on a legend. Mechanics unread.

**SAHC, Semantics-Aware Hierarchical Consensus Learning (arXiv 2510.04916; the PDF header says accepted to IEEE TGRS) [snippet]**
- One head per taxonomy level; predictions are projected to a common level and fused into a consensus distribution.
- Misaligned or heterogeneous taxonomies are explicitly *future work*. — [arXiv HTML](https://arxiv.org/html/2510.04916v3)

**HierU-Net (IEEE, 2024) [snippet]**
- Coarse-level output is fed to the fine level as a soft constraint. — [IEEE](https://ieeexplore.ieee.org/document/10466737/)

**MTL-SCH (Remote Sensing 17(14):2442, 2025) [snippet]**
- Multi-level land cover as multi-task learning with cross-level consistency. — [MDPI](https://doi.org/10.3390/rs17142442)

**Fusion of hierarchical class graphs for remote-sensing semantic segmentation (Information Fusion 2024) [snippet]**
- A three-layer class hierarchy. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253524001878)

**UniGeoSeg (arXiv 2511.23332) [snippet]**
- GeoSeg-1M merges several benchmarks with different encodings and class schemes into **117 standardised categories**, merging synonyms. — [arXiv HTML](https://arxiv.org/html/2511.23332v1)
- This is the "one fixed unified taxonomy" route.

**Unified Multi-Application Segmentation… Consensus-Based Probabilistic Fusion (Remote Sensing 18(19):3313) [snippet]**
- Maps datasets with disparate taxonomies to one unified label space, with consensus labels as loss weights.
- Notes that one class can split into several finer ones. — [MDPI](https://www.mdpi.com/2072-4292/18/19/3313)

**HS-OVSeg (Huang, Liu, Kang, Zhu; arXiv 2611.32518, 24 Nov 2026) [abstract]**
- LoRA-fine-tunes **SAM 3** on 20 remote-sensing datasets (scene, detection and segmentation labels).
- SAM 3 pseudo-labels are produced from class names and boxes.
- Evaluated on 5 held-out datasets; code on publication. — [arXiv](https://arxiv.org/abs/2611.32518)
- The abstract does not say how cross-dataset label conflicts are reconciled.
- **Closest in setting** (SAM 3, multi-dataset remote sensing). It must be cited and checked in full text: if it conditions on dataset-specific vocabularies, it overlaps B's setting.

**Weakly supervised fine-category land cover (Tong, Dong, Zhu; arXiv 2406.00891) [abstract]**
- Prototype-based pseudo-label rectification from coarse or sparse target labels; 10 cities.
- No legend mapping between products described. — [arXiv](https://arxiv.org/abs/2406.00891)

**CORINE level handling [snippet]**
- Models trained on the full CORINE range are evaluated per level; classes are grouped (44 → 14) for training. These are practical, fixed mappings. — [CEUR](https://ceur-ws.org/Vol-2844/ainst2.pdf); [MathWorks](https://www.mathworks.com/help/images/classify-land-cover-using-sentinel-2-multispectral-images.html)
- A Colombian CORINE effort reduced its legend from 55 to 25 classes, and legend design changed accuracy. — [MDPI](https://www.mdpi.com/2072-4292/18/10/1448)

### Inferences
- In remote sensing the gap is clearer than in natural images:
  - legend conflicts are documented (WorldCover vs Dynamic World);
  - relational legend languages exist (LCML);
  - deep models still bake in one taxonomy or one hierarchy.
- A remote-sensing Direction B could be framed as "LCML-style legend → decoder". It must cite HieraRS / TransLU and HS-OVSeg as closest, and read both in full first.
- LoveDA / Potsdam / Vaihingen / UAVid / DLRSD do give real legend conflicts to test on:
  - Potsdam/Vaihingen "low vegetation" vs "tree";
  - UAVid "vegetation" vs "tree";
  - catch-all "background" / "clutter".
- B's synthetic legends can only coarsen what these masks separate (see Q1 inference on learnability).

### Gaps
- HieraRS, SAHC and HS-OVSeg full texts not read: their exact taxonomy handling is unknown.
- No deep-learning paper found that *translates* between land-cover product legends (WorldCover ↔ Dynamic World ↔ CORINE) with a learned model. Absence is from ~5 searches, not a systematic review.
- RSE / ISPRS JPRS / TGRS were not searched journal by journal.

---

## Summary table: closeness to Direction B

| Work | Shared concepts | Union / partial-label loss | Legend as input at test | Relational legend (incl./excl.) | Synthetic legends | Non-exclusive concepts | Read |
|---|---|---|---|---|---|---|---|
| MSeg 2020 | fixed taxonomy (relabelled) | no | no | no | no | no | abstract |
| Bevandić WACV22 / BMVC22 / IJCV24 | disjoint universal classes | **yes (NLL+)** | no (fixed mapping) | via hand/auto mapping | no | no (softmax) | IJCV full method |
| Ma et al. NeurIPS24 | learned unified nodes | yes (many-to-one) | mapping search, no retrain | text descriptions → mapping | no | no | full method |
| LMSeg ICLR23 | text embeddings | no | **yes (class names)** | no | no | no | full method |
| UniSeg 2022 | unified space | conflict-aware BCE | no | no | no | per-class BCE | abstract |
| Uijlings ECCV22 | label relation discovery | n/a | n/a | relations discovered | no | n/a | abstract |
| TACS ECCV22 | n/a | relabelling | adapt by training | coarse-to-fine, overlap | no | no | abstract |
| DynAlign 2025 | foundation-model priors | no | names, inference | no | no | no | abstract |
| Shi et al. MedIA (marginal loss) | organ classes | **yes (marginal + exclusion)** | no | no | no | no | abstract |
| MELBA22 / ICLR23 label style | n/a | no | **style ID** | no | no | no | abstract |
| HSSN CVPR22 | fixed tree | tree loss | no | fixed tree | no | **yes (multi-label)** | abstract |
| HIPIE NeurIPS23 / Semantic-SAM | granularity levels | no | text | no | no | partly | abstract |
| HieraRS 2025 (TransLU) | fixed tree + transfer | consistency | transfer branch | heterogeneous hierarchies | no | hierarchical | abstract |
| HS-OVSeg 2026 (SAM 3, RS) | SAM 3 concepts | unknown | class names | unknown | no | SAM 3 per-word | abstract |

**What remains new for Direction B, as far as this search reaches:**
- (i) a decoder conditioned on a *relational* legend specification (inclusion/exclusion, LCML-like) or on *support examples of a convention*, rather than names or a dataset ID;
- (ii) training on *synthetically perturbed legends* derived from existing masks (merge, hide, re-scope, "unspecified");
- (iii) an evaluation of *switching to an unseen legend without refitting*, while concept knowledge is preserved;
- (iv) all of this on SAM 3 for remote-sensing land cover.

The union constraint, partial-label loss, multi-label hierarchy and name-conditioned decoding are prior art and must be cited (Bevandić 2022/2024, Shi 2020, HSSN, LMSeg, Ma et al. 2024).
