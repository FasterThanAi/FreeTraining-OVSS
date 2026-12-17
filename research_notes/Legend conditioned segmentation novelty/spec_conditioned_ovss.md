# Prior art for Direction B: segmentation conditioned on a class definition or legend, and scores that do not depend on the vocabulary (2021-2026)

Searched 17 Dec 2026, about 17 tool calls in total.

Verification levels used below:
- **[ABS]**: I read the arXiv abstract or abstract page this session.
- **[MTH]**: I also read the method text this session (the SAM 3 HTML, first 100k characters).
- **[SNIP]**: I saw only search-engine snippets.
- **[BG]**: I did not fetch it this session. The citation comes from background knowledge and must be checked before it is cited.

Full method sections were not read for most papers. Treat each "closeness" judgement as provisional until the full text has been read.

## 1. Definition- or attribute-conditioned segmentation, and referring segmentation with null targets or exclusion

### Takeaway
Replacing a class name with a richer text (attributes, LLM descriptions, a paragraph-long definition) is well established. Examples: AttrSeg (NeurIPS 2023); Yin et al. (IJCV), who use sentence embeddings of class descriptions specifically to merge datasets whose classes are defined differently; and training-free description averaging (ICCV 2025). Referring segmentation handles null and multi-target expressions (GRES, GSVA). Explicit negation is a known weakness, with 2026 datasets built for it.

No paper I found takes an explicit inclusion/exclusion legend ("vegetation includes / excludes trees") as an input that changes the partition at inference. In every case the description is used to make a class embedding more discriminative, not to state a convention.

### Cited findings
- **AttrSeg** (Ma, Yang, Ju, Zhang, Zhang, Wang; NeurIPS 2023) [ABS]:
  - It "decouple[s] class names into diverse attribute descriptions". Attributes come from an LLM for common categories and are labelled by hand for "human-invented" categories.
  - The attributes are then aggregated hierarchically, with a clustering module, into one global description that acts as the classifier.
  - The attributes are derived from the class name, not from a dataset's definition of the class. The abstract page does not say how the training works.
  - Source: [arXiv 2309.00096](https://arxiv.org/abs/2309.00096)
- **Yin, Liu, Shen, Sun, van den Hengel, "Scaling up Multi-domain Semantic Segmentation with Sentence Embeddings"** (IJCV; earlier title "The devil is in the labels: Semantic segmentation from sentences") [ABS]:
  - It replaces "each class label with a vector-valued embedding of a short paragraph that describes the class".
  - This lets datasets with different label sets and semantics be merged (over 2M images), with zero-shot results on 7 benchmarks.
  - The abstract page does not say whether the model can produce a chosen dataset's convention at test time.
  - Source: [arXiv 2202.02002](https://arxiv.org/abs/2202.02002)
- **Training-free class purification** (ICCV 2025) [SNIP]:
  - An LLM writes fine-grained descriptions for ambiguous classes, and the text feature is the average of 15 descriptions.
  - The authors report consistent gains.
  - Source: [CVF](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf)
- **Description noise** (arXiv 2408.00744) [SNIP]:
  - LLM descriptions (GPT-3.5, Llama-2) help alignment but add noise. For example, "four legs" appears in the descriptions of both cat and chair.
  - Source: [arXiv 2408.00744](https://arxiv.org/pdf/2408.00744)
- **Lineage** [SNIP + BG]:
  - The LLM-descriptor idea comes from Menon & Vondrick, "Visual classification via description from large language models" (ICLR 2023, arXiv 2210.07183, [BG]).
  - For detection: DesCo (NeurIPS 2023, arXiv 2306.14060, [BG]) and arXiv 2402.04630 [SNIP].
  - Snippet source: [search snippet via arXiv 2408.00744](https://arxiv.org/pdf/2408.00744)
- **ConceptBank, "Taming SAM3 in the Wild"** (arXiv 2602.06333) [SNIP]:
  - An LLM expands class names "only within the bounds of official label documentation" and must not add objects the documentation does not imply.
  - It uses the dataset's definition to choose synonym prompts for frozen SAM 3. This is the closest SAM 3 work to "definition as prompt", and the project already cites it.
  - Source: [arXiv 2602.06333](https://arxiv.org/pdf/2602.06333)
- **OVCamo** (ECCV 2024) [SNIP]:
  - Argues that existing segmentation labels cannot be reused as they are in the open-vocabulary setting, "due to semantic ambiguities from different annotation standards". Its examples are overly broad terms, mixed granularity and catch-all "other" classes.
  - This is a problem statement for Direction B, not a solution.
  - Source: [arXiv 2311.11241](https://arxiv.org/html/2311.11241)
- **GSVA** (Xia et al., CVPR 2024) [ABS]:
  - An MLLM reuses the [SEG] token for several targets and "learns to generate a [REJ] token to reject the null targets explicitly".
  - Negation is not discussed in the abstract.
  - Source: [arXiv 2312.10103](https://arxiv.org/abs/2312.10103)
- **GRES / gRefCOCO** (Liu, Ding, Jiang, CVPR 2023) [SNIP]:
  - An expression may refer to any number of objects, including none. A 2026 paper extends this to the GREx benchmarks.
  - Sources: [arXiv 2306.00968](https://www.arxiv.org/pdf/2306.00968); [arXiv 2601.05244](https://arxiv.org/html/2601.05244v1)
- **Negation in grounding** [SNIP]:
  - D-Negation / GOBL (March 2026) builds paired positive and negative descriptions and observes that grounding models "may ignore negation words".
  - Ref-Adv (2026) reports a negation ratio.
  - Sources: [arXiv 2603.12606](https://arxiv.org/html/2603.12606); [arXiv 2602.23898](https://arxiv.org/html/2602.23898v1)
- **LISA** (reasoning segmentation, CVPR 2024, arXiv 2308.00692) [BG]: an MLLM emits a [SEG] token for implicit queries. No legend or convention input.
- **Survey** [SNIP]: Ding et al.'s multimodal referring segmentation survey covers 600+ papers up to July 2025. Source: [arXiv 2508.00265](https://arxiv.org/html/2508.00265v2)

### Inferences
- "Definition instead of name" (our measured gain of at least +3 on frozen SAM 3) is prior-art territory:
  - Yin et al. use descriptions to reconcile differing dataset definitions;
  - AttrSeg uses attributes;
  - ConceptBank uses documentation-bounded synonyms on SAM 3 itself.

  The measurement is ours, but the idea is not new.
- Referring segmentation gives the "null target" and "multi-target" pieces. It does not give convention-level rules ("X includes Y") that change other classes' masks. Negation is an acknowledged failure mode, which supports the motivation for an explicit structured legend over free text.

### Gaps
- I found no paper with "segment anything with text definitions" as an explicit legend-rule input. I did not do a dedicated search for "definition-conditioned segmentation" on Semantic Scholar.
- AttrSeg's and Yin et al.'s training details were not read: abstract only.

## 2. Calibration and scores that do not depend on the vocabulary

### Takeaway
"Calibrate Once, Grow the Vocabulary" (arXiv 2611.20715, Nov 2026) shows that open-vocabulary segmenters' scores depend on the other requested names. The causes it names are pruning, cross-label attention and vocabulary normalisation. It fixes this without training by scoring each name against a fixed reference bank. This is the closest prior art to Direction B's component (1), concept evidence that does not depend on the vocabulary. It covers names only: no definitions, no overlap or hierarchy, no conversion to a legend's partition.

SAM 3 already scores each concept query on its own (per-query logit × a per-concept presence score).

### Cited findings
- **Munim, Saiem, Adnan, "Calibrate Once, Grow the Vocabulary: Candidate-Independent Scores for Conformal Risk Control in Open-Vocabulary Segmentation"** (arXiv 2611.20715, 16 Nov 2026) [ABS]:
  - The problem: a conformal threshold calibrated for 10% risk with 150 ADE20K names reaches up to 15.4% risk with 845 names (CAT-Seg). SED's prediction sets grow instead.
  - The cause: pruning, cross-label attention and vocabulary normalisation make each label's score depend on the other labels.
  - The fix: score against a fixed reference bank of names. With it, the target is met at every vocabulary size tested, on 3 benchmarks and 5 segmenters. At α = 10% this costs at most one more label per pixel.
  - It also bounds the miss rate of added names, and makes Grounding DINO inference about 6× faster.
  - It does not address definitions, overlap, hierarchy or legend partitions.
  - Source: [arXiv 2611.20715](https://arxiv.org/abs/2611.20715)
- **SAM 3** (Carion et al., arXiv 2511.16719; ICLR 2026 per the project record) [MTH]:
  - A concept prompt is a noun phrase, image exemplars, or both. Each exemplar is "a pair—a bounding box and an associated binary label (positive or negative)".
  - A "learned global presence token" predicts whether the concept is present. Proposal queries solve p(match | NP present), and each query's final score is its own score × the presence score.
  - Negative exemplars can remove false positives and suppress similar objects. The paper warns that exemplars must stay consistent with the category definition, otherwise behaviour is undefined.
  - Ambiguity is handled in evaluation (three expert annotations per phrase, "oracle" scoring against all of them) and in data curation (ambiguous phrases are rejected). An ambiguity module is mentioned for Appendix C.2, which I did not read.
  - Source: [arXiv 2511.16719 HTML](https://arxiv.org/html/2511.16719)
- **Yan, "Text Alone Predicts Which Classes a Segmentation Readout Keeps"** (arXiv 2611.11926) [SNIP; the project read its full text on 3 Dec]:
  - Training with some classes ignored collapses them into near labelled neighbours.
  - This is relevant to Direction B's goal of keeping concept knowledge while switching conventions.
  - Source: [arXiv 2611.11926](https://arxiv.org/pdf/2611.11926)

### Inferences
- Direction B's claim of "vocabulary-independent concept evidence" has to be stated against 2611.20715, which already names the dependence problem and fixes it without training, and against SAM 3's per-concept presence scoring.
- What could still be new is evidence with **overlapping memberships** (tree ⊂ vegetation) and consistency between a parent and its children, followed by a **learned** conversion to a partition. 2611.20715 produces prediction sets, not a legend-specified mutually exclusive map.

### Gaps
- The method section of 2611.20715 was not read, so the reference-bank construction is unverified. The abstract does not say whether it treats overlapping names.
- I did not search OWL-ViT's sigmoid scoring specifically ([BG]: OWL-ViT, arXiv 2205.06230, uses per-query sigmoid).

## 3. Models conditioned on the label set or dataset taxonomy at inference

### Takeaway
Conditioning a decoder on the requested label set or the dataset is established:
- LMSeg (ICLR 2023) uses text embeddings plus category-guided decoding per dataset taxonomy;
- LSeg, X-Decoder, OpenSeeD and OneFormer take arbitrary label sets or task tokens [BG];
- TACS and DynAlign (2025) map between inconsistent taxonomies (coarse-to-fine, overlapping, renamed classes), DynAlign without manual annotation;
- "label style" conditioning exists for annotation-style differences in medical segmentation.

Taxonomy-adaptive segmentation is the closest problem framing to "switching annotation conventions". It works through mappings or retraining, not through an explicit inclusion/exclusion legend or support examples given to one decoder.

### Cited findings
- **LMSeg** (Zhou et al., ICLR 2023) [SNIP]:
  - Replaces one-hot labels with text embeddings of category names in a shared space.
  - A category-guided decoding module routes predictions to each dataset's own taxonomy, so no relabelling is needed.
  - Also handles incomplete annotation in multi-dataset training.
  - Sources: [OpenReview](https://openreview.net/forum?id=P44WPn1_aJV); [arXiv 2302.13495](https://arxiv.org/html/2302.13495)
- **TACS** (Gong et al.) [SNIP]:
  - Formalises cross-domain segmentation with inconsistent taxonomies (coarse-to-fine, overlapping).
  - Uses relabelling during training, so it is not zero-training.
  - Source: [arXiv 2109.04813](https://arxiv.org/pdf/2109.04813)
- **DynAlign** (Sun, Gong, Nejjar, Fink) [ABS]:
  - Uses foundation-model priors to align source categories with novel, finer or renamed target categories (e.g. vehicle → {car, truck, bus}).
  - No manual annotation. New taxonomies are handled "through model retraining or direct inference".
  - GTA → Mapillary and GTA → IDD.
  - The arXiv page lists no venue; the search result shows an ICLR 2025 proceedings PDF.
  - Sources: [arXiv 2501.16410](https://arxiv.org/abs/2501.16410); [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/c23fdcb9f8e28af705a87de1375a705c-Paper-Conference.pdf)
- **"Learning Semantic Segmentation from Multiple Datasets with Label Shifts"** (ECCV 2022) [SNIP title only]. Source: [ECVA](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880019.pdf)
- **Label-style conditioning** (ICLR 2023, arXiv 2303.15850) [SNIP]:
  - Conditions a segmentation uncertainty model on label style when annotations differ in style.
  - Keeping every style in one conditioned model beats dropping the weaker ones.
  - This is the conditioning idea ("which convention") applied to boundary style, not to semantic inclusion.
  - Title from memory [BG]: "That Label's Got Style" (Zepf et al.); verify.
  - Source: [arXiv 2303.15850](https://arxiv.org/pdf/2303.15850)
- **Hierarchy and overlap** [SNIP]:
  - CitySeg (3D) models labels as a tree with a hinge loss between siblings.
  - An open-vocabulary detection paper (arXiv 2604.23344) scores agreement across class, super-category and sub-category.
  - Open-vocabulary part segmentation segments top-down inside each parent region.
  - Nothing found combines overlapping concept sets, a parent = union-of-children constraint and a partition specified by a legend.
  - Sources: [CitySeg arXiv 2508.09470](https://arxiv.org/pdf/2508.09470); [arXiv 2604.23344](https://arxiv.org/html/2604.23344)
- **Not fetched [BG]**:
  - LSeg (ICLR 2022, arXiv 2201.03546): arbitrary label sets at test time through text embeddings, softmax over the given set.
  - X-Decoder (CVPR 2023, arXiv 2212.11270) and OpenSeeD (ICCV 2023, arXiv 2303.08131): generalised decoding over given vocabularies.
  - OneFormer (CVPR 2023, arXiv 2211.06220): a task token chooses semantic, instance or panoptic.
  - HIPIE (NeurIPS 2023, arXiv 2307.00764): hierarchical, open-vocabulary, part to whole.
  - None of these takes an inclusion/exclusion rule.

### Inferences
- "A decoder conditioned on the label set" is not new (LSeg, LMSeg). "Switching taxonomies without retraining" is the stated aim of DynAlign.
- Direction B differs by:
  - (a) an explicit **legend specification** with inclusion/exclusion and an "unspecified" state, not just a list of names;
  - (b) training with **synthetic legends** made from existing masks (merges, hidden labels, changed inclusion) — I found no prior paper that does this, though searches were not exhaustive;
  - (c) parent = union-of-children consistency on concept evidence that does not depend on the vocabulary.

  Training with synthetic merges and hidden labels is closest to "relabelling" in TACS and to the partial-label and incomplete-annotation handling in LMSeg. A reviewer would raise both.

### Gaps
- Full texts of LMSeg, TACS and DynAlign were not read, so I do not know whether any of them trains with randomly merged or hidden classes.
- I did not search for "random label merging augmentation" or "class-set randomisation" in segmentation training specifically. This is the main remaining novelty risk for component (b).

## 4. Remote sensing: description- or legend-aware open-vocabulary segmentation, and benchmarks that define the same word differently

### Takeaway
Remote-sensing open-vocabulary work uses richer class text, for three reasons:
- transfer across label sets: TACOSS (ISPRS 2025);
- fixing synonym ambiguity: KG-OVRSeg's knowledge graph (ISPRS 2025);
- fixing over-similar name embeddings: HG-RSOVSSeg (Remote Sensing 2026).

MVT (2025) aligns land-cover tagging to standardised taxonomies. None conditions on an inclusion/exclusion legend or resolves "vegetation includes trees vs not" at inference.

### Cited findings
- **TACOSS**, Zermatten, Castillo-Navarro, Marcos, Tuia, "Learning transferable land cover semantics for open vocabulary interactions with remote sensing images" (ISPRS J., Feb 2025) [SNIP; ScienceDirect returned 403]:
  - A text encoder plus a visual encoder trained with supervised contrastive learning.
  - It compares text encoders and label representations for land-cover semantics that transfer, and it can move between label sets.
  - Snippets say several description phrasings per class are sampled during training.
  - The earlier IGARSS 2023 version ("Text as a Richer Source of Supervision...") works on Swiss 50 cm aerial data.
  - Sources: [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0924271625000061); [EPFL Infoscience](https://infoscience.epfl.ch/handle/20.500.14299/246472); [IGARSS version](https://javi-castillo.github.io/publication/zermatten-text-2023)
- **KG-OVRSeg** (ISPRS J. 2025) [SNIP]:
  - Builds class embeddings from a land-cover knowledge graph, because synonymous names (pasture / rangeland) give mismatched embeddings.
  - This is the closest remote-sensing work to "different benchmarks name the same thing differently". It handles synonyms, not inclusion.
  - Source: [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0924271625004666)
- **HG-RSOVSSeg** (Remote Sens. 18:213, 2026) [SNIP]: hierarchical guidance, motivated by class-name embeddings that are too similar. Source: [DOI](https://doi.org/10.3390/rs18020213)
- **MVT** (arXiv 2509.18693) [SNIP]: SAM 2 masks plus fine-tuned MLLMs that assign labels and descriptions following standardised land-use taxonomies. Source: [arXiv 2509.18693](https://arxiv.org/pdf/2509.18693)
- **TerraMesh-Masks** (ETH MSc thesis, 2026) [SNIP]:
  - An LLM generates class labels conditioned on region and land-cover prevalence, plus synonyms.
  - Source: [ETH](https://ethz.ch/content/dam/ethz/special-interest/baug/igp/photogrammetry-remote-sensing-dam/documents/pdf/Student_Theses/2026/ma_thesis_devimeux.pdf)
- **Other remote-sensing work** [SNIP]: an annotation-free remote-sensing open-vocabulary segmentation paper (arXiv 2508.18067); a BMVC 2025 MVEO workshop paper.
  - Sources: [arXiv 2508.18067](https://arxiv.org/pdf/2508.18067); [BMVC MVEO](https://bmva-archive.org.uk/bmvc/2025/assets/workshops/MVEO/Paper_9/paper.pdf)
- **Already in the project record, not re-read here**: SegEarth-OV, SkySense-O, GSNet and RSKT-Seg use class names or prompt ensembles, not legends [BG]. ConceptBank (above) uses label documentation on LoveDA, Potsdam and Vaihingen.

### Inferences
- In remote sensing, the gap is specifically the "same word, different benchmark definition" problem framed as an **input** (a legend) rather than as a synonym or embedding fix.
- Our own legend-swap and definition-query measurements (UAVid definitions; merged classes) are the empirical motivation. ConceptBank and TACOSS are the citations a reviewer would expect.

### Gaps
- TACOSS full text was not accessible (403), so I could not confirm whether it evaluates label sets that merge or exclude classes.
- I did not read the GSNet or SkySense-O texts this session.

## 5. In-context and example-based specification (support masks as a legend)

### Takeaway
Defining a class by example masks is established:
- SegGPT, with random colour mapping per sample and in-context prompt tuning;
- Painter, PerSAM [BG];
- SAM 3, with positive and negative box exemplars;
- retrieval-based few-example open-vocabulary segmentation (arXiv 2602.23339), where classes are given at test time by name or by a few annotated images.

SAM 3's negative exemplars are the closest existing mechanism for "exclude these instances", but they are instance-level boxes for one concept, not a rule between classes.

### Cited findings
- **SegGPT** (Wang et al., ICCV 2023, arXiv 2304.03284) [SNIP]:
  - Training is "an in-context coloring problem with random color mapping for each data sample", so it colours targets "only according to the context".
  - In-context prompt tuning optimises only the context image tensor, with the model frozen.
  - Source: [arXiv 2304.03284](https://arxiv.org/pdf/2304.03284)
- **SAM 3 exemplars** [MTH]: as in section 2. Negative exemplars suppress similar objects, and exemplars must be consistent with the category definition. Source: [arXiv 2511.16719 HTML](https://arxiv.org/html/2511.16719)
- **Retrieve and Segment** (arXiv 2602.23339) [SNIP]: each pixel is assigned to one class from a set "arbitrary and defined at test time", given by name or by a few annotated images. Source: [arXiv 2602.23339](https://arxiv.org/pdf/2602.23339)
- **Unverified (reference lists or titles only)** [SNIP]:
  - "Toward Robust In-Context Segmentation via Concept Guidance" (arXiv 2606.28149);
  - SetCon, "Open-Ended Referring Segmentation via Set-Level Concept Prediction" (arXiv 2605.20110).
  - Sources: [arXiv 2606.28149](https://arxiv.org/pdf/2606.28149); [arXiv 2605.20110](https://arxiv.org/pdf/2605.20110)
- **[BG]**:
  - Painter (CVPR 2023, arXiv 2212.02499);
  - PerSAM (ICLR 2024, arXiv 2305.03048), one-shot personalisation of SAM;
  - visual-support few-shot SAM 3 papers (Tsai et al., Bai and Ni, Dabaja and Celik), already read by the project on 14 Nov.

### Inferences
- "Support examples as a legend" is covered by in-context segmentation. Its random colour mapping already forces the model to read the convention from context, which is the closest analogue to training with synthetic legends.
- A Direction B claim would need to show what in-context methods do not:
  - explicit textual inclusion/exclusion;
  - the "unspecified" state;
  - parent/child consistency;
  - concept knowledge kept after switching.

  The last of these is where our fine-tuning measurements (specification absorbed by fine-tuning; −10 on never-labelled classes) point.

### Gaps
- I did not read SegGPT's method on whether it supports overlapping or hierarchical class sets.
- The two 2026 in-context papers are unverified.
- A dedicated search for "convention-switching" or "legend-conditioned" segmentation in 2026 found nothing. Absence in my searches is not proof of absence.

## Overall novelty assessment of Direction B (inference from the above)

**Not new, prior art exists:**

| Direction B component | Prior art |
|---|---|
| Descriptions or definitions as class conditioning | Yin et al. IJCV; AttrSeg; ConceptBank; TACOSS |
| Label-set-conditioned decoding | LSeg; LMSeg |
| Taxonomy switching | TACS; DynAlign |
| Scores that do not depend on the vocabulary | 2611.20715; SAM 3 presence scoring |
| Example-defined classes, including negatives | SegGPT; SAM 3 exemplars |
| Null targets | GRES; GSVA |
| Conditioning on annotation style | arXiv 2303.15850 |

**Not found in these searches, so a candidate for something new (verify):**

- an **explicit structured legend** (inclusion/exclusion rules plus an "unspecified" state) consumed by one decoder that turns overlapping concept evidence into a mutually exclusive map;
- **training with synthetic legends** (random merges, hidden labels, flipped inclusion) generated from existing masks, with parent = union-of-children consistency;
- a **measured claim** that convention switching keeps concept knowledge where fine-tuning erases it, which our spec-FT result (F1-F6) motivates.

The main risks are LMSeg, TACS and DynAlign internals (unread) and any 2025-2026 "class-set randomisation" training paper that these searches did not reach.
