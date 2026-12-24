# Prior art for "Direction B": legend-conditioned land-cover segmentation with foundation models (RS and SAM 3, 2024-2026)

Search date: 17 Dec 2026. About 30 web searches and fetches. **Reading depth is marked per item.**
- [abs] = arXiv abstract page only.
- [html-part] = the HTML full text was read in part by a fetch model (method sections, not every table).
- [search] = search-engine summary only; the primary source was not opened.

Repo items already read in full (ConceptBank 2602.06333, Yan 2611.11926, TAG 2610.14651, ActiveSAM, CoCo-SAM3, the
SAM 3 few-shot papers) are in `docs/CONCEPTBANK.md`, `docs/NOVELTY_ROUND3.md`, `docs/PRIOR_ART_CONTINUAL.md` and
`docs/LIT_REVIEW_GAPS_2026-12.md`. They are referred to here only where they bear on Direction B.

Direction B in one line: (1) vocabulary-independent, overlapping concept evidence, plus (2) a decoder that is
conditioned on a legend (a written specification or examples) and outputs that legend's exclusive map. The decoder is
trained on synthetic legends made from existing masks (merge, hide, include/exclude, "unspecified", parent = union of
children), so one model can switch conventions (LoveDA / Potsdam / UAVid) without being refitted.

## Q1. Remote-sensing OV / foundation segmentation that handles several datasets with different legends jointly

### Takeaway
Several 2025-2026 RS works train one text-conditioned model over many datasets with different legends: LandSegmenter,
HS-OVSeg, Pi-Seg/GlobalRSOV95K, GeoBanana and HieraRS. All of them make the legends agree **before training**, by
renaming classes, cleaning synonyms, merging indistinguishable classes or crosswalking to one taxonomy. At inference the
user's class list becomes text queries. **None found treats the annotation convention itself (what a class includes or
excludes, what is merged, what is unspecified) as an input to condition on, and none trains on synthetic legend
transformations.** The closest RS work, LandSegmenter, lists hierarchical LULC semantics as future work.

### Cited Findings
- **LandSegmenter** (Liu, Huang, Zhu, TUM; arXiv 2511.08156, Nov 2025; also ISPRS J. Photogramm. 2026,
  S0924271626002406) [html-part]:
  - Model: SAM 2 with an RS adapter; GeoRSCLIP's text encoder replaces SAM 2's geometric prompter.
  - Training data: the LAS dataset. OpenEarthMap and DynamicEarthNet plus weak labels from six LULC products (Iran,
    GHSL, WorldCover, NLCD, USFS, SBTN), with "varied class systems (coarse to fine, LC and LU categories)".
  - Harmonisation: "We harmonized these diverse class systems and applied the renaming trick to augment the text
    corpus."
  - Output: predictions are class-wise before the softmax (CE + Dice plus per-class binary BCE / BDice). The user picks
    the category set through text prompts at inference.
  - Hierarchy is left open: future work is to "balance hierarchical semantics" and "improve its understanding of
    hierarchical LULC semantics".
  - Zero-shot tests: Potsdam, LoveDA, NYC, Dynamic World, OSM, MultiSenGe.
  - Sources: [arXiv](https://arxiv.org/abs/2511.08156); [ISPRS JPRS](https://www.sciencedirect.com/science/article/pii/S0924271626002406).
    The ScienceDirect page returned 403. Its legend summary comes from a search snippet: "semantic harmonization …
    at the prompt level via the renaming trick … maps for user-defined category sets".
- **HS-OVSeg** (Huang, Liu, Kang, Zhu; arXiv 2611.32518, 24 Nov 2026) [abs]:
  - SAM 3 with LoRA, trained jointly on 20 RS datasets (3 scene-classification, 4 detection, 13 segmentation).
  - SAM 3 makes pixel pseudo-labels from scene- and object-level class names.
  - It beats RS OVSS models on the 20 training datasets and on 5 held-out ones.
  - The abstract does not say how conflicting class names or definitions are merged; no hierarchy or legend handling
    is mentioned.
  - It is the nearest "multi-dataset SAM 3 adaptation" paper and the same group as LandSegmenter.
  - [arXiv](https://arxiv.org/abs/2611.32518)
- **Pi-Seg / GlobalRSOV95K** (Li et al.; arXiv 2604.15652 v3, Oct 2026) [html-part]:
  - Builds a 35-category training set and a multi-source benchmark (>170K images, 122 categories).
  - It cleans names before training: removes redundant synonyms, merges visually indistinguishable labels, and keeps
    categories with enough visual evidence. Its reason: the class name is the query, so inconsistent names give
    inconsistent supervision.
  - The unified protocol uses one shared category mapping with the prompt "a photo of {class}".
  - It has no mechanism for a dataset-specific convention.
  - [arXiv HTML](https://arxiv.org/html/2604.15652)
- **GeoBanana** (Ou, Li, Li, Zhang; arXiv 2612.20380, 13 Dec 2026) [html-part]:
  - A generative unified RS perception model on 16 datasets (195,968 instruction-response pairs).
  - Segmentation is output as an RGB map plus a text legend. Category tasks take "an instruction listing the source
    categories"; in RL rollouts the legend is fixed.
  - Each source keeps its own class set (LoveDA 7, UAVid 8, VDD 7, DeepGlobe 6).
  - It does not discuss conflicts between datasets' class definitions or a dataset tag. The only related remark is a
    VDD rooftop structure labelled "other".
  - The word "legend" here means the output colour key, not a convention specification.
  - [arXiv HTML](https://arxiv.org/html/2612.20380)
- **HieraRS** (Ai, Liu, Jiang, Gu; arXiv 2507.08741 v3, Mar 2026) [abs]:
  - Hierarchical LCLU segmentation with a bidirectional hierarchical consistency constraint, plus TransLU.
  - TransLU transfers LCLU models to tasks with *different tree-structured hierarchies* (for example LCLU → crops),
    with "dynamic category expansion".
  - It is closed-set (fixed trees, transfer by fine-tuning), not conditioned on a legend at inference.
  - [arXiv](https://arxiv.org/abs/2507.08741)
- **SkySense-O** (Zhu et al., CVPR 2025) [search]: open-world RS interpretation, tuned on Sky-SA (35K images, 1,763
  categories). As quoted by SegEarth-OV3: LoveDA 38.3, Potsdam 54.1, Vaihingen 51.6. It has no convention
  conditioning. [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Zhu_SkySense-O_Towards_Open-World_Remote_Sensing_Interpretation_with_Vision-Centric_Visual-Language_Modeling_CVPR_2025_paper.html)
- **Consensus-based probabilistic fusion** (Remote Sensing 18(19):3313, 2026) [search]:
  - Trains one model per dataset, then uses their predicted probabilities to reconcile the taxonomies into a single
    training set.
  - Data: OpenEarthMap, FLAIR, KOMPSAT.
  - Output is one unified legend, not a switchable one.
  - [MDPI](https://www.mdpi.com/2072-4292/18/19/3313)
- **Pearl River Delta VHR mapping** (Remote Sens. 18(6):897, 2026) [search]: a hand-made crosswalk table maps an
  8-class scheme onto Globe230k, OpenEarthMap, LoveDA, WHDLD and DLRSD labels. This is manual legend reconciliation.
  [MDPI](https://www.mdpi.com/2072-4292/18/6/897)
- **"Towards OV RS segmentation"** (LandDiscover50K, arXiv 2412.19492) [search]: says "the definition of 'background'
  varies across [datasets]", so it removes the background class from the gradient during training.
  [arXiv](https://arxiv.org/pdf/2412.19492)
- **PhraseSAM** (arXiv 2611.36989; frozen SAM 3, training-free) [search]: notes that open water is in the background
  phrase set in UDD5 but is a foreground class in VDD. This is a convention conflict, handled per dataset by phrase
  lists. [arXiv](https://arxiv.org/html/2611.36989)
- **Legend harmonisation in GIS** (IJGI 14:235, 2025 review) [search]:
  - Different nomenclatures are a key obstacle; the review calls for "machine-readable ontological frameworks".
  - Crosswalks give each target class votes from the source labels, with hard or soft association.
  - A 2022 IJGIS CNN translates one LULC map into another nomenclature without imagery.
  - [IJGI](https://doi.org/10.3390/ijgi14060235); [IJGIS](https://www.tandfonline.com/doi/pdf/10.1080/13658816.2022.2120996)
- **RS reasoning / referring segmentation** (SegEarth-R1, arXiv 2504.09644; GeoGround; GeoReason 2610.23416; GRASP
  2508.17102) [search]:
  - These are LLM-driven, one target per implicit query (EarthReason: 5,434 masks, >30K question-answer pairs).
  - They produce no multi-class exclusive map under a stated convention.
  - RSRefSeg was not found by search.
  - [SegEarth-R1](https://arxiv.org/abs/2504.09644)

### Inferences
- In RS the standard answer to legend mismatch is **harmonise, then query by name**. A legend is a list of names; the
  convention behind each name is erased (renaming, merging) or crosswalked by hand.
- No RS paper found trains with synthetic legend transformations. None evaluates one image set under several
  conventions, or treats "unspecified" / parent = union as first-class legend operations.
- The real threat is engineering, not concept. HS-OVSeg and LandSegmenter (same TUM group) already train one SAM 2/3
  model over many legends with class-name queries. A reviewer will ask why "LandSegmenter with definitions as prompts"
  is not Direction B. The answer must be the convention operations and the switch test on the same images; text
  conditioning alone is not new.

#### Overall closeness ranking (most to least threatening for Direction B's novelty)

| # | work | what overlaps | what remains new for B |
|---|---|---|---|
| 1 | CASE / CPA (Tsai, Lin, Wang; arXiv 2610.39396, ACCV 2026) [abs] | SAM 3 + LoRA trained so that positive/negative exemplars specify **union, exclusion, isolation** (also by attribute); built from COCO/PACO by set operations on masks ("supercategory minus excluded") | B's synthetic legends are the same idea (set operations on existing masks to make specifications). CASE is single-concept, binary, natural images, exemplar-only; B is a multi-class **exclusive map**, a whole legend at once, text **and** examples, an "unspecified" state, RS conventions |
| 2 | LandSegmenter (2511.08156) / HS-OVSeg (2611.32518) | one SAM-family model over many RS legends, user-chosen class set by text | they harmonise legends; no convention conditioning, no hierarchy (stated as future work), no switch test on the same images |
| 3 | RESI (arXiv 2409.09893), LMSeg (ICLR 2023), automated label unification (NeurIPS 2024), UniSeg-type label-shift training (ECCV 2022) | multi-dataset segmentation with conflicting label spaces; **label-space-specific query embeddings** (RESI) = conditioning on which dataset's convention | conditioned on a dataset *identity* seen in training, not on an explicit legend; natural images; no synthetic legends, no new conventions at test time |
| 4 | Medical: Nichyporuk et al. (dataset-conditioned norm, MELBA 2022), DoDNet / CLIP-driven Universal Model, Chen et al. CVPR 2024, ProSona (2511.08046) | conditioning one network on annotation style / task / text to resolve conflicting conventions | style is a learned ID or latent, not a specification; binary organ/lesion masks; no legend algebra |
| 5 | HieraRS (2507.08741) | transfers LCLU models to other hierarchies | needs fine-tuning per hierarchy; no inference-time legend |
| 6 | SAM 3 paper's ambiguity treatment; ConceptBank; ProC-SAM3 / PhraseSAM | name-level fixes for "what counts as X" | no decoder that reads a specification |

### Gaps
- LandSegmenter's appendix (exact renamed prompts, whether overlapping classes are kept as multi-label) was not read:
  the ScienceDirect page returned 403 and the arXiv HTML past 100K characters was not fetched.
- HS-OVSeg: only the abstract. How it merges 20 datasets' class names is unknown.
- The HG-RSOVSSeg ("hierarchical guidance" RS OVSS) was seen only as a ResearchGate citation; not verified.
- No search was run on OpenEarthSensing, GeoRSCLIP/SkyCLIP segmentation heads, EarthGPT/GeoChat, Dynamic World /
  WorldCover deep harmonisation, or TerraMesh-Masks' 200+-class taxonomy policy.

## Q2. SAM 3 work (2025-2026) on concept definitions, ambiguity, exemplars vs text, "what counts as X"

### Takeaway
SAM 3 itself declares the problem out of scope:
- it says "all prompts must be consistent in their category definition, or the model's behavior is undefined";
- it handles ambiguity through three-expert test annotations, oracle scoring and three output masks.

Follow-up work either:
- rewrites or expands the text (ConceptBank, ProC-SAM3, PhraseSAM, CoCo-SAM3); or
- trains SAM 3 to read positive and negative exemplars as a set specification (CASE / CPA: the closest single work to
  Direction B).

None conditions SAM 3 on a multi-class legend that outputs an exclusive map.

### Cited Findings
- **SAM 3** (arXiv 2511.16719 v2; ICLR 2026) [html-part, first 100K characters]:
  - Sources of ambiguity: polysemy, vague phrases, and "boundary ambiguity (whether 'mirror' includes the frame)".
  - Mitigation, as stated: "setting a clear definition of all the classes of interest", three expert annotations per
    noun phrase on SA-Co/Gold with oracle accuracy, data guidelines in which "annotators may reject ungroundable or
    ambiguous phrases", and three output masks per tracked object.
  - Rule: "All prompts must be consistent in their category definition, or the model's behavior is undefined". If a
    text concept is wrong, "the text prompt should be updated" rather than refined with exemplars (fish / tail
    example).
  - Appendix C.2 (ambiguity module) and E.3 (oracle metric) were not read.
  - [arXiv](https://arxiv.org/html/2511.16719v2)
- **CASE / Concept Prompt Adaptation** (Tsai, Lin, Wang; arXiv 2610.39396, 29 Oct 2026, ACCV 2026) [abs + search]:
  - Defines "Specified Visual Prompt Segmentation": positive exemplars say what to include, negative ones what to
    exclude.
  - Finds that frozen SAM 3 "does not reliably treat negative prompts as exclusion cues".
  - Trains a LoRA (CPA) so that SAM 3 reads them.
  - The benchmark is built from COCO/PACO by set operations: exclusion, isolation, union, attribute exclusion /
    isolation / union.
  - SuperEx targets are the "union of the supercategory's instances minus the excluded category".
  - Text-only "[supercategory] except [excluded]" reaches 5.79 mIoU (search summary).
  - Check against the repo: this may be the "Tsai et al." already cited in the equal-label paper; verify.
  - [arXiv](https://arxiv.org/abs/2610.39396)
- **ProC-SAM3** (arXiv 2606.21863, GRSL 2026) [search]: "a single class-name prompt provides insufficient semantic
  coverage" for RS categories; it builds a calibrated prompt pool. [arXiv](https://arxiv.org/html/2606.21863)
- **Reference inversion for cross-domain few-shot** (arXiv 2611.04084) [search]: SAM 3's predictions "depend critically
  on how its textual prompt represents the target category"; it inverts reference images into text conditioning.
  [arXiv](https://arxiv.org/pdf/2611.04084)
- **PhraseSAM** (2611.36989) [search]: per-dataset background phrase sets. **"What the Background Hides"**
  (2611.28966, CLIP) [search]: per-dataset background word lists and thresholds are "rarely documented or unified";
  removing conflicting background words gives +1.3 mIoU. [PhraseSAM](https://arxiv.org/html/2611.36989);
  [Background](https://arxiv.org/pdf/2611.28966)
- Already in the repo (read): ConceptBank (2602.06333, label-weighted synonym prompts on frozen SAM 3); Yan
  (2611.11926: training with some classes ignored collapses them into near labelled neighbours); TAG (2610.14651).
  See `docs/CONCEPTBANK.md`, `docs/PRIOR_ART_CONTINUAL.md`.

### Inferences
- The SAM 3 authors treat definitions as fixed by annotation guidelines. A model that **takes the definition as an
  input** is the direction their own "undefined behaviour" sentence leaves open.
- CASE already shows the recipe of B's component (2) for one concept: set operations on existing masks to synthesise
  specifications, then LoRA on SAM 3 so it obeys them.
- What CASE does not do, and B must claim:
  - several classes competing for each pixel (an exclusive map);
  - a whole legend as one condition;
  - text definitions as well as exemplars;
  - an "unspecified" state;
  - parent = union;
  - real RS conventions (LoveDA vs Potsdam vs UAVid) on the same images;
  - keeping concept knowledge while switching.
- CASE's text-only "except" result (5.79) supports a premise of B: SAM 3 does not read exclusion in text.
- That premise is also already in the repo's own legend-swap test (S1/S2 ✅) and in definition queries (M1-M4 ✅).

### Gaps
- SAM 3's Appendix C.2 / E.3 were not read; the exact SA-Co guideline policy on hierarchy (for example whether "tree"
  includes "palm tree") is unverified.
- CASE's full text (architecture of CPA, whether union is tested with more than one class map) was not read.
- No 2026 SAM 3 paper on hierarchy-aware concepts ("vegetation" vs "tree") was found in these searches.

## Q3. Benchmarks that evaluate a segmenter under several annotation conventions or legend changes

### Takeaway
**No benchmark was found that relabels the same images under several conventions and asks one model to follow each.**
The neighbours are taxonomy-adaptive domain adaptation (DynAlign, ICLR 2025: GTA → Mapillary / IDD, different label
sets), mixed-label-space evaluation (RESI's new benchmarks), CASE's set-operation tasks (single concept), and
open-vocabulary metric critiques (synonyms scored as errors). The repo's own legend-swap test appears to be the only
same-image convention-change evaluation.

### Cited Findings
- **DynAlign** (ICLR 2025, arXiv 2501.16410) [search]: a benchmark for unsupervised taxonomy-adaptive cross-domain
  segmentation where source and target label sets differ. Its mappings "need human refinement because classes are
  defined differently". [arXiv](https://arxiv.org/pdf/2501.16410)
- **RESI** (Zhangli, Liu, Aich, Metaxas, Schulter; arXiv 2409.09893, Sep 2024) [search]:
  - Mask2Former with CLIP text classifiers plus **label-space-specific query embeddings**.
  - New benchmarks evaluated on label spaces *mixed* from the training sets.
  - Reported gains: +1.6 mIoU, +9.1 PQ, +12.1 AP.
  - Example conflict: "person" vs "face" on the same pixels.
  - [arXiv](https://arxiv.org/abs/2409.09893v1)
- **Automated label unification with GNNs** (NeurIPS 2024, arXiv 2407.10534) [search]: learns a unified label space
  and boolean maps back to each dataset's classes; 7 datasets. **LMSeg** (ICLR 2023) [search]: CLIP text space as the
  shared taxonomy, category-guided decoding to each dataset's label set.
  [GNN](https://arxiv.org/abs/2407.10534); [LMSeg](https://arxiv.org/html/2302.13495)
- **Open-vocabulary evaluation critiques** [search]:
  - Zhou et al., arXiv 2311.03352: strict class matching penalises valid predictions.
  - Huang et al. 2025 (Birmingham): "many confusing annotations"; a mask-wise protocol.
  - OV-PARTS: part definitions vary across datasets.
  - MaskCLIP-adapted (2210.04150): "skyscraper" vs "building" scored as a miss.
  - [2311.03352](https://arxiv.org/pdf/2311.03352); [OV-PARTS](https://arxiv.org/pdf/2310.05107)
- **CASE benchmark** (above): convention-like set operations, single concept, COCO/PACO.
- **Rethinking generalization** (Nichyporuk et al., MELBA 2022, arXiv 2210.17398) [search]: conditioning a lesion model
  on the *wrong* annotation group costs up to 5% Dice. This is the clearest measured cost of a convention mismatch on
  the same kind of image. [arXiv](https://arxiv.org/abs/2210.17398v3)

### Inferences
- A same-image, several-convention RS benchmark (LoveDA / Potsdam / UAVid images relabelled by documented merges,
  exclusions and parent classes) appears unclaimed. It is the most defensible new artefact of Direction B, whatever
  the model does.
- Mixed-label-space evaluation (RESI) is the nearest protocol. A reviewer will expect it as the baseline:
  "dataset-ID query embeddings" vs "explicit legend".

### Gaps
- Searches did not cover the EarthVision 2025/2026 workshop programmes or TGRS/JSTARS directly; an RS paper relabelling
  one dataset under two legends may exist there.
- No source was found for "label-convention shift" or "annotation protocol shift" as a named benchmark term.

## Q4. Ambiguity-aware / multi-annotator segmentation as an analogue of legend conditioning

### Takeaway
Medical imaging has the closest mechanism: one network conditioned on whose convention to follow. It comes as:
- dataset-specific normalisation (Nichyporuk 2022);
- task one-hot or CLIP text (DoDNet; CLIP-driven Universal Model);
- learned style latents steered by text (ProSona, ISBI 2026; Zhong et al. 2510.10462; StyleSeg 2408.02787);
- self-disambiguation of partially labelled multi-source data (Chen et al., CVPR 2024).

Each conditions on an identity or a latent style learned from data, not on an explicit legend, and they produce binary
or few-class masks.

### Cited Findings
- **Nichyporuk et al.**, "Rethinking Generalization: The Impact of Annotation Style on Medical Image Segmentation"
  (MELBA 2022; arXiv 2210.17398) [search]:
  - Conditioned instance normalisation with dataset-specific affine parameters; everything else is shared.
  - Modelling annotation bias improves cross-dataset generalisation.
  - Few-sample fine-tuning adapts the model to a new style.
  - [MELBA](https://www.melba-journal.org/papers/2022:029.html)
- **ProSona** (Elgebaly et al., arXiv 2511.08046, Nov 2025, submitted to ISBI 2026) [abs]:
  - A probabilistic U-Net learns a continuous latent space of annotation styles.
  - "A prompt-guided projection mechanism navigates this latent space" from natural-language prompts (for example
    "conservative" or "inclusive" segmentation).
  - Results: GED −17%, Dice +1 over DPersona.
  - [arXiv](https://arxiv.org/abs/2511.08046)
- **Zhong et al.** (arXiv 2510.10462) [search]: annotator-conditioned latent space, annotator embedding multiplied into
  features. **StyleSeg** (arXiv 2408.02787) [search]: discovers segmentation styles without annotator IDs; releases
  ISIC-MultiAnnot. **Frequency-prompt personalisation** (arXiv 2605.08210) [search]: per-annotator boundary thickness.
  [2510.10462](https://arxiv.org/html/2510.10462v1); [2408.02787](https://arxiv.org/pdf/2408.02787);
  [2605.08210](https://arxiv.org/pdf/2605.08210)
- **DoDNet / CLIP-driven Universal Model** (Liu et al., arXiv 2301.00785) [search]:
  - DoDNet: a one-hot task code drives a dynamic head.
  - The Universal Model replaces the one-hot code with CLIP text embeddings and computes the loss only for classes
    labelled in each dataset.
  - It names "index inconsistency" among the label-inconsistency problems.
  - Data: 14 datasets, 25 organs, 6 tumours.
  - [arXiv](https://arxiv.org/pdf/2301.00785)
- **Chen et al.**, "Versatile Medical Image Segmentation … via Model Self-Disambiguation" (CVPR 2024, arXiv 2311.10696)
  [search]: one model from partially labelled multi-source data (8 sources, 2,960 scans); self-disambiguation of
  unannotated regions. [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_Versatile_Medical_Image_Segmentation_Learned_from_Multi-Source_Datasets_via_Model_CVPR_2024_paper.html)
- **VoxTell** (Rokuss et al., arXiv 2511.11450, Nov 2025) [abs]:
  - Free-text promptable 3D segmentation, >1,000 classes, 62K volumes.
  - A search summary (not verified in the paper; the PDF exceeded fetch limits) says conflicting conventions are kept
    as distinct concepts with explicit descriptions: "liver" with or without tumour; kidney parenchyma vs including
    cysts.
  - If true, this is **the nearest "definition text resolves convention conflict" precedent**, outside RS and without
    an exclusive multi-class map.
  - [arXiv](https://arxiv.org/abs/2511.11450)

### Inferences
- The analogue is strong for the *conditioning* idea. Medical work already shows that one network conditioned on
  convention beats pooling, and that the wrong condition costs accuracy.
- B differs in three ways:
  - the condition is an explicit, compositional legend (not an ID or latent), so unseen conventions can be specified at
    test time;
  - the output is an exclusive multi-class map whose classes interact (merging changes the argmax competition);
  - training legends are synthesised by set algebra on masks.
- VoxTell's descriptive-concept policy (if confirmed) and CASE's set operations are the two pieces a reviewer would
  combine to argue "not new". B's answer must be the combination plus the same-image convention-switch benchmark.

### Gaps
- VoxTell's conflict-handling text could not be verified (PDF too large for the fetch; abstract silent).
- Probabilistic U-Net / PHiSeg and the multi-rater literature before 2024 were not re-read; treated as known background.
- Zhong et al., StyleSeg and 2605.08210 were seen only in search summaries.
