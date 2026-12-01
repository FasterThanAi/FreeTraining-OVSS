# Cross-cutting method gaps in open-vocabulary segmentation of remote-sensing imagery with foundation models (late 2026)

Read-depth legend used on every item: **[full]** = full text or the relevant sections read (in this session or recorded in the
project's docs with the reading date); **[abs]** = arXiv/venue abstract page read in this session; **[poster]** = venue poster
page; **[3rd]** = third-party paper summary (papernotes.org); **[snip]** = search-result snippet only, not verified.
Project measurements are cited by local path; they are this project's own records, not external literature.
Searches run 1 Dec 2026, 12 web searches + 9 page fetches; the arXiv abstract pages refused verbatim quotation, so
abstracts below are close paraphrases with every number kept.

## Key question 1: For each dimension, is there a 2026 RS paper that already solves it, and how well?

### Takeaway
No dimension is "solved" in the RS-OVSS setting. Three have dedicated 2026 RS methods with reported numbers: change
detection (OmniOVCD, MemOVCD, SegEarth-OV3 v2), optical–SAR fusion (MM-OVSeg, CVPR 2026) and hyperspectral (SpectralRoute).
Each is training-free or trained on a small benchmark, and none reports a never-labelled-class or cross-region arm. Four
dimensions have RS work only in a closed-set or natural-image form. Those are continual/incremental learning (ProtoFlow is
closed-set), hierarchical legends (HieraRS is closed-set), per-query cost (EOVSAM and DCR-SAM run on natural images) and
abstention (open-set RS from 2020; UGDMoE's uncertainty cue). Two dimensions have essentially only analysis. Legend and
definition specification has no external measurement; this project's legend-swap and definition-query results are the
strongest evidence found. Scale/GSD × SAM 3's 1008 px input has no external study found; this project's GSD ladder is
the only one.

### Cited findings

#### D1. Never-labelled / never-specified classes after adaptation (forgetting, background shift, continual OVSS)
- **Natural-image / detection prior art, all [full] from the project's 25 Nov reading:**
  - DitHub (NeurIPS 2025) picks per-class LoRA modules by the class names in the query. With several classes it
    averages them, and it leaves the base model for words without a module. This is "scope" in detection. ZiRa
    (NeurIPS 2024) keeps Grounding DINO's zero-shot AP on COCO while it adapts to ODinW, using an L1 "zero-interference"
    penalty on an added branch. FC-CLIP's α = 0, β = 1 ensemble gives 25.3 PQ on ADE20K against 26.8 at its defaults.
    WiSE-FT's weight interpolation recommends α = 0.5. Calibrated stacking (Chao et al. 2016) subtracts γ from seen-class
    scores.
  - None of them handles never-labelled classes inside the adapted images for dense RS segmentation —
    [PRIOR_ART_SCOPE.md](/home/priyanshu/fable-ovss/docs/PRIOR_ART_SCOPE.md)
- **Forgetting after OVS fine-tuning, natural images [snip]:**
  - Hwang, Oh & Choe (arXiv 2410.11536): fine-tuning an OVS model on a new dataset raises scores there but forgets
    earlier knowledge. Prior OVS fine-tuning tuned the CLIP encoder without addressing catastrophic forgetting —
    [arXiv 2410.11536](https://arxiv.org/abs/2410.11536)
  - kNN-CLIP: continual training "fail[s] to outperform a zero-shot segmentation baseline"; retrieval gives zero
    forgetting — [arXiv 2404.09447](https://arxiv.org/html/2404.09447v3)
  - MAFT+ uses "Representation Compensation" to keep CLIP's zero-shot ability, and notes that it may be suboptimal for
    few-shot and incremental settings — [arXiv 2408.00744](https://arxiv.org/html/2408.00744v1)
- **Class-incremental segmentation with background shift (CISS):**
  - The canon is MiB, PLOP, IPSeg (arXiv 2502.04870) and "Mitigating Background Shift in CISS" (arXiv 2407.11859), all
    [snip] — [IPSeg](https://www.arxiv.org/pdf/2502.04870); [2407.11859](https://arxiv.org/pdf/2407.11859)
  - The VLM-guided ones are arXiv 2508.05065, which claims to be the first VLM for dense-annotated continual
    segmentation, and "Learning Yourself" (arXiv 2509.00527), which uses text templates to separate new classes from
    the background prototype. Both [snip], natural images —
    [2508.05065](https://arxiv.org/pdf/2508.05065v2); [2509.00527](https://arxiv.org/pdf/2509.00527)
- **RS, closed-set:**
  - ProtoFlow (arXiv 2604.03212, v4 Aug 2026) covers class- and domain-incremental RS segmentation and names
    background semantic drift as a core issue. It reports "up to 1.5–2.0 points" mIoU_all over strong baselines. The
    abstract mentions no VLM, text or open vocabulary [abs] — [arXiv 2604.03212](https://arxiv.org/abs/2604.03212)
  - Continual Panoptic Perception (arXiv 2407.14242) is RS and multi-modal incremental, not open-vocabulary [snip] —
    [arXiv 2407.14242](https://arxiv.org/pdf/2407.14242)
- **RS, open-vocabulary, test-time only:**
  - DAF ("Towards Continual Test-Time Adaptation of VLMs in OVSS", arXiv 2608.29923, under review) adds a diversity
    loss, a cross-modal anchor to the frozen source model, and salience filtering.
  - It reports gains over the source model of more than 9 mIoU on LoveDA, more than 8 on Pascal VOC20-C and more
    than 3 on Foggy Cityscapes.
  - It adapts to distribution shift, not to new labelled classes [abs] —
    [arXiv 2608.29923](https://arxiv.org/abs/2608.29923v1)
- **SAM 3 multi-class, natural images:** DCR-SAM (NeurIPS 2026 poster) adds a "learnable background token [that]
  absorbs non-target objects" and a dense competition head. It reports +2.3% to +10.7% over SOTA and 33× faster than
  native SAM 3. The benchmarks are unnamed on the page and RS is not mentioned [poster] —
  [NeurIPS 2026 poster 149034](https://neurips.cc/virtual/2026/poster/149034)
- **Project measurement: fine-tuning SAM 3 on 25 tiles costs never-labelled classes.**
  - Share of never-labelled pixels taken by labelled classes, published → fine-tuned: Potsdam 5.7% → 16.3%,
    Vaihingen 3.6% → 22.9%, DLRSD 19.0% → 33.1%. LoveDA's discard rises 34.1% → 54.2% —
    [NOVELTY_ROUND2.md](/home/priyanshu/fable-ovss/docs/NOVELTY_ROUND2.md)
  - Scope (Z2): scope recovers little, because competition is the main route (loveda −0.56, uavid −4.75).
  - Peeking room (Z1) over the best label-free remedy, on the harmonic mean H: +4.74 to +13.54.
  - WiSE-FT keeps only 0.40–0.53 of the labelled gain on LoveDA, UAVid and DLRSD —
    [SCORECARD_scope.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_scope.md)
- **Project measurement: free negatives and the anchor.**
  - Free negatives (N1 ✅ on 3 of 4) halve the never-labelled loss, but N4 ⛔: a residual cost stays on UAVid and
    DLRSD — [SCORECARD_neg.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_neg.md)
  - The anchor (soft BCE toward the published score on unlabelled pixels) beats the post-hoc remedies (A1 ✅:
    uavid +6.34, dlrsd +4.36, vaihingen +2.09, loveda −0.30).
  - It does not beat the free negatives (A2 ⛔: loveda −1.40, vaihingen −0.20 n.s.; uavid +11.40, dlrsd +10.09) —
    [SCORECARD_anchor.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_anchor.md)

#### D2. Class specification and legend conventions
- **Closed-set hierarchies:**
  - HieraRS (arXiv 2507.08741) is a hierarchical RS segmentation paradigm with a bidirectional consistency constraint
    for multi-granularity output and cross-domain transfer. It uses fixed trees, and the snippet says models with fixed
    hierarchies generalise poorly when categories change. Closed-set [snip] —
    [arXiv 2507.08741](https://arxiv.org/pdf/2507.08741)
  - HG-RSOVSSeg (Remote Sensing 18(2):213, 2026) does CLIP text-guided hierarchical decoding. Its hierarchy is in the
    decoder, not a label tree [snip] — [MDPI](https://www.mdpi.com/2072-4292/18/2/213)
- **Taxonomy and vocabulary generation:**
  - MVT/OSDA (arXiv 2509.18693) pairs SAM 2 masks with fine-tuned MLLMs that assign labels from a national land-use
    taxonomy, judged by an LLM [snip] — [arXiv 2509.18693](https://arxiv.org/html/2509.18693)
  - GR-CoT (arXiv 2602.08206) builds an image-adaptive vocabulary by geospatial reasoning, tested on LoveDA and GID5
    [snip] — [arXiv 2602.08206](https://arxiv.org/html/2602.08206)
  - TACOSS (ISPRS 2025) compares text encoders and label representations for transferable land-cover semantics [snip] —
    [Montpellier record](https://esploro.umontpellier.fr/esploro/outputs/journalArticle/Learning-transferable-land-cover-semantics-for/99113179009311)
- **Land-cover legend translation:** FAO LCCS attribute-based legend translation exists in GIScience [snip, from the
  earlier gap report] — [IJGIS 2022](https://informahealthcare.com/doi/full/10.1080/13658816.2022.2120996)
- **No study found measures a written class definition against the name and against labels in RS-OVSS.**
  - The search for "LLM class descriptions definitions prompts open-vocabulary remote sensing" returned no
    head-to-head comparison of definitions with names [snip-level search].
  - ConceptBank (arXiv 2602.06333) names "annotation inconsistency" and "subjective labelling rules" as limits —
    [Remote sensing segmentation research gaps.md](/home/priyanshu/fable-ovss/reports/Remote%20sensing%20segmentation%20research%20gaps.md)
- **Project measurement: legend swap.** The table reports land-cover mIoU on the new legend, def − name. Five of six
  cells are ≥ +2.27, and five of six keep a gap > 0 at 200 labelled tiles (S1 ✅, S2 ✅).
  - LoveDA built-up = building + road: +7.08 [+5.98, +8.28]; vegetation: +4.25.
  - Potsdam built-up: +22.63 [+19.67, +25.73].
  - Vaihingen built-up: +19.93 [+18.50, +21.15].
  - At 200 tiles: LoveDA built-up +4.13, Potsdam built-up +3.10.
  - Source: [legend_swap/SCORECARD.md](/home/priyanshu/fable-ovss/results/legend_swap/SCORECARD.md)
- **Project measurement: definition queries on UAVid (one dataset, 7 scenes).**
  - Definitions − published: +4.92 [+2.82, +5.83].
  - Benchmark names alone: +4.30 (tree 53.1 → 67.8 via "low vegetation").
  - Source: project CLAUDE.md §6, item 9 (`results/definition_queries/SCORECARD.md`)

#### D3. Cross-region and cross-sensor transfer of few labels
- **SAM 3 adaptation in RS:**
  - Blushtein-Livnon et al. (arXiv 2512.15564) fine-tune SAM 3 per target type. Text-only prompting is worst, and
    under-segmentation is the dominant error [full, project] —
    [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md)
  - Dabaja & Celik, "Promptable Concept Segmentation from Above" (arXiv 2607.09583): visual prompts align better than
    text, and SAM 3 avoids the overfitting of older domain-adapted models. Zero- and one-shot only, no cross-region
    arm [methods full, results snip] — [arXiv 2607.09583](https://arxiv.org/abs/2607.09583)
- **Domain generalisation:**
  - ASCoR (arXiv 2611.03382) does single-source RS DG and mentions SAM 3-style priors [snip] —
    [arXiv 2611.03382](https://arxiv.org/pdf/2611.03382)
  - "From Visual Matching to Textual Conditioning", reference inversion for cross-domain few-shot segmentation (arXiv
    2611.04084) [snip] — [arXiv 2611.04084](https://arxiv.org/pdf/2611.04084)
  - FreeMix (Remote Sens. 17:1357) does open-vocabulary DG for RS [snip] —
    [MDPI PDF](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-17-01357/article_deploy/remotesensing-17-01357.pdf)
- **Benchmarks with a held-out region track:**
  - OpenEarth-OVS44 (arXiv 2610.29642, Oct 2026): 40 cities in France, Japan and the USA, with a held-out
    cross-region track. Training on it beats the strongest training-free baseline by up to +7.1 mIoU on unseen and
    +27.6 on seen categories [abs] — [arXiv 2610.29642](https://arxiv.org/abs/2610.29642)
  - MM-OVSeg includes a DDHR-SK → DDHR-CH cross-domain setting [3rd] —
    [papernotes](https://en.papernotes.org/CVPR2026/remote_sensing/mm-ovseg_multimodal_optical-sar_fusion_for_open-vocabulary_segmentation_in_remot/)
- **Spatial leakage:** random tile hold-outs overstated F1 by 14.6–27.9% against site-blocked hold-outs, and the
  overstatement grows as training data shrinks (Kattenborn et al. 2022) [full, earlier report] —
  [KIT](https://publikationen.bibliothek.kit.edu/1000156879/150437966)
- **Project measurements:**
  - FT with labels from one LoveDA region − published, at 25 tiles: −5.19 [−6.63, −3.73]; at 200: −0.28. With a
    random split the same comparison is +6.69 —
    [SCORECARD_region.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_region.md)
  - Fused − tuned at 25 with region labels: −1.80 [−2.72, −0.85]. Nothing beats zero labels (G3) — project CLAUDE.md §6
  - Learned prompts transfer one way only: Potsdam→Vaihingen −1.03, Vaihingen→Potsdam +2.37 (Stage B X).

#### D4. Scale and ground sampling distance (tiling; SAM 3's fixed 1008 px input)
- SAM 3 takes a fixed square input, with 336 px windows and global attention in 4 of 32 layers (appendix C.2)
  [full, project] — [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md)
- AerOSeg names scale variation as a key difficulty, and crops everything at 256² [full/snip] —
  [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1)
- SegEarth-OV3 v2 cites "dense small objects and vast amorphous regions" [snip] —
  [arXiv 2512.08730v2](https://arxiv.org/html/2512.08730v2)
- Sosa et al. (CVPRW EarthVision 2026, arXiv 2602.17799) run a CLIP + SAM grid-proposal pipeline on 19 benchmarks.
  No GSD analysis appears in the snippet [snip] — [arXiv 2602.17799](https://arxiv.org/html/2602.17799)
- The earlier report found GSD studies only for SAM 1/2 with geometric prompts (Remote Sens. 16(2):414) [snip] —
  [MDPI](https://www.mdpi.com/2072-4292/16/2/414)
- **No paper found that studies SAM 3's text-prompted semantic output as a function of GSD or tile size** (searches in
  this session and the earlier notes).
- **Project measurement: GSD ladder, real-class mIoU at the published setting A** (`results/gsd/gsd.md`).
  - SAM 3 on LoveDA: 47.27 (0.3 m) → 45.83 (1.2 m) → 39.64 (2.4 m) → 24.17 (4.8 m).
  - SAM 3 on Potsdam: 65.74 (0.05 m) → 53.25 (0.4 m).
  - The SAM 3 − CLIP gap shrinks on LoveDA (+9.33 → +2.81) and grows on Potsdam (+12.37 → +22.20), so no general GSD
    rule holds (G1 ✅ on one dataset only).
  - Lever 1's gain rises with coarser GSD: LoveDA +1.28 → +6.15 —
    [gsd.md](/home/priyanshu/fable-ovss/results/gsd/gsd.md)
- **Project measurement, context window:** an orthophoto window adds Potsdam +4.25 and Vaihingen +2.82 label-free. On
  LoveDA's 1024² tiles, the resolution cost of the window cancels the gain — project CLAUDE.md §5.

#### D5. "Stuff" land cover vs "thing" objects for instance-centric SAM 3
- SegEarth-OV3 sends stuff (roads, bare land) to the semantic head and things to the instance decoder. The semantic
  head "lacks boundary precision for small targets" [snip; sections 1–4.1 full in project] —
  [arXiv 2512.08730v1](https://arxiv.org/html/2512.08730v1)
- OmniOVCD fuses the semantic, instance and presence heads to build land-cover representations [snip] —
  [arXiv 2601.13895](https://arxiv.org/html/2601.13895v1)
- The SAM 3 paper reports weak zero-shot performance on "fine-grained out-of-domain concepts" and one noun phrase per
  query (appendix B) [full, project] — [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md)
- Blushtein-Livnon et al.: under-segmentation is the dominant error mode in RS [full, project] — same file.
- DCR-SAM (natural images): SAM 3 "struggles" when concepts overlap semantically, producing misclassifications and
  redundant masks [poster] — [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149034)
- **Project measurements:**
  - Below-threshold "gaps" are 38.9% of labelled pixels on LoveDA and 16.5% on UAVid. The best class is right on only
    19–45% of gap pixels.
  - The joint query fires on 0.0% of LoveDA pixels.
  - LoveDA `barren` IoU 35.9; DLRSD `field` 13.2. A released FLAIR specialist reaches 79.3 on DLRSD field against
    SAM 3's 13.2 — project CLAUDE.md §5–6; [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md)

#### D6. Multispectral, SAR and multimodal inputs with RGB-pretrained VLMs/VFMs
- **MM-OVSeg (CVPR 2026)** [3rd, CVF PDF exists but was not read]. Method: the SAR DINO encoder is aligned to a frozen
  RGB DINO with InfoNCE on 25,087 RGB–SAR pairs, then fused with a CLIP branch.
  - Mean over 6 settings: 51.7 vs GSNet 45.6. DDHR-SK: 73.1 vs 55.0. Clear-sky PIE: 59.7 vs 57.2.
  - Novel classes score 10–32 IoU (Road 21.2).
  - SAR-only inference is not tested, because the RGB/CLIP branch is required.
  - The benchmarks have only 4–8 classes, and the clouds are mostly synthetic (the authors' stated limits).
  - Source: [papernotes](https://en.papernotes.org/CVPR2026/remote_sensing/mm-ovseg_multimodal_optical-sar_fusion_for_open-vocabulary_segmentation_in_remot/); [CVF PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Wei_MM-OVSeg_Multimodal_Optical-SAR_Fusion_for_Open-Vocabulary_Segmentation_in_Remote_Sensing_CVPR_2026_paper.pdf)
- **SAR-only:**
  - SOVS-Net / SAR-OVSeg uses a benchmark of more than 50,000 SAR image–label pairs [snip] —
    [GitHub](https://github.com/CAESAR-Radi/SOVS-Net)
  - AlignEarth (arXiv 2508.18067) distils an optical VLM into a SAR encoder from paired images, with no SAR text labels
    [snip] — [arXiv 2508.18067](https://arxiv.org/pdf/2508.18067)
  - TSMNet (arXiv 2604.24125; ISPRS Annals 2026) is text-supervised multimodal, on YESeg-OPT-SAR [snip] —
    [arXiv 2604.24125](https://arxiv.org/pdf/2604.24125)
- **Hyperspectral:** SpectralRoute (arXiv 2611.29919, 23 Nov 2026) is training-free. It builds spectral views, enriches
  class descriptions with external spectral knowledge, and routes them class-adaptively to frozen VLMs. It reports
  consistent gains on three HSI benchmarks, unnamed in the abstract [abs] —
  [arXiv 2611.29919](https://arxiv.org/abs/2611.29919)
- **Dataset:** OpenEarth-OVS44 has 1,341 registered RGB–SAR pairs out of 2,832 RGB images, 44 classes in 9 base groups,
  and a synthetic-cloud multimodal track [abs] — [arXiv 2610.29642](https://arxiv.org/abs/2610.29642)
- **Project:** Vaihingen is infrared-red-green and band mapping before SAM 3 was not measured. A released RGB tree
  specialist loses there (tree 74.1 → 56.1 under override) —
  [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md); CLAUDE.md §6 (tree specialist T6).

#### D7. Temporal and change-aware open-vocabulary segmentation
- **OmniOVCD** (arXiv 2601.13895, Jan 2026): training-free, SAM 3 only, with a "Synergistic Fusion to Instance
  Decoupling" strategy using SAM 3's decoupled heads. It claims to be the first standalone SAM 3 OVCD framework [snip] —
  [arXiv 2601.13895](https://arxiv.org/html/2601.13895v1)
- **MemOVCD** (arXiv 2604.26774, v2 23 Nov 2026): training-free; two-frame tracking with video SAM 3's memory, plus
  global–local rectification for large images (it notes that patch-wise inference fragments predictions). It reports
  favourable results on five benchmarks (unnamed in the abstract) and has an inductive variant, L-MemOVCD [abs] —
  [arXiv 2604.26774](https://arxiv.org/abs/2604.26774)
- **SegEarth-OV3 v2** reports 3 change-detection datasets [snip] —
  [arXiv 2512.08730v2](https://arxiv.org/html/2512.08730v2)
- **Seg2Change** (arXiv 2604.11231) adapts an OVSS model to change detection [snip] —
  [arXiv 2604.11231](https://arxiv.org/pdf/2604.11231)
- **Multi-date segmentation, not change:** no open-vocabulary method found that uses a time series to improve a
  single-date land-cover map. Phenology for agricultural vs barren classes is an example. Search-level absence only.

#### D8. Uncertainty, abstention and calibration (knowing when the model does not know a class)
- **Open-set RS segmentation:** the 2020 papers label pixels as known or "unknown" (arXiv 2001.10063, 2006.14673) [snip]
  — [arXiv 2001.10063](https://arxiv.org/pdf/2001.10063)
- **UGDMoE** (Remote Sens. 18:1349): an annotation-free "alignment-risk" uncertainty cue routes pixels and calibrates
  logits. The project read the full text on 6 Nov: the cue is per-pixel, shared across classes, and the decoder is
  supervised on one source [full, project] —
  [MDPI PDF](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-01349/article_deploy/remotesensing-18-01349.pdf)
- **DR-Seg** (arXiv 2604.02010) uses uncertainty-guided fusion for boundaries, not rejection [snip] —
  [arXiv 2604.02010](https://arxiv.org/html/2604.02010v1)
- **Natural images:** language-guided open-world anomaly segmentation uses CLIP uncertainty and Graph Cut (arXiv
  2512.01427) [snip] — [arXiv 2512.01427](https://arxiv.org/pdf/2512.01427)
- **Conformal segmentation** (Mossina et al. CVPRW 2024; arXiv 2511.15406) treats the image as the exchangeable unit
  [abs/snip, earlier notes] — [arXiv 2511.15406](https://arxiv.org/html/2511.15406v1)
- **Thresholds:** SAM 3's own paper evaluates above a fixed 0.5. SegEarth-OV3's thresholds are "slightly adjusted for
  each dataset", and released configs set 0.1–0.5 [full, project] —
  [SAM3_GAPS.md](/home/priyanshu/fable-ovss/docs/SAM3_GAPS.md)
- **Project measurements:**
  - The IoU-optimal τ sits where local precision = IoU/(1+IoU), on 6 of 7 caches.
  - Label-free threshold estimation is closed: the best of four estimators reached 0.111 against the ±0.05 needed,
    and a learned kNN estimator gave 0.18–0.22 (Idea 1).
  - Perfect abstention would reach 54–85 real-class mIoU (LoveDA 72.3 vs 49.2), but score-map probes cannot find it
    (Stage 0 C1 ⛔).
  - A source-trained combiner is miscalibrated on the target: hindsight thresholds of 0.2–0.6 (X9 ⛔) —
    project CLAUDE.md §5–6.

#### D9. Compute, latency and per-query cost scaling with vocabulary size
- **SAM 3 runs one image × one noun phrase per pass, so cost grows with the vocabulary.**
  - EOVSAM (arXiv 2608.02284, Aug 2026; hustvl) removes prompt conditioning for single-pass prediction with
    "Attentional Aggregation". It reports up to 338× faster inference than vanilla SAM 3 and better accuracy on all
    evaluated datasets. The benchmarks are "standard semantic and panoptic", with no RS mentioned [abs] —
    [arXiv 2608.02284](https://arxiv.org/abs/2608.02284)
  - DCR-SAM (NeurIPS 2026): a single learnable prompt and decoupled fusion give 33× over native SAM 3. Its slides give
    8,038 ms per image for ADE20K-150 with native SAM 3 [poster; slides snip] —
    [poster](https://neurips.cc/virtual/2026/poster/149034); [slides](https://neurips.cc/media/neurips-2026/Slides/149034.pdf)
  - A lighter text encoder: SAM 3's text encoder costs more than 350 MB, so a lighter one is argued for edge use
    (arXiv 2602.12173) [snip] — [arXiv 2602.12173](https://arxiv.org/pdf/2602.12173)
- **RS cost reporting:**
  - GSNet: 2,160 GFLOPs against CAT-Seg's 660 [full, earlier notes] —
    [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1)
  - SegEarth-OV3 uses presence-guided filtering because "a single image patch covers a minute geographical area"
    [snip] — [arXiv 2512.08730v1](https://arxiv.org/html/2512.08730v1)
- **Project measurement:** Potsdam SAM 3 takes 0.58 s/tile for 6 prompt passes (1 encoder pass, 5.5 GB peak, RTX 2000
  Ada at 70 W) — [cost/potsdam_sam3.json](/home/priyanshu/fable-ovss/results/cost/potsdam_sam3.json)

### Inferences
- D1: the RS open-vocabulary version of "adapt on a few labels without losing never-labelled classes" has no external
  method. ProtoFlow is closed-set, DAF is test-time with no labels, and DitHub/ZiRa are detection on natural images.
  The project's own measurements (Z1 room +4.7 to +13.5 on H; N4 ⛔; A2 ⛔) are, as far as found, the only quantification
  for SAM 3 in RS. This is a genuine method gap: there is room, and the obvious remedies are measured and insufficient.
- D2: definitions as a specification channel are unmeasured outside this project. The legend-swap gaps (+2 to +23 at
  zero labels, +1.8 to +4.1 still at 200 tiles) are larger than most published method steps. A method that turns a
  legend's written definitions (LCCS-style attributes) into SAM 3 queries has no direct competitor found. Its risk is
  ConceptBank (synonym banks weighted by labels) and LLM-description prompting from natural-image OVSS, which was not
  searched in full here.
- D3: every 2026 RS-OVSS paper found reports in-region numbers, or a cross-region track only for trained models
  (OpenEarth-OVS44, MM-OVSeg). No paper found reports few-label SAM 3 adaptation tested out of region. The project's
  region result (−5.19 at 25 tiles) says naive fine-tuning is unsafe, which makes it an open problem rather than an
  easy one.
- D4/D5: this is analysis-only territory. No method found adapts SAM 3's input scale to GSD, or treats land-cover
  stuff classes differently from things beyond SegEarth-OV3's head fusion.
- D6, D7: these are the most crowded of the "new" dimensions in 2026 (MM-OVSeg at CVPR, SpectralRoute, OmniOVCD,
  MemOVCD). Novelty risk is high for a generic method there.
- D8: RS-OVSS has no method that abstains per class with any guarantee. The project's results argue that label-free
  routes cannot do it from score maps. Any method needs labels or image features, and must beat the "perfect
  abstention" ceiling's realistic fraction.
- D9: the vocabulary-cost problem was solved on natural images twice in 2026 (EOVSAM, DCR-SAM). An RS port would be
  incremental unless it shows something RS-specific, such as large legends (OpenEarth-OVS44's 44 classes, FLAIR) or
  the stuff classes failing under single-pass.

### Gaps
- No full text was read this session for EOVSAM, DCR-SAM, MM-OVSeg (third-party summary only), OmniOVCD, MemOVCD,
  SpectralRoute, ProtoFlow, DAF or OpenEarth-OVS44. Their benchmark tables, RS coverage and code are unverified.
- The benchmarks MemOVCD and SpectralRoute use, and their numbers, were not in the abstracts.
- Whether DCR-SAM or EOVSAM were tested on any RS dataset is unknown (the pages do not say).
- MiB, PLOP and the partial-label losses are still unread (the project flagged this on 25 Nov). Whether "free
  negatives" or the anchor are equivalent to MiB's unbiased distillation or cross-entropy is unresolved.
- Natural-image work on LLM-generated class descriptions for OVSS (e.g. CuPL-style prompting carried to segmentation)
  was not searched. It is the main novelty risk for D2.
- Venues of most 2026 arXiv items are unconfirmed (DAF is stated "under review").

## Key question 2: Which dimensions have NO RS-OVSS method, only natural-image work or only analysis?

### Takeaway
- **No RS-OVSS method found:**
  - D1, continual/incremental open vocabulary with never-labelled classes. Closed-set RS (ProtoFlow) and natural-image
    or detection methods exist.
  - D2, definition-based specification of classes. Only vocabulary rewriting and taxonomy tagging exist.
  - D4, GSD-adaptive SAM 3 input. Only SAM 1/2 geometric-prompt studies exist.
  - D8, per-class abstention or calibration with guarantees. Open-set RS from 2020 and UGDMoE's class-shared cue
    exist.
- **Natural-image methods only:** D9 (EOVSAM, DCR-SAM), D1 (DitHub, ZiRa, kNN-CLIP, MAFT+, VLM-CISS).
- **Dedicated RS methods exist:** D6 and D7.
- **Benchmark or analysis only:** D3 (OpenEarth-OVS44 cross-region track) and D5 (SegEarth-OV3's head split is a
  design, not a solved problem).

### Cited findings
- ProtoFlow is closed-set class/domain-incremental RS with +1.5–2.0 mIoU_all, and no VLM in the abstract [abs] —
  [arXiv 2604.03212](https://arxiv.org/abs/2604.03212)
- The search for continual + open-vocabulary + RS returned no paper combining all three; DAF (test-time) was the
  nearest [snip/abs] — [arXiv 2608.29923](https://arxiv.org/abs/2608.29923v1)
- DitHub's scope, ZiRa and FC-CLIP's α/β ensemble are detection or natural-image work [full, project] —
  [PRIOR_ART_SCOPE.md](/home/priyanshu/fable-ovss/docs/PRIOR_ART_SCOPE.md)
- No combination of hierarchical labels, multi-granularity, open vocabulary and legend output was found [snip] —
  [HieraRS](https://arxiv.org/pdf/2507.08741); [HG-RSOVSSeg](https://www.mdpi.com/2072-4292/18/2/213)
- EOVSAM and DCR-SAM are natural-image benchmarks as far as the pages show [abs/poster] —
  [EOVSAM](https://arxiv.org/abs/2608.02284); [DCR-SAM](https://neurips.cc/virtual/2026/poster/149034)
- RS SAR/MS methods: MM-OVSeg [3rd], SOVS-Net [snip], AlignEarth [snip], SpectralRoute [abs] — links in D6 above.
- RS change methods: OmniOVCD [snip], MemOVCD [abs], SegEarth-OV3 v2 [snip] — links in D7 above.
- The GSD search returned no GSD-aware OVSS paper [snip] —
  [search result set incl. arXiv 2602.17799](https://arxiv.org/html/2602.17799)

### Inferences
- The method-free dimensions (D1, D2, D4, D8) are exactly those where this project already holds measurements: the
  scope/negatives/anchor results, legend swap and definition queries, the GSD ladder, and the threshold law with
  Stage 0. The project has the ceilings and controls a method paper needs, which most competitors would lack.
- D4 and D8 have closed-by-measurement label-free routes (GSD: no general rule, G1 on 1 of 2; threshold estimation
  closed). The repo rule against re-opening closed directions makes them weak method targets. They stay
  analysis or limitation material.

### Gaps
- Absence is search-level, from about 12 queries in this session plus the earlier notes. It is not a census. Google
  Scholar, IEEE Xplore (TGRS) and the ISPRS Journal were not searched directly. TGRS and JSTARS papers that are not on
  arXiv could be missed.

## Key question 3: Which would be most publishable as a method fix at a top venue, and what is the novelty risk?

### Takeaway
Two candidates rank best. The first is **few-label adaptation of SAM 3 that keeps never-labelled classes** (D1, the
"open-vocabulary-preserving fine-tune"). The second is **definition-conditioned specification** (D2: written legend
definitions turned into SAM 3 queries). Each has a measured, large ceiling in this project and no RS-OVSS competitor
found. D1's novelty risk is medium-high: MiB/PLOP-style distillation, DitHub and ZiRa must be shown not to cover it, and
the project's own anchor did not beat free negatives (A2 ⛔). D2's novelty risk is medium: ConceptBank and LLM-description
prompting are the threats, and the evidence base is three datasets for merges plus UAVid alone for definitions. D3
(cross-region few-label safety) is a strong problem statement but has failed two project tests. D9 is solved on natural
images. D6 and D7 are crowded.

### Cited findings
- **D1 room and status in the project:**
  - Peeking room over the best label-free remedy on H: +4.74 / +5.42 / +13.54 / +8.18 (LoveDA, Vaihingen, UAVid,
    DLRSD), all intervals > 0 (Z1 ✅) —
    [SCORECARD_scope.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_scope.md)
  - Free negatives close half of it on 3 of 4 but leave a cost (N4 ⛔) —
    [SCORECARD_neg.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_neg.md)
  - The anchor beats the post-hoc remedies (A1 ✅) but not the negatives (A2 ⛔) —
    [SCORECARD_anchor.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_anchor.md)
- **D1 natural-image competitors:**
  - DitHub (NeurIPS 2025), ZiRa (NeurIPS 2024) [full, project] —
    [PRIOR_ART_SCOPE.md](/home/priyanshu/fable-ovss/docs/PRIOR_ART_SCOPE.md)
  - Hwang et al. on OVS forgetting [snip] — [arXiv 2410.11536](https://arxiv.org/abs/2410.11536)
  - DCR-SAM's background token is a SAM 3 multi-class design that touches non-target pixels [poster] —
    [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149034)
- **D2 room in the project:**
  - Legend swap def − name: +2.27 to +22.63 at zero labels; at 200 tiles still +1.77 to +4.13 on 5 of 6 —
    [legend_swap/SCORECARD.md](/home/priyanshu/fable-ovss/results/legend_swap/SCORECARD.md)
  - UAVid definitions +4.92, above P_C(200) descriptively — CLAUDE.md §6, item 9.
- **D2 competitors:**
  - ConceptBank (arXiv 2602.06333): label-weighted synonym prompts on frozen SAM 3 on LoveDA, Potsdam and Vaihingen
    [read in project; `docs/CONCEPTBANK.md`]
  - GR-CoT image-adaptive vocabulary [snip] — [arXiv 2602.08206](https://arxiv.org/html/2602.08206)
  - MVT taxonomy-aligned tagging [snip] — [arXiv 2509.18693](https://arxiv.org/html/2509.18693)
  - SpectralRoute enriches class descriptions with external spectral knowledge, which is a definition channel for HSI
    [abs] — [arXiv 2611.29919](https://arxiv.org/abs/2611.29919)
- **D3:**
  - OpenEarth-OVS44 provides a cross-region track and shows training beats training-free, by up to +7.1 on unseen
    categories [abs] — [arXiv 2610.29642](https://arxiv.org/abs/2610.29642)
  - Project FT with region labels −5.19 at 25 tiles (R2) —
    [SCORECARD_region.md](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_region.md)
  - G3 fused −3.41 — CLAUDE.md §6.
- **D9:** EOVSAM's 338× and DCR-SAM's 33× are already published [abs/poster] — links in D9.
- **D6/D7 crowding:** MM-OVSeg at CVPR 2026 [3rd]; OmniOVCD and MemOVCD both SAM 3, Jan and Apr 2026 [snip/abs] — links
  above.

### Inferences
- **The strongest single method story combines D1 and D2.** Adapt SAM 3 on few labels *and* a written legend: labelled
  classes learn from masks, never-labelled classes are specified by definitions, and the free negatives or anchor
  protect them.
  - It answers a real deployment question: a user has a legend with definitions and a handful of labelled tiles for
    some classes.
  - It uses only measured parts.
  - Novelty must rest on the combination and its equal-label evaluation, not on any one part.
  - This is an inference. The specification-after-fine-tuning pre-registration (commit `969d290`, F1–F6) appears to
    test part of it already.
- **Novelty risk ranking (lowest first):** D2 definitions, D4 GSD analysis (not a method), D1 preserving fine-tune, D3
  cross-region, D8 abstention, D7 change, D6 SAR/MS, D9 cost.
- **Publishability ranking (highest first):** D1 + D2 combined, D2 alone, D1 alone, then the rest.
  - D9 at a top venue would need an RS-specific twist. One candidate: whether single-pass decoders like EOVSAM/DCR-SAM
    keep SAM 3's land-cover stuff classes and never-labelled classes. That is untested and would be an audit cell,
    not a method.
- **The weakest part of the D1 claim is the project's own A2 ⛔.** A top-venue method must beat free negatives, which
  cost nothing and are one line of code. Without that, the D1 contribution is a measurement plus a recommendation
  ("train with free negatives"), not a method.

### Gaps
- No full text was read of ConceptBank's newest version, DCR-SAM, EOVSAM or OpenEarth-OVS44. Any of them could contain a
  never-labelled-class or definition arm.
- Natural-image OVSS with LLM-generated class descriptions, the main D2 risk, was not searched directly.
- Top-venue acceptance chances are judgement, not evidence. No reviewer data was found.
- Whether the "free negatives" form is already standard in partial-label segmentation (marginal/exclusion losses) is
  unverified; those papers are unread.
