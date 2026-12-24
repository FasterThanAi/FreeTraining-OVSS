# Evaluation-protocol critiques: precedents and competitors for a "realistic evaluation of training-free OVRSS" paper

*Researched 22 Oct 2026. About 21 search calls. arXiv.org could not be fetched from this sandbox (DNS failure), so arXiv content comes from search snippets, CVF and proceedings pages, and secondary listings. **Verified** means a search result showed the source's own page or abstract. **Inferred** means my reasoning or memory, not confirmed by a result in this session. No citation counts could be retrieved; see Gaps.*

## (a) Precedent papers whose main contribution was showing an evaluation protocol hides decisions or overstates progress

### Takeaway
A well-established genre exists, and it is regularly accepted at top venues (NeurIPS 2018 spotlight, ECCV 2020, ICLR 2021, ICML 2023, CVPR 2024, CVPR 2025 highlight). Reading the accepted examples, a paper in this genre tends to share four things: (1) a unified reimplementation or testbed released as code; (2) one sharp headline (for example "ERM is as good as everything" or "gains have been marginal at best"); (3) a protocol change that makes a hidden choice explicit (model selection, hyperparameter tuning on test or validation data, i.i.d. batch assumptions); and (4) often a simple baseline or method that works under the realistic protocol. The closest analogues to the user's project are the few-shot and test-time VLM papers from Ben Ayed's group, because they critique tuning on large labeled sets in "label-free/few-shot" CLIP pipelines.

### Cited Findings
**Oliver et al. 2018, "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms"** (verified)
- NeurIPS 2018, spotlight. Authors Oliver, Odena, Raffel, Cubuk and Goodfellow (Google Brain). arXiv v1 was titled without "Deep". — [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2018/hash/c1fea270c48e8079d8ddf7d06d26ab52-Abstract.html); [arXiv 1804.09170](https://arxiv.org/abs/1804.09170)
- Claims: standard benchmarks miss real-world issues. The paper builds a unified reimplementation, and finds that simple baselines that ignore unlabelled data are under-reported, that performance drops sharply when the unlabelled data contain out-of-distribution examples, and that methods respond differently to labeled and unlabeled data quantities. The code platform is released. — [Google Research page](https://research.google/pubs/pub46794)

**Musgrave, Belongie & Lim 2020, "A Metric Learning Reality Check"** (verified)
- ECCV 2020, doi:10.1007/978-3-030-58595-2_41. — [ECVA page](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/5170_ECCV_2020_paper.php)
- Claims: recent deep metric learning papers overstate their gains because of flawed experimental methodology. Once evaluated properly, "the actual improvements over time have been marginal at best". A new evaluation protocol is proposed. Code: powerful-benchmarker and pytorch-metric-learning. — [arXiv 2003.08505](https://arxiv.org/abs/2003.08505v1); [MLAnthology](https://mlanthology.org/eccv/2020/musgrave2020eccv-metric)

**Gulrajani & Lopez-Paz 2021, "In Search of Lost Domain Generalization"** (verified)
- ICLR 2021, arXiv July 2020. — [ICLR virtual](https://iclr.cc/virtual/2021/poster/2998); [arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
- Claims: a DG algorithm without a model-selection strategy "should be regarded as incomplete". DomainBed provides 7 datasets, multiple algorithms (9 in the arXiv version, 14 in the ICLR version) and 3 model-selection criteria. Carefully tuned ERM matches or beats the state of the art on average. — [MLAnthology](https://mlanthology.org/iclr/2021/gulrajani2021iclr-search)

**Zhao, Liu, Alahi & Lin 2023, "On Pitfalls of Test-Time Adaptation" (TTAB)** (verified)
- ICML 2023. First pitfall: hyperparameter and model selection is very hard because of online batch dependency. The benchmark covers ~10 TTA algorithms, diverse shifts and two protocols, using oracle model selection by grid search to estimate the best achievable performance. Code at lins-lab/ttab. — [ICML poster](https://icml.cc/virtual/2023/poster/23602); [arXiv 2306.03536](https://arxiv.org/abs/2306.03536)
- Relevance: batch dependency is the same failure the user found in ConInfer, whose GMM is fitted over the batch (+6.18 mIoU batch effect on Potsdam).

**Zanella, Fuchs, De Vleeschouwer & Ben Ayed 2025, "Realistic Test-Time Adaptation of Vision-Language Models"** (verified)
- CVPR 2025, pp. 25103–25112, highlight. Claim: transductive and TTA methods for VLMs assume every class is present and batches are i.i.d. Under a variable number of effective classes per batch and non-i.i.d. batches, current methods can erode the initial zero-shot robustness. The paper proposes StatA as a statistical anchor. — [CVF open access](https://openaccess.thecvf.com/content/CVPR2025/html/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.html); [GitHub StatA](https://github.com/maxzanella/StatA)

**Silva-Rodríguez, Hajimiri, Ben Ayed & Dolz 2024, "A Closer Look at the Few-Shot Adaptation of Large Vision-Language Models"** (verified; author list inferred beyond the first author)
- CVPR 2024. Claim: state-of-the-art efficient transfer methods beat a linear probe only when their hyperparameters are tuned on each target task, and they often underperform zero-shot under distribution shift. The supplement says the adapters "rely on a large test subset to adjust important hyperparameters per dataset, and thus become impractical in real-world few-shot scenarios". The paper proposes CLAP, which avoids per-task grid search. — [CVF open access](https://openaccess.thecvf.com/content/CVPR2024/html/Silva-Rodriguez_A_Closer_Look_at_the_Few-Shot_Adaptation_of_Large_Vision-Language_CVPR_2024_paper.html); [supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Silva-Rodriguez_A_Closer_Look_CVPR_2024_supplemental.pdf)

**Bouthillier et al. 2021, "Accounting for Variance in Machine Learning Benchmarks"** (verified)
- MLSys 2021, oral. Claim: data sampling, initialisation and hyperparameter choice each markedly affect benchmark results. Including more sources of variation brings an imperfect estimator closer to the ideal one, at 51× lower compute. The paper studies the error rate of detecting real improvements and gives recommendations for comparisons. — [MLSys proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html)

**Dodge et al. 2019, "Show Your Work"** (verified)
- Claim: test scores alone cannot pick the best model. Report expected validation performance as a function of search budget; some published comparisons flip with more or less compute. — [arXiv 1909.03004](https://arxiv.org/abs/1909.03004v1)
- Counterpoint: Tang et al. (ACL 2020), "Showing Your Work Doesn't Always Work", argues the estimator is biased and gives poor bootstrap intervals. — [ACL 2020](https://virtual.acl2020.org/paper_main.246.html)

**OVSS-specific critiques (closest in-field precedents)** (verified)
- Zhou et al., "Rethinking Evaluation Metrics of Open-Vocabulary Segmentaion" [sic], arXiv 2311.03352 (Nov 2023). It argues OVS still uses closed-set metrics that ignore semantic similarity between predicted and ground-truth categories, and proposes Open mIoU, Open AP and Open PQ, benchmarked on 12 methods. I found no confirmed peer-reviewed venue. — [arXiv](https://arxiv.org/abs/2311.03352v1); [PapersWithCode](https://www.paperswithcode.com/paper/rethinking-evaluation-metrics-of-open)
- Huang, Hu & Jiao, "Revisit the Open Nature of Open Vocabulary Semantic Segmentation", ICLR 2025. It proposes a mask-wise evaluation protocol that tolerates ambiguous category pairs (sofa/couch). — [ICLR 2025 proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/17c89f4c14a4aa238616c126f5af19bb-Abstract-Conference.html)
- SCAN (arXiv 2312.04089) introduces SG-IoU, a semantics-aware IoU. — [arXiv](https://arxiv.org/pdf/2312.04089v2.pdf)
- Hidden tuning in training-free OVSS has been named explicitly. NACLIP (Hajimiri et al., WACV 2025) says some existing training-free OVSS methods rely on "validation sets for hyperparameter tuning", which it calls unrealistic. Other papers claim dataset-independent hyperparameters instead (PnP-OVSS: no segmentation annotations needed even for validation; LHT-CLIP: the same hyperparameters for all datasets). — [NACLIP, WACV 2025](https://www.openaccess.thecvf.com/content/WACV2025/papers/Hajimiri_Pay_Attention_to_Your_Neighbours_Training-Free_Open-Vocabulary_Semantic_Segmentation_WACV_2025_paper.pdf); [arXiv 2311.17095 (PnP-OVSS)](https://arxiv.org/html/2311.17095v2); [arXiv 2510.23894 (LHT-CLIP)](https://arxiv.org/pdf/2510.23894)
- A 2025 paper argues OVS benchmarks are too semantically similar to training sets and proposes OpenBench. — [arXiv 2506.16058](https://arxiv.org/pdf/2506.16058)

### Inferences
- The project's "equal calibration" design maps directly onto two precedents: DomainBed's "model selection is part of the algorithm" and Silva-Rodríguez et al.'s "tuning on a large labeled set is hidden supervision". The user can position its 200-tile calibration as making the hidden supervision explicit and equal across methods. This is the Oliver et al. move; the project already cites that paper as its precedent.
- The OVSS metric critiques (Zhou 2023, Huang ICLR 2025) are about **synonym credit in the metric**. None of them is about thresholds, vocabulary sensitivity, batch dependence or spatial units. They are adjacent work to cite, not competitors.
- The accepted papers share one more feature, and the user's results currently lack it: **one memorable inversion headline** ("ERM wins", "gains marginal"). The user's phase-1 result is that the CLIP ranking SURVIVES calibration (Kendall +0.87 to +1.00). That is the opposite of an inversion, so its framing must rest on something else: the size of hidden choices relative to published steps, and statistical non-resolution. Bouthillier et al. is the right precedent for that second framing.
- LP++ (Huang, Shakeri, Dolz, Boudiaf, Bedoui, Ben Ayed, CVPR 2024), "a surprisingly strong linear probe for few-shot CLIP", belongs to the same family. Inferred from memory, not searched in this session.

### Gaps
- No citation counts could be retrieved (Semantic Scholar and Google Scholar were not reachable or not queried). Do not quote counts without checking.
- Not verified this session: LP++ details; Zhou et al. 2311.03352's final venue (if any).
- The full texts were not read, so "what made it accepted" is my synthesis from abstracts, not reviewer comments. OpenReview reviews for the ICLR papers (DomainBed, Huang 2025) would answer this and were not fetched.

## (b) Existing work that already critiques evaluation for open-vocabulary / remote-sensing segmentation

### Takeaway
I found **no published or arXiv paper (2024–Oct 2026) that does a cross-method, equal-supervision, statistically resolved evaluation of training-free OVSS in remote sensing**. The nearest are three: (1) OVRSISBench V1/V2 (Li et al.), which unifies datasets under one open-vocabulary protocol but trains a method (Pi-Seg) and does not audit thresholds, vocabularies, calibration or scene-level uncertainty; (2) Lim et al. 2026 (IEEE Access), which names tile isolation but builds a method; (3) general OVSS metric critiques. Absence across a few searches is weak evidence, not proof.

### Cited Findings
- **OVRSISBench** — "Towards Realistic Open-Vocabulary Remote Sensing Segmentation: Benchmark and Baseline", Bingyu Li et al., arXiv 2604.15652 (v1 Apr 2026, v2 exists). OVRSISBenchV1 (accepted as an oral at AAAI 2026) reformulated widely used RS datasets under a unified open-vocabulary protocol. V2 adds the OVRSIS95K training set (~95K image–mask pairs, 35 categories) and 10 downstream datasets (~170K images, 128 categories), plus building, road and flood protocols. Its contribution is a **trained** baseline, Pi-Seg ("positive-incentive noise" on text prototypes and visual features). — [arXiv abs](https://arxiv.org/abs/2604.15652); [HTML v2](https://arxiv.org/html/2604.15652v2); [RSKT-Seg GitHub (AAAI 2026 oral)](https://github.com/LiBingyu01/RSKT-Seg)
  - Not verified (arXiv fetch failed): whether OVRSISBench fixes thresholds or vocabularies per method, or reports variance or confidence intervals. The search snippets do not mention any of these.
- **Training-free OVRSS methods published 2025–26**, all using the SegEarth-OV protocol: SegEarth-OV (CVPR 2025); ReAttnCLIP (CVPR 2026); ConInfer (CVPR 2026 Findings); SegEarth-OV3 (arXiv 2512.08730; avg 53.4 mIoU vs CorrCLIP 40.7, per-category sequential processing); DINO Soars (arXiv 2605.03175); Standalone DINOv3 (arXiv 2608.03023); RSGPNet (arXiv 2606.28410); Annotation-free OVRSS (arXiv 2508.18067). — [ReAttnCLIP CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Niu_ReAttnCLIP_Training-Free_Open-Vocabulary_Remote_Sensing_Image_Segmentation_via_Re-defined_Attention_CVPR_2026_paper.html); [ConInfer CVPR 2026 Findings](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_ConInfer_Context-Aware_Inference_for_Training-Free_Open-Vocabulary_Remote_Sensing_Segmentation_CVPRF_2026_paper.html); [SegEarth-OV3](https://arxiv.org/html/2512.08730); [SegEarth-OV CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Li_SegEarth-OV_Towards_Training-Free_Open-Vocabulary_Segmentation_for_Remote_Sensing_Images_CVPR_2025_paper.html); [DINO Soars](https://arxiv.org/pdf/2605.03175); [Standalone DINOv3](https://arxiv.org/pdf/2608.03023); [RSGPNet](https://arxiv.org/pdf/2606.28410); [Annotation-free OVRSS](https://arxiv.org/pdf/2508.18067)
  - Note: ConInfer's venue is **CVPR 2026 Findings** (CVPRF). The project's docs cite it only as arXiv 2603.29271, so the citation should be updated.
- **OpenEarth-OVS44** (arXiv 2610.29642, Oct 2026) is a multimodal RS OVS dataset. It reports that training on its data substantially beats the strongest training-free baseline on fine-grained classes. This is a counterpoint to "training-free" claims, consistent with the project's own student result. — [arXiv](https://arxiv.org/abs/2610.29642)
- **Lim et al. 2026**, IEEE Access 14:43664–43678, doi 10.1109/ACCESS.2026.3674757, names tile isolation within the benchmark image. From the project's own CONTEXT_PADDING_RESULTS §12; not re-searched this session.

### Inferences
- The protocol-audit niche (hidden threshold, vocabulary, batch composition, tile isolation, scene-unit inference, equal calibration) appears unoccupied for OVRSS as of Oct 2026. The strongest competitor for "realistic" positioning is the OVRSISBench line. It uses the word "realistic" in its title and already holds an AAAI oral, so the user's paper must say explicitly how "realistic" differs: an audit of the *inference protocol* and its *statistical resolution*, not a new training set.
- Many 2026 training-free papers (ReAttnCLIP, DINOv3 variants, RSGPNet) are new entrants the user could add as audited cells. Inferred value: a reviewer will ask why the newest CVPR 2026 method is missing.

### Gaps
- Could not read OVRSISBench's protocol section, so I cannot rule out that it fixes per-dataset thresholds or reports variance. **Check before claiming novelty.**
- Did not search Chinese-language RS venues or JSTARS/GRSL for small "rethinking OVRSS evaluation" letters.

## (c) Remote-sensing literature on spatial autocorrelation, tile/patch evaluation, spatial CV, scene-level uncertainty, and context beyond the patch

### Takeaway
There is a mature, highly visible literature (Nature Communications, Ecography, Methods in Ecology and Evolution, Machine Learning, ISPRS Open) showing that random, non-spatial validation overstates accuracy under spatial autocorrelation, sometimes dramatically. It is almost entirely about **train/test leakage for trained models**. The user's angle is different: **inference over scene clusters for comparing training-free methods**, and **design effects on method rankings**. As far as these searches show, that angle is new for OVSS benchmarks. Separately, a supervised RS line (Ding TGRS 2022, Liu ICCV 2023, Huang 2018) establishes that patch-based inference loses context, which the user should cite for the tile-isolation finding.

### Cited Findings
**Spatial validation and autocorrelation** (verified)
- **Ploton et al. 2020**, "Spatial validation reveals poor predictive performance of large-scale ecological mapping models", *Nature Communications* 11:4540. A random forest on 11.8M trees in central Africa: non-spatial validation suggested more than half of the biomass variance was explained, while spatial validation showed almost no predictive power. Non-spatial validation that ignores autocorrelation is overly optimistic. — [HAL INRAE](https://hal.inrae.fr/hal-02936567v1/document); [IRD record](https://www.documentation.ird.fr/hor/fdi:010080646)
- **Roberts et al. 2017**, "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", *Ecography* 40(8):913–929 (14 authors incl. Dormann). Ignoring structure leads to serious underestimation of predictive error; it recommends blocked CV. The quote is secondhand. — [Wright State record](https://research.wright.edu/en/publications/cross-validation-strategies-for-data-with-temporal-spatial-hierar/)
- **Meyer & Pebesma 2021**, "Predicting into unknown space? Estimating the area of applicability of spatial prediction models", *Methods in Ecology and Evolution* 12:1620–1633 (not Nature Communications as the brief guessed). It defines the AOA and a dissimilarity index, implemented in R `CAST`. — [Univ. Münster CRIS](https://cris.uni-muenster.de/portal/publication/77577086); [arXiv 2005.07939](https://arxiv.org/abs/2005.07939)
  - Meyer & Pebesma also have a 2022 Nature Communications paper, "Machine learning-based global maps of ecological variables and the challenge of assessing them". From memory, not verified this session.
- **Karasiak, Dejoux, Monteil & Sheeren**, "Spatial dependence between training and test sets: another pitfall of classification accuracy assessment in remote sensing", *Machine Learning* 111 (online 2021, issue 2022). It compares spatial and non-spatial CV at pixel and object level; spatial autocorrelation inflates accuracy. — [HAL INRAE](https://hal.inrae.fr/hal-03238347)
- **Kattenborn et al. 2022**, "Spatially autocorrelated training and validation samples inflate performance assessment of convolutional neural networks", *ISPRS Open J. Photogramm. Remote Sens.* 5:100018. In drone tree-species segmentation, random holdouts overestimated performance by **up to 28%** against block CV, and autocorrelation was higher within than between acquisitions. This is the closest RS-segmentation analogue to the user's "scene/flight as unit" finding. — [rsc4earth](https://rsc4earth.de/publication/kattenborn-spatially-2022/)
- **Rolf et al. 2023**, "Evaluation Challenges for Geospatial ML", arXiv 2303.18087. A review stating non-spatial validation will almost certainly over-estimate performance under spatial correlation. Venue not verified; inferred to be an ICLR 2023 workshop paper. — [arXiv](https://arxiv.org/pdf/2303.18087)
- Further work cites Ploton for the same point and proposes consistent spatial validation (arXiv 2402.03527) and target-weighted CV (arXiv 2603.29981). — [arXiv 2402.03527](https://arxiv.org/pdf/2402.03527); [arXiv 2603.29981](https://arxiv.org/pdf/2603.29981)

**Patch/tile inference and context beyond the window** (verified)
- **Huang, Reichman, Collins, Bradbury & Malof 2018**, "Tiling and stitching segmentation output for remote sensing: basic challenges and recommendations" (arXiv 1805.12219; IGARSS 2018 version pp. 6899–6902, doi 10.1109/IGARSS.2018.8518701). Stitching heuristics are used without justification; edge effects come from imperfect translational equivariance caused by zero-padding. — [arXiv](https://arxiv.org/abs/1805.12219v1); [Duke record](https://scholars.duke.edu/publication/1364850)
- **Ding et al. 2022**, "Looking Outside the Window: Wide-Context Transformer for the Semantic Segmentation of High-Resolution Remote Sensing Images", *IEEE TGRS* 60, doi 10.1109/TGRS.2022.3168697. WiCoNet adds a context branch over a larger area and the BLU dataset. — [arXiv 2106.15754](https://arxiv.org/pdf/2106.15754); [OpenAlex](https://api.openalex.org/works/doi:10.1109%2FTGRS.2022.3168697)
- **Liu, Shi, Wang & Zhong 2023**, "Seeing Beyond the Patch: Scale-Adaptive Semantic Segmentation of High-resolution Remote Sensing Imagery based on Reinforcement Learning", ICCV 2023 pp. 16868–16878 (GeoAgent, WUSU dataset). Patch-based methods struggle to use context beyond the sliding window. — [CVF](https://openaccess.thecvf.com/content/ICCV2023/html/Liu_Seeing_Beyond_the_Patch_Scale-Adaptive_Semantic_Segmentation_of_High-resolution_Remote_ICCV_2023_paper.html)
- Li et al., ICCV 2021, "From Contexts to Locality: Ultra-High Resolution Image Segmentation via Locality-Aware Contextual Correlation", is a related natural/UHR-image line. — [CVF](https://openaccess.thecvf.com/content/ICCV2021/html/Li_From_Contexts_to_Locality_Ultra-High_Resolution_Image_Segmentation_via_Locality-Aware_ICCV_2021_paper.html)

### Inferences
- The spatial-CV literature measures **leakage between a training set and a test set**. The user's design-effect result (DEFF 3–8; 7 of 26 tile-significant steps lose significance at the scene unit; UAVid val's 7 flights cannot resolve 2–4 point steps) is about **statistical inference for comparing methods** when there is no training set. That is a distinct claim. Cite Ploton, Roberts, Karasiak and Kattenborn as the motivation, and survey-sampling design effects (Kish) as the method. Kish was not searched this session.
- Kattenborn's "autocorrelation is higher within than between acquisitions" is direct support for the user's choice of flight or source image as the cluster unit.
- Ding 2022, Liu 2023 and Huang 2018 show that supervised RS already knows context beyond the patch matters, which lowers the novelty of "context helps". The defensible novelty is that **published training-free OVRSS benchmarks evaluate the released crops in isolation, and this understates four pipelines by +1.6 to +5.3 mIoU**, together with the spillover hazard. That is a protocol finding.

### Gaps
- Did not find any RS paper that reports cluster or scene-level confidence intervals for **benchmark method comparisons**, as opposed to spatial CV of a trained model. This is absence of evidence from a few searches, not proof.
- Meyer & Pebesma 2022 (Nature Communications) and Rolf 2023's venue are unverified.

## (d) Venues that accept evaluation/benchmark papers in this area

### Takeaway
On the precedents above, top ML/CV venues accept "reality check" papers when they have a testbed and a sharp headline: NeurIPS (main), ECCV, ICLR, ICML, CVPR (including highlight), MLSys. In RS, the spatial-validation critiques landed in Nature Communications, Ecography, Methods in Ecology and Evolution, *Machine Learning* and ISPRS Open. OVRSS benchmarking itself appeared at AAAI 2026 (oral) and CVPR 2026 Findings. I could not verify any venue's current call text in this session.

### Cited Findings
- Precedent venues are listed with their citations in sections (a) and (c): NeurIPS 2018 (Oliver), ECCV 2020 (Musgrave), ICLR 2021 (DomainBed), ICML 2023 (TTAB), CVPR 2024 (Silva-Rodríguez), CVPR 2025 highlight (Zanella), MLSys 2021 (Bouthillier), ICLR 2025 (Huang OVSS metric).
- OVRSISBenchV1 was accepted as an AAAI 2026 oral, an RS OVS benchmark at a general AI venue. — [RSKT-Seg GitHub](https://github.com/LiBingyu01/RSKT-Seg)
- CVPR 2026 has a "Findings" track that published ConInfer. — [CVF CVPR 2026 Findings](https://openaccess.thecvf.com/content/CVPR2026F/html/Chen_ConInfer_Context-Aware_Inference_for_Training-Free_Open-Vocabulary_Remote_Sensing_Segmentation_CVPRF_2026_paper.html)
- Ploton (Nature Communications), Karasiak (*Machine Learning*), Kattenborn (ISPRS Open), Roberts (Ecography) and Meyer & Pebesma (MEE) are cited in (c).

### Inferences
- **NeurIPS Datasets & Benchmarks** is the natural ML home for "a protocol plus a testbed plus resolvability". Inferred; its 2026/27 call was not checked.
- **TMLR** (rolling, judged on correctness rather than novelty) suits careful negative and evaluation papers. Inferred.
- **IEEE TGRS / ISPRS JPRS / JSTARS** (rolling) suit an RS-audience paper. The project already targets TGRS. ISPRS JPRS has published methodological validation critiques, and Kattenborn's appeared in ISPRS's open-access sister journal. Inferred.
- Given OVRSISBench's AAAI oral and ConInfer's CVPR Findings, a well-framed OVRSS evaluation paper is plausible at CVPR/ICCV (including Findings) or at the EarthVision workshop. Inferred.

### Gaps
- No verified call-for-papers text for NeurIPS D&B, TMLR, TGRS or ISPRS JPRS regarding evaluation papers. No acceptance statistics were retrieved.
