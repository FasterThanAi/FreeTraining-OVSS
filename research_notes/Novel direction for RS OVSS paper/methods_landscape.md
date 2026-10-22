# The 2025–2026 landscape of training-free open-vocabulary semantic segmentation (OVSS) for remote sensing

**Compiled 22 Oct 2026.**

⚠️ **Read this first: how the evidence was gathered.**
- arXiv was refused by this session's egress proxy (HTTP 403 on CONNECT to `arxiv.org`). WebFetch failed with DNS errors on alphaxiv.org, huggingface.co and openaccess.thecvf.com, so no paper's full text could be opened online.
- GitHub API access to the method repositories was also not enabled for this session.
- The evidence therefore comes from three places:
  1. **Primary, read directly:** the SegEarth-OV (CVPR 2025) and SegEarth-OV3 PDFs stored in the repo (`papers/`), and local clones of the SegEarth-OV, SegEarth-OV-3 and ConInfer repositories that already existed in this session's scratchpad. These were read file by file. The config values below are quoted from those clones, and each is cited by its upstream GitHub URL.
  2. **Secondary:** WebSearch result summaries, which quote abstracts, poster pages and third-party summaries. Treat any per-dataset number from them as unverified.
  3. **The project's own audit notes** (`RESEARCH_DIRECTION_AUDIT.md`, `AUDIT_*_RESULTS.md`, `CONTEXT_PADDING_RESULTS.md` §12), which list arXiv IDs the project found on 3 Oct and 19 Oct.

  A report writer should treat (2) as leads and (1) as established.

---

## Q1. Each method: what it does, the datasets, the headline numbers, and how thresholds, vocabularies and hyperparameters are chosen

### Takeaway
- Every training-free remote-sensing OVSS pipeline whose configs could be inspected sets **one global background/confidence threshold per dataset**, and the SegEarth-OV3 paper says in so many words that it was adjusted per dataset "to achieve roughly optimal performance". The adjustment is made on the same split that is reported (val or test); no separate tuning split is described.
- Vocabularies are hand-written per dataset, with renames and synonyms ("slight class rename tricks").
- The 2026 wave (ProC-SAM3, CoCo-SAM3, ConceptBank, TMPA, ReAttnCLIP, ConInfer, DINOv3 methods) changes the prompts, the attention or the score fusion. None of them, as far as could be found, changes the **decision rule**, i.e. replaces the single global threshold with per-class ones.

### Cited Findings

**Foundations, briefly.** MaskCLIP, SCLIP, GEM, ClearCLIP, NACLIP and ProxyCLIP are natural-image training-free CLIP methods. SegEarth-OV reimplements five of them for remote sensing (vanilla CLIP, MaskCLIP, SCLIP, GEM, ClearCLIP) — [SegEarth-OV CVPR 2025 paper, §5.2](https://arxiv.org/pdf/2410.01768) (read from the local PDF).

**SegEarth-OV (Li et al., CVPR 2025, arXiv 2410.01768)**
- Method: CLIP ViT-B/16 plus two additions:
  - **SimFeatUp**, a feature upsampler trained on unlabelled images;
  - **global bias alleviation**, which subtracts the [CLS] token's bias from the patch tokens.
- Evaluation: 17 remote-sensing datasets covering semantic segmentation, building extraction, road extraction and flood detection. The paper reports an average gain of 5.8% over the prior state of the art on the 8 semantic segmentation datasets — [paper](https://arxiv.org/pdf/2410.01768) (local PDF, §5.2–5.3).
- Hyperparameters, quoted from the paper:
  - *"we use slight class rename tricks for all methods. For example, we rename 'clutter' to 'background' and 'building' to {'building','house','roof'}, and the sub-class with the highest probability in {} will be the probability of that class."*
  - Inputs are resized to a long side of 448, followed by slide inference with a 224 window and 112 stride.
  - *"the value of γ is set to 0.1 and λ is set to 0.3 for all datasets."*
  - Source: [paper](https://arxiv.org/pdf/2410.01768) (local PDF).
- Its own **background threshold `prob_thd` differs per dataset** in the released configs:

  | dataset | `prob_thd` |
  |---|---|
  | LoveDA | 0.3 |
  | Potsdam, Vaihingen, OpenEarthMap | 0.1 |
  | UAVid, VDD | 0.3 |
  | UDD5 | 0.4 |
  | iSAID | 0.4 |
  | WHU-Aerial, Inria | 0.6 |
  | roads | 0.7–0.8 |
  | xBD | 0.0 |

  Every one of these configs points at the evaluation split (`img_dir/val`, or `img_dir/test` for UAVid) — [SegEarth-OV configs](https://github.com/likyoo/SegEarth-OV/tree/main/configs) (verified in a local clone).
- Stated limitations and outlook: road extraction stays poor, with a best IoU of only 35.4%. The authors give two possible causes: the road shape is hard to extract training-free, and some labels are generated from other data. The conclusion says it is *"the first exploration of training-free OVSS method in remote sensing"* and hopes to inspire more work — [paper](https://arxiv.org/pdf/2410.01768) (local PDF).

**SegEarth-OV3 (Li et al., arXiv 2512.08730, v2 22 Apr 2026)**
- Method: SAM 3 run on remote sensing, with two pieces:
  - **dual-head fusion**: max of the semantic head and the instance aggregation;
  - **presence-guided filtering**: `P_final = P_fused · S_pres`.
- The decision rule, quoted: *"pixels with a maximum probability below a threshold τ are assigned to the 'background' category (if it exists). Note that for categories with multiple prompts, we select the one with the highest probabilities"* — [paper §3.2](https://arxiv.org/pdf/2512.08730) (local PDF).
- Scope: extended to open-vocabulary change detection and to 3D point clouds. The paper states 24 remote-sensing benchmarks plus 3 general ones; a search summary says 20 datasets — [paper §4.1](https://arxiv.org/pdf/2512.08730); [search summary](https://www.themoonlight.io/en/review/segearth-ov3-exploring-sam-3-for-open-vocabulary-semantic-segmentation-in-remote-sensing-images).
- Headline: an **average of 53.4 mIoU over 8 semantic segmentation benchmarks against CorrCLIP's 40.7 (+12.7)** — [paper §4.2](https://arxiv.org/pdf/2512.08730) (local PDF). Per dataset, from the project's `BASELINE_NUMBERS.md`, which copied Table 1:

  | dataset | mIoU |
  |---|---|
  | OpenEarthMap | 42.9 |
  | LoveDA | 47.4 |
  | iSAID | 27.6 |
  | Potsdam | 57.8 |
  | Vaihingen | 60.8 |
  | UAVid | 54.7 |
  | UDD5 | 71.7 |
  | VDD | 64.5 |

- Where it loses: on the 4 m-resolution GID table, SegEarth-OV3 scores **42.2 against SegEarth-OV's 46.3** — [paper table](https://arxiv.org/pdf/2512.08730) (local PDF).
- ⭐ **Hyperparameters, quoted:** *"some categories are augmented with synonyms. The background threshold τ and the initial confidence threshold for the Transformer decoder are slightly adjusted for each dataset to achieve roughly optimal performance. No test-time augmentation or extra post-processing method … is used."* — [paper §4.1](https://arxiv.org/pdf/2512.08730) (local PDF).
- Released per-dataset values (`prob_thd` / decoder `confidence_threshold`). Every multi-class config reads `img_dir/val` or a test folder (`img_dir/test` for UAVid, `test/src` for VDD), i.e. the reported split — [SegEarth-OV-3 configs](https://github.com/earth-insights/SegEarth-OV-3/tree/main/configs) (verified in a local clone):

  | dataset | `prob_thd` | `confidence_threshold` |
  |---|---|---|
  | LoveDA | 0.5 | 0.5 |
  | Potsdam | 0.1 | 0.2 |
  | Vaihingen | 0.1 | 0.4 |
  | OpenEarthMap | 0.1 | 0.1 |
  | UAVid | 0.3 | 0.3 |
  | UDD5 | 0.1 | 0.5 |
  | VDD | 0.3 | 0.5 |
  | iSAID | 0.5 | 0.4 |

- ⛔ The project's notes record that `cfg_gid.py`, `cfg_gf7-building.py` and `cfg_gf-road.py` reference vocabulary files that are absent upstream (`BASELINE_NUMBERS.md`).
- The conclusion (read from the local PDF) is a summary of contributions with no explicit limitations paragraph. A later paper describes SegEarth-OV3's shortcomings (see ProC-SAM3).

**ProC-SAM3 (Song et al., arXiv 2606.21863)**
- Its diagnosis of SAM 3 pipelines has three parts: (i) one class-name prompt lacks semantic coverage; (ii) expanding the prompts adds redundant online text encoding; (iii) aggregating prompt responses propagates noisy activations.
- Its fix is a calibrated, offline-encoded prompt pool. The project's audit records that the pool is built by an MLLM (Qwen3-VL-8B).
- Claims: **56.1 average mIoU on 8 benchmarks, +3.9 over the previous best training-free method.** It also claims SegEarth-OV3 uses *"manually designed prompts without semantic calibration"* — [arXiv abs](https://arxiv.org/abs/2606.21863); [search summary](https://www.themoonlight.io/en/review/prompt-calibrated-sam-3-for-open-vocabulary-remote-sensing-semantic-segmentation).
- Published LoveDA **46.1** and Potsdam **58.8**, i.e. −1.3 and +1.0 against SegEarth-OV3 on those two datasets (`RESEARCH_DIRECTION_AUDIT.md`, `AUDIT_PROCSAM3_RESULTS.md`).
- ⚠️ "Calibration" here means calibrating the **prompt pool**, not score calibration.
- Hyperparameters: the project's reproduction found a per-dataset config with published τ = 0.1 on LoveDA. An oracle global τ of 0.535 would be worth +1.45 there (`AUDIT_PROCSAM3_RESULTS.md`).
- Code: github.com/YanghuiSong/ProC-SAM3. Its issue #3 reported missing prompt-pool files for OEM and Potsdam (project audit note).

**CoCo-SAM3 (Chen, Yang, Liu, Wang; arXiv 2604.19648, 21 Apr 2026)**
- Training-free post-processing on a frozen SAM 3. It first aggregates evidence across synonymous prompts, then runs cross-class competition, so that per-class masks sit on a **comparable scale**.
- The authors report consistent gains on 8 benchmarks — [arXiv abs](https://arxiv.org/abs/2604.19648); [Pith summary](https://pith.science/paper/2604.19648).
- The project's 3 Oct audit records the benchmarks as natural-image ones (`prereg/predict_joint_grounding.md`) and found no public code.
- Why it matters here: it is the closest published **label-free inter-class calibration** of SAM 3 scores.

**ConceptBank — "Taming SAM3 in the Wild" (arXiv 2602.06333)**
- A "parameter-free calibration framework". It builds a dataset-specific concept bank from target-domain statistics: class-wise visual prototypes, representative supports, and fused candidate concepts. It adapts SAM 3 to natural-scene and remote-sensing shifts — [awesomepapers listing](https://awesomepapers.io/computer-vision/papers/2602.06333); [arXiv html](https://arxiv.org/html/2602.06333).
- The project's audit notes that its support masks are **either ground truth or pseudo-masks**, and that its +13.8 on LoveDA is measured against **vanilla SAM 3**, not SegEarth-OV3 (`RESEARCH_DIRECTION_AUDIT.md`).

**ConInfer (Chen, Hu, Zhang, Ning, Tai; arXiv 2603.29271, 31 Mar 2026; CVPR 2026 Findings per the CVF supplemental listing)**
- Method: joint prediction across several spatial units, with their inter-unit semantic dependencies modelled explicitly. The authors argue that independent per-patch prediction is *"fundamentally misaligned with the intrinsic characteristics of remote sensing data"*.
- Claims: **+2.80 (semantic segmentation) and +6.13 (object extraction) over SegEarth-OV** — [arXiv abs](https://arxiv.org/abs/2603.29271); [CVF supplemental](https://openaccess.thecvf.com/content/CVPR2026F/supplemental/Chen_ConInfer_Context-Aware_Inference_CVPRF_2026_supplemental.pdf).
- Implementation, from the local clone of their repo: a GMM over DINOv3 ViT-L/16 features fused with a CLIP prior. Every RS config resizes to 448×448 and uses **`batch_size=50`**.
- Per-dataset `prob_thd`:

  | dataset | `prob_thd` |
  |---|---|
  | LoveDA | 0.8 |
  | OpenEarthMap, Potsdam, Vaihingen | 0.1 |
  | UAVid, VDD | 0.5 |
  | UDD5 | 0.6 |
  | iSAID | 0.4 |

  `gmm_temp` is 50 in the base config and 150 for iSAID — [ConInfer configs](https://github.com/Dog-Yang/ConInfer/tree/main/configs_ConInfer) (verified in a local clone).
- Published LoveDA 39.33 and OEM 41.95 (`CONINFER_RESULTS.md`, copied from their Table 1).

**Test-Time Multi-Prompt Adaptation, TMPA (Yang, Wang, Hou, Hu; CVPR 2026)**
- An LLM expands each class name into several context-aware descriptions. A visual-guided test-time step then refines the text embeddings using **high-confidence pixel features**.
- It is a plug-in for SegEarth-OV, CASS and ClearCLIP, evaluated on 17 RS datasets. It reports **+4.6 on average for SegEarth-OV, with the largest gain +14.3 on Vaihingen** (about +4.0 Potsdam, +4.5 iSAID per a third-party summary) — [CVF open access](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Test-Time_Multi-Prompt_Adaptation_for_Open-Vocabulary_Remote_Sensing_Image_Segmentation_CVPR_2026_paper.html); [paper notes](https://github.com/zhaoyang97/Paper-Notes-en/blob/main/docs/CVPR2026/segmentation/test-time_multi-prompt_adaptation_for_open-vocabulary_remote_sensing_image_segme.md).
- How its confidence cut-off for "high-confidence" pixels is chosen was not visible in any snippet.

**ReAttnCLIP (Niu et al., CVPR 2026, pp. 24980–24989, a highlight)**
- Training-free. It redefines CLIP's last-layer attention:
  - feature similarities from intermediate layers;
  - re-prioritised intermediate-layer attention for class-to-patch alignment;
  - [CLS] self-attention disabled.
- Evaluated on 8 RS benchmarks plus building/road extraction. It reports an average gain of **+1.7 (OVSS)** and **+1.1 (extraction)** over the prior training-free state of the art — [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Niu_ReAttnCLIP_Training-Free_Open-Vocabulary_Remote_Sensing_Image_Segmentation_via_Re-defined_Attention_CVPR_2026_paper.html); [poster](https://cvpr.thecvf.com/virtual/2026/poster/40079).

**Lim et al., "Dual Context-Conditioned OVSS in Remote Sensing" (IEEE Access 2026; IEEE Xplore doc 11435891)**
- Training-free. It adds two contexts at CLIP's last attention layer, combined by a frequency-aware gate:
  - **inter-region context**: VFM-based comparison of a target window with its neighbouring windows;
  - **global context**: a downsampled view of the whole image.
- Source: [IEEE Xplore](https://ieeexplore.ieee.org/document/11435891/).
- From the project's reading on 19 Oct (`CONTEXT_PADDING_RESULTS.md` §12): vol. 14, pp. 43664–43678, doi 10.1109/ACCESS.2026.3674757, Seoul National University. It is built on SegEarth-OV, covers 17 benchmarks, and its "tile" is a **224² sliding window inside the benchmark image**.

**SkySense-O (Zhu et al., CVPR 2025, pp. 14733–14744)** — **not training-free.**
- A vision-centric VLM trained on its new **Sky-SA** dataset (183,375 image–text pairs, 1,763 categories).
- Zero-shot on 14 datasets and 4 tasks; it claims average gains over SegEarth-OV, GeoRSCLIP and VHM of 11.95, 8.04 and 3.55 — [CVPR poster](https://cvpr.thecvf.com/virtual/2025/poster/33431); [paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_SkySense-O_Towards_Open-World_Remote_Sensing_Interpretation_with_Vision-Centric_Visual-Language_Modeling_CVPR_2025_paper.pdf).
- SegEarth-OV3's Table 1 caption labels it *"tuned on Sky-SA dataset (35,000 images with 1,763 categories)"* — [SegEarth-OV3](https://arxiv.org/pdf/2512.08730) (local PDF).
  ⚠️ The image counts differ: 183,375 *pairs* against 35,000 *images*. Not reconciled.

**SCORE (Huang, He, Qin, Wen; ICCV 2025, arXiv 2507.12857)** — **trained** open-vocabulary *instance* segmentation, not training-free.
- A Region-Aware Integration module and a Global Context Adaptation module inject regional and global scene context into the visual and text embeddings.
- Trained on iSAID and SIOR, evaluated cross-dataset. The supplement reports OVSS results, winning 3 of 4 benchmarks — [arXiv abs](https://arxiv.org/abs/2507.12857); [ICCV poster](https://iccv.thecvf.com/virtual/2025/poster/206).

**SegEarth-R1 (arXiv 2504.09644)** — LLM-based **geospatial pixel reasoning** (implicit-query segmentation), trained. It introduces the EarthReason benchmark (5,434 image–mask pairs) — [arXiv abs](https://arxiv.org/abs/2504.09644).
- On OVEarth-Bench (arXiv 2607.27278): SkySense-O **13.02**, SegEarth-R1 **13.55**, SegEarth-R2 **25.51** ma-IoU — [OVEarth-Bench html](https://arxiv.org/html/2607.27278).

**GeoRSCLIP, RemoteCLIP and SkyCLIP as backbones**
- SegEarth-OV evaluates these remote-sensing CLIPs inside its OVSS framework in an ablation ("Remote sensing CLIPs for OVSS") — [SegEarth-OV](https://arxiv.org/pdf/2410.01768) (local PDF).
- SkySense-O reports +8.04 average over GeoRSCLIP — [poster](https://cvpr.thecvf.com/virtual/2025/poster/33431).

**DINOv3-based training-free methods (2026)**

| paper | what it does | source |
|---|---|---|
| **DINO Soars** — CAFe-DINO (Faulkenberry & Prasad, CVPR 2026 MORSE workshop, arXiv 2605.03175) | cost aggregation plus training-free upsampling of DINOv3 text-image similarities; no RS fine-tuning | [CVF](https://openaccess.thecvf.com/content/CVPR2026W/MORSE/html/Faulkenberry_DINO_Soars_DINOv3_for_Open-Vocabulary_Semantic_Segmentation_of_Remote_Sensing_CVPRW_2026_paper.html) |
| **Standalone DINOv3** / DinoSplat-OV (arXiv 2608.03023) | DINO.txt-only, graph-based text-aware propagation, a Gaussian-splatting-style upsampler; UDD5, DOTA, LoveDA, Vaihingen | [arXiv](https://arxiv.org/html/2608.03023v1) |

**Other 2026 entries found (snippets only, unverified)**

| paper | what the snippet says | source |
|---|---|---|
| GeoSeg-OV (arXiv 2608.10426, under review) | frozen-VFM structural priors (Depth Anything V2) guide CLIP cost aggregation; new HRLC benchmark | [repo](https://github.com/zzaiyan/GeoSeg-OV) |
| SatOV (claimed arXiv 2609.22834, ID not confirmed) | training-free spatial-prior restoration | [repo](https://github.com/yisar/SatOV) |
| "Decouple and Rectify" | open-vocabulary RS segmentation | arXiv 2604.02010 |
| "Annotation-Free OVSS for RS Images" | annotation-free OVSS for RS | arXiv 2508.18067 |
| "Looking Beyond the Window: Global-Local Aligned CLIP" | training-free OVSS; the title suggests sliding-window context; RS vs natural images not confirmed | arXiv 2603.23030 |

All five are listed in [the search results](https://arxiv.org/pdf/2604.02010).

**Benchmarks**
- **OVRSISBench V1** (arXiv 2509.12040) adapts 8 datasets, including DLRSD, iSAID, Potsdam, Vaihingen and UAVid, to an open-vocabulary protocol.
- **OVRSISBench V2 / Pi-Seg** (Li et al., arXiv 2604.15652) has 170K images and 128 categories, plus building, road and flood tasks. It criticises *"fragmented evaluation protocols and biased data distributions"* and *"limited and isolated datasets (e.g., subsets of iSAID or Potsdam)"* — [arXiv abs](https://arxiv.org/abs/2604.15652).
- **OVEarth-Bench** (arXiv 2607.27278) evaluates category breadth and query diversity — [arXiv html](https://arxiv.org/html/2607.27278).
- **"Promptable Concept Segmentation from Above"** (Dabaja & Celik, arXiv 2607.09583) evaluates SAM 3 zero-shot and one-shot on AID, DIOR and iSAID. It uses the presence head as a standalone scene classifier and reports that text prompts inject ground-level semantic bias, which it calls *"severe cross-modal interference"* — [arXiv abs](https://arxiv.org/abs/2607.09583).

### Inferences
- The per-dataset threshold tables of SegEarth-OV, SegEarth-OV3 and ConInfer disagree with one another on the same datasets. LoveDA, for example, gets 0.3, 0.5 and 0.8. That fits the threshold being a property of each backbone's score scale, chosen on the evaluation split. None of the three papers reports a held-out tuning protocol, so the published numbers are effectively **evaluation-tuned operating points**. (My reading of the configs and the quoted sentence; the authors do not say which split they tuned on.)
- TMPA's +14.3 on Vaihingen (via "high-confidence pixel features") is the same dataset where the project found a large threshold-level gain (`VAIHINGEN_RESULTS.md` §6, oracle global τ +3.50). A plausible but **untested** reading is that part of TMPA's gain is score re-levelling, which the project's absorption test could check.
- ⚠️ "Calibration" is overloaded in 2026 titles. ProC-SAM3 calibrates prompt pools; ConceptBank calibrates concepts from target statistics, possibly with GT supports; CoCo-SAM3 calibrates cross-class comparability. None of these is the IoU-optimal per-class decision threshold.

### Gaps
- ProC-SAM3's, CoCo-SAM3's, ReAttnCLIP's, TMPA's and DINO Soars' exact threshold and hyperparameter selection protocols could not be read (arXiv and CVF were unreachable).
- ActiveSAM (arXiv 2606.16996, listed in the project's audit as "presence preview, class pruning, +1.4") returned no search hits, so its details are unverified.
- No confirmed IEEE TGRS or ISPRS JPRS 2025–2026 *training-free* RS OVSS paper was identified. One reference list cites Cao et al. "Open-Vocabulary High-Resolution RS Image Semantic Segmentation" in TGRS; it is trained (OVRS in SegEarth-OV3's table).
- I could not confirm whether CoCo-SAM3 evaluates on any remote-sensing dataset.

---

## Q2. Does any paper evaluate with spatial context beyond the benchmark tile, per-class thresholds, scene-level uncertainty, or equal-supervision comparisons?

### Takeaway
- **Context beyond the benchmark tile: none found.** Several papers model context *inside* the benchmark image: ConInfer across units and across the batch, Lim et al. across sliding windows plus a downsampled whole image, and SCORE with regional/global context in a trained model.
- **Per-class decision thresholds: none found in RS OVSS.** CoCo-SAM3 equalises class scales label-free on SAM 3. FreeCP uses per-dataset purification thresholds.
- **Scene-level statistical uncertainty: none found.**
- **Equal-supervision comparisons: none found.** Supervision differs silently: per-dataset τ, renames, MLLM prompt pools, GT supports, and models trained on Sky-SA or OVRSIS95K.

### Cited Findings
- **Lim et al.** use inter-region context *"comparing a target tile with neighbouring tiles"* plus *"a downsampled view of the whole image"* — [IEEE Xplore](https://ieeexplore.ieee.org/document/11435891/). Per the project's reading, these tiles are 224² windows inside the benchmark image (`CONTEXT_PADDING_RESULTS.md` §12).
- **ConInfer** performs *"joint prediction across multiple spatial units while explicitly modeling their inter-unit semantic dependencies"* — [arXiv abs](https://arxiv.org/abs/2603.29271). Its released configs use `batch_size=50` — [configs](https://github.com/Dog-Yang/ConInfer/tree/main/configs_ConInfer). Whether the paper discusses that its predictions then depend on batch composition was not found; no snippet mentions it.
- **SCORE** injects regional and global scene context, but into a trained instance-segmentation model — [arXiv abs](https://arxiv.org/abs/2507.12857).
- **SegEarth-OV3** shows a single >10k×10k inference qualitatively (Fig. 4). Its quantitative evaluation runs per benchmark tile with one global τ per dataset — [paper](https://arxiv.org/pdf/2512.08730) (local PDF).
- ⭐ **Per-class or adaptive thresholds in the wider OVSS literature (natural images):**
  - **FreeCP** (ICCV 2025, arXiv 2508.00557) uses two class-purification thresholds *"configured based on prior knowledge regarding the dataset's semantic complexity"*, i.e. per dataset — [CVF paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf).
  - **"Perceptual Anchoring"** (arXiv 2608.03991) states that *"relying solely on a fixed confidence threshold fails to robustly select reliable visual evidence across different categories"* and switches to top-K selection — [arXiv](https://arxiv.org/pdf/2608.03991).
  - **Vocabulary-free segmentation** (arXiv 2502.11891) finds that the best assignment threshold varies across datasets and rises with the number of classes — [arXiv html](https://arxiv.org/html/2502.11891v1).
  - **CoCo-SAM3** puts SAM 3's per-class masks *"on a comparable scale"* — [arXiv abs](https://arxiv.org/abs/2604.19648).
- **Supervision asymmetries stated in the papers themselves:**
  - SegEarth-OV3's Table 1 caption puts training-based methods (tuned on a 7,002-image, 17-class set) and SkySense-O (tuned on Sky-SA) in the same table as training-free ones — [paper](https://arxiv.org/pdf/2512.08730) (local PDF).
  - SegEarth-OV applies *"class rename tricks for all methods"* — [paper](https://arxiv.org/pdf/2410.01768) (local PDF).
  - ConceptBank's best mode uses GT support masks (project audit, `RESEARCH_DIRECTION_AUDIT.md`).
- OVRSISBench V2's critique of practice is about dataset fragmentation, class balance and scene diversity. It is not about thresholds, supervision budgets or statistical resolution — [arXiv abs](https://arxiv.org/abs/2604.15652).

### Inferences
- The specific opening the project's measurements occupy appears unoccupied in the published record. Three of its findings fit there:
  - the cost of the benchmark crop itself (the outside of the 512² Potsdam/Vaihingen tile, available in any deployment);
  - per-class decision thresholds under a disclosed label budget;
  - scene-unit uncertainty.

  The Lim et al. prior art must be cited for "tile isolation" in its within-image sense.
- No paper found compares methods at **equal calibration supervision**, even though each reports a per-dataset τ. The project's "calibration (+6 to +10) is worth more than most published steps" therefore has no published counterpart I could find.

### Gaps
- Without full texts I cannot rule out that ReAttnCLIP, TMPA or ProC-SAM3 report a threshold-sensitivity ablation or variance across seeds or splits.
- None of the snippets mentions confidence intervals, multiple runs or scene-level resampling for any RS OVSS method. That is absence of evidence from snippets, not proof of absence.

---

## Q3. Limitations and future work the authors state

### Takeaway
Stated limitations cluster around four things: granularity (patch-level context, boundaries), prompt and text quality, cross-modal misalignment in SAM 3, and benchmark fragmentation. None that I found names the global threshold, the evaluation protocol's tile isolation, or variance as a limitation.

### Cited Findings
- **ConInfer:** it operates *"at the patch level, which limits its capability in fine-grained boundary delineation"*, and pixel-level contextual modelling is future work — [search summary of arXiv 2603.29271](https://arxiv.org/abs/2603.29271).
- **SegEarth-OV:** road extraction is unsatisfactory (best IoU 35.4%), possibly because of the road shape and because some labels are derived from other data. It notes "slight class rename tricks" — [paper](https://arxiv.org/pdf/2410.01768) (local PDF).
- **SegEarth-OV3:** no explicit limitations section in the conclusion of the local v2 PDF — [paper](https://arxiv.org/pdf/2512.08730).
- **ProC-SAM3, on SegEarth-OV3:** it lacks domain-aware prompt calibration and incurs redundant text encoding — [arXiv abs](https://arxiv.org/abs/2606.21863).
- **"Promptable Concept Segmentation from Above":** SAM 3 is *"severely restricted by cross-modal semantic misalignment and finite resolution thresholds"*, with *"systemic vulnerabilities regarding small-scale targets and ambiguous boundaries"* — [arXiv 2607.09583](https://arxiv.org/abs/2607.09583).
- **TMPA:** prior methods *"focus on visual features and neglect text"*, which it addresses with LLM descriptions — [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Yang_Test-Time_Multi-Prompt_Adaptation_for_Open-Vocabulary_Remote_Sensing_Image_Segmentation_CVPR_2026_paper.html).
- **OVRSISBench V2:** fragmented protocols, biased data distributions, and *"limited and isolated datasets"* — [arXiv abs](https://arxiv.org/abs/2604.15652).
- An **external critique of FreeCP** says its *"recovery is controlled by undisclosed per-dataset thresholds"*. This is a machine-review site, not peer review — [Pith](https://pith.science/paper/2508.00557).

### Inferences
- The unflagged weakness common to these papers is the **decision rule and the protocol**: per-dataset thresholds tuned on the evaluation split, tile isolation, and no uncertainty estimates. The project's measurements address it, and no paper lists it as a limitation.

### Gaps
- Limitations sections of ReAttnCLIP, TMPA, ProC-SAM3, CoCo-SAM3, Lim et al., DINO Soars and GeoSeg-OV were not readable.

---

## Q4. Are there 2026 papers that already do per-class calibration, context-aware evaluation, or benchmark-protocol critiques for RS OVSS?

### Takeaway
- **Partial overlaps exist and must be cited:**
  - **Lim et al. 2026**: within-image context for tile isolation.
  - **ConInfer**: joint, contextual inference.
  - **CoCo-SAM3**: label-free cross-class score comparability on SAM 3.
  - **ConceptBank**: target-statistics calibration of SAM 3, possibly with GT supports.
  - **OVRSISBench V2 and OVEarth-Bench**: benchmark-scope critiques.
- **Nothing found does any of these:**
  1. per-class IoU-optimal thresholds or scales for RS OVSS under a disclosed label budget;
  2. evaluation with the orthophoto outside the benchmark tile;
  3. scene- or cluster-level statistical resolution of published method steps;
  4. equal-calibration re-ranking of published methods;
  5. the batch dependence of a published pipeline.

### Cited Findings
- **CoCo-SAM3**: per-class evidence on a comparable scale, synonym aggregation, then cross-class competition, training-free — [arXiv 2604.19648](https://arxiv.org/abs/2604.19648).
- **ConceptBank**: dataset-specific concept bank from target-domain statistics to handle drift, covering remote sensing — [listing](https://awesomepapers.io/computer-vision/papers/2602.06333).
- **Lim et al.**: inter-region and global context in training-free CLIP OVSS for RS — [IEEE Xplore](https://ieeexplore.ieee.org/document/11435891/).
- **ConInfer**: context-aware joint inference — [arXiv 2603.29271](https://arxiv.org/abs/2603.29271).
- **Protocol critiques:**
  - OVRSISBench V2 criticises fragmented protocols — [arXiv 2604.15652](https://arxiv.org/abs/2604.15652).
  - OVEarth-Bench evaluates category breadth and query diversity — [arXiv 2607.27278](https://arxiv.org/html/2607.27278).
  - Dabaja & Celik is an independent zero-/one-shot evaluation of SAM 3 — [arXiv 2607.09583](https://arxiv.org/abs/2607.09583).
- **Threshold fragility in the general training-free OVSS literature** (natural images): Perceptual Anchoring — [arXiv 2608.03991](https://arxiv.org/pdf/2608.03991); vocabulary-free OVSS — [arXiv 2502.11891](https://arxiv.org/html/2502.11891v1); FreeCP — [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Chen_Training-Free_Class_Purification_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf).
- A broad search for a background-threshold sensitivity protocol in training-free OVSS found none — [search results, FreeCP / Perceptual Anchoring / vocab-free](https://arxiv.org/pdf/2604.07723). ⚠️ The search tool's own conclusion; low-strength evidence.

### Inferences
Candidate gaps, ranked by how clearly the published record leaves them open (my judgement):
1. **Equal-supervision, equal-calibration re-evaluation of RS OVSS methods.** Every inspected pipeline tunes its τ per dataset on the reported split, yet no paper compares methods at a matched calibration budget.
2. **The per-class decision rule** (thresholds and scales) for training-free RS OVSS, with its first-order condition. Distinguish it from CoCo-SAM3, which is label-free and changes scores rather than the threshold vector, and from prompt-pool "calibration".
3. **Context outside the benchmark image** (the orthophoto neighbourhood) as an evaluation-protocol finding, including the hazard side (assimilation in SAM 3, contrast in ConInfer). Lim et al. and ConInfer cover only within-image context.
4. **Scene-level uncertainty** and minimum detectable effects for RS OVSS benchmarks. No paper found reports confidence intervals.
5. **Batch dependence** of a published training-free method (ConInfer at `batch_size=50`). Not discussed in any found snippet.

### Gaps
- Because arXiv full texts were unreachable, a 2026 paper doing per-class threshold calibration for RS OVSS that is visible only in its body text, not its abstract, cannot be excluded.
- A follow-up pass with arXiv access should read the related-work and implementation sections of these, in order: CoCo-SAM3 (2604.19648), ConceptBank (2602.06333), ProC-SAM3 (2606.21863), TMPA (CVPR 2026), ReAttnCLIP (CVPR 2026), Lim et al. (IEEE Access 2026), "Looking Beyond the Window" (2603.23030), ActiveSAM (2606.16996) and SatOV (2609.22834).
