# Open-vocabulary and training-free semantic segmentation for remote sensing (2024-2026): recurring gaps and methodological issues

Read-depth legend used below:
- **[full text]**: the paper body was read, either from arXiv HTML through a fetch tool or from extracted PDF text.
- **[config]**: the released GitHub configuration files were read at the stated commit. They were read from local git clones of the official remotes with `git show HEAD:<file>`; no code was run.
- **[abstract/listing]**: only a search snippet, abstract or venue listing was read.
- **[fetch-summary]**: the page was read through a summarising fetch tool, so exact wording may be paraphrased. Points the tool inferred, as opposed to statements in the paper, are marked "(fetch-tool reading; verify)".

Commits read:
- SegEarth-OV: `likyoo/SegEarth-OV` at `3e22a96` (9 Jul 2025).
- SegEarth-OV-3: `earth-insights/SegEarth-OV-3` at `87e5cc1` (24 Apr 2026).
- ConInfer: `Dog-Yang/ConInfer` at `ebaddcc` (14 Apr 2026).

## 1. "Training-free" / "annotation-free" claims vs hidden per-dataset choices (thresholds, class-name rewrites, templates, windows)

### Takeaway
Every training-free remote-sensing OVSS release we inspected sets the background/confidence threshold separately for each dataset. Most also set class-name rewrites and other hyperparameters per dataset. No paper reports which data or labels were used to choose these values. SegEarth-OV3 states openly that thresholds were "slightly adjusted for each dataset to achieve roughly optimal performance". SegEarth-OV and ConInfer do not describe their thresholds in the text at all, but their configs set them per dataset.

### Cited Findings

**SegEarth-OV3 (arXiv 2512.08730) [full text, fetch-summary + config]**
- The paper calls itself "a training-free framework that adapts the prompt-based architecture of SAM 3" and applies SAM 3 "without any training" — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- It states that the background threshold τ and the decoder's initial confidence threshold "are slightly adjusted for each dataset to achieve roughly optimal performance". It does not report which split or data the tuning used, and does not list the values — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- Text prompts are "derived directly from category names" and "some categories are augmented with synonyms". The synonym lists are not given in the paper. For Cityscapes, "terrain" was expanded to "grass, horizontal vegetation, soil, sand" — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- The released configs confirm per-dataset thresholds (`prob_thd` / `confidence_threshold`). Examples:
  - LoveDA 0.5 / 0.5;
  - Potsdam 0.1 / 0.2 (`bg_idx=5`);
  - Vaihingen 0.1 / 0.4;
  - UAVid 0.3 / 0.3;
  - OpenEarthMap 0.1 / 0.1, plus `slide_crop=512, slide_stride=512` (the only RS config with sliding windows);
  - iSAID 0.5 / 0.4;
  - UDD5 0.1 / 0.5;
  - VDD 0.3 / 0.5;
  - xBD 0.1 / 0.1;
  - S2Looking 0.6 / 0.5;
  - GID 0.1 / 0.1.
  
  Source: [SegEarth-OV-3 configs](https://github.com/earth-insights/SegEarth-OV-3/tree/87e5cc1/configs), e.g. [cfg_loveda.py](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cfg_loveda.py).
- The released class files rewrite names for each dataset:
  - LoveDA: `building,house`, `barren,bareland,soil`, `forest,tree`;
  - OpenEarthMap: `building,roof,house`, `tree,forest`, `water,river`;
  - Potsdam and Vaihingen: plain `road, building, grass, tree, car, clutter`.

  Source: [cls_loveda.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_loveda.txt), [cls_openearthmap.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_openearthmap.txt), [cls_potsdam.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_potsdam.txt).
- ConceptBank describes SegEarth-OV3 as using "manually rewritten class names" — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).

**SegEarth-OV (CVPR 2025; arXiv 2410.01768) [full text, fetch-summary + config]**
- SimFeatUp is described as restoring spatial information "in a training-free style", but it is trained on 16k unlabelled Million-AID images. The authors concede it "needs to be trained on a few images-only data beforehand" and argue the method "can still be seen as a training-free method" — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- The paper names only two tuned hyperparameters, γ = 0.1 and λ = 0.3, the latter "for all datasets". No background probability threshold is described in the text (fetch-tool reading; verify) — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- The released configs nonetheless set `prob_thd` per dataset. The base config holds `cls_token_lambda=-0.3`, which is the λ above.
  - LoveDA 0.3; Potsdam 0.1; Vaihingen 0.1; OpenEarthMap 0.1; UAVid 0.3; VDD 0.3; UDD5 0.4; iSAID 0.4;
  - Inria 0.6; WBS-SI 0.6; WHU-aerial 0.6; WHU-sat-II 0.7;
  - DeepGlobe, Massachusetts and SpaceNet roads 0.7; CHN6-CUG 0.8; xBD 0.0.

  Source: [SegEarth-OV configs](https://github.com/likyoo/SegEarth-OV/tree/3e22a96/configs); [base_config.py](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/base_config.py); [cfg_potsdam.py](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/cfg_potsdam.py).
- Class rewrites in the paper: "building" becomes {"building", "house", "roof"}, and "the highest probability sub-class" sets the class score. The template is the OpenAI ImageNet one ("a photo of a {class name}") — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- The released files go further on some datasets:
  - Potsdam: `road,parking lot`, `low vegetation`, `clutter,background`;
  - Vaihingen: `impervious surface`, `low vegetation`, `clutter`;
  - LoveDA: `building,roof,house`.

  Source: [cls_potsdam.txt](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/cls_potsdam.txt), [cls_vaihingen.txt](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/cls_vaihingen.txt).

**ConInfer (CVPR Findings 2026; arXiv 2603.29271) [full text, fetch-summary + config]**
- The paper says "our framework is entirely training-free and orthogonal to existing methods" and does "not alter or fine-tune any model parameters". However, it fits a GMM by EM per scene at inference — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- The paper reports no background threshold, and its temperature τ is not given (fetch-tool reading; verify) — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- The released configs set these per dataset:
  - `prob_thd`: LoveDA 0.8, Potsdam 0.1, Vaihingen 0.1, UAVid 0.5, VDD 0.5;
  - `attn_lambda`: Vaihingen and UAVid 0.1 against a base of 0.6;
  - `logit_scale=5`, `gmm_temp=50`;
  - `batch_size=50` with `Resize(448,448, keep_ratio=False)`.

  Source: [ConInfer configs_ConInfer](https://github.com/Dog-Yang/ConInfer/tree/ebaddcc/configs_ConInfer), e.g. [cfg_loveda.py](https://github.com/Dog-Yang/ConInfer/blob/ebaddcc/configs_ConInfer/cfg_loveda.py).
- The DINOv3 backbone also changes by dataset: ViT-H+/16 for VDD and UAVid, ViT-L/16 for the others — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- The class names are rewritten per dataset (paper Table 5). For LoveDA they are "background, roof, road, river, barren, forest, agricultural" — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).

**ProC-SAM3 / "Prompt-Calibrated SAM 3" (arXiv 2606.21863v2, IEEE submission) [full text, PDF extracted]**
- It calls itself "training-free and GT-free". It builds an offline prompt pool "once per dataset using Qwen3-VL-8B under constraint files" through "image-conditioned expansion". The paper does not say which images condition the expansion, or whether they are test images — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- Prompt batch size is 1 for UDD5, VDD and UAVid and 4 for the other datasets. The image encoder runs in half precision — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- Table III (UDD5 / OEM / LoveDA average) shows the prompt-construction choice moves mIoU by 12 points:
  - class names 51.4;
  - open-ended MLLM prompts 44.1;
  - constraint-guided pool 56.1.

  The prompt-construction ablation is run on the same benchmarks that are reported — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).

**ConceptBank (arXiv 2602.06333) [full text, fetch-summary]**
- It calls itself "parameter-free", not training-free. The bank is built from the "support set (training split)" of each target dataset with ground-truth masks: for example, 2,522 LoveDA images, with Top-K mining at K = 10. It states that "No gradient-based updates or support samples are used during inference" — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- ProC-SAM3 characterises ConceptBank as relying "on ground-truth annotations", "limiting applicability to unannotated scenarios" — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).

**TMPA, from this project's own record [not re-read this session]**
- The repo notes record that TMPA's paper says "without relying on labeled data". Its released code sets per-dataset `prob_thd` (nine values, 0.00-0.42) and learning rates (1e-5 to 2e-2) that the paper does not report. Source: project notes `/home/priyanshu/fable-ovss/CLAUDE.md` §6 ("Owed to the user"). This is an internal record; re-verify against the TMPA repo before citing.

### Inferences
- The pattern repeats across three code-released training-free methods: per-dataset `prob_thd` spanning 0.0-0.8 in configs, with no reported selection procedure. The SegEarth-OV and ConInfer papers do not mention the threshold at all.
- Because these values are almost certainly picked by looking at benchmark mIoU, "training-free" in this literature means "no gradient training". It does not mean "no use of target labels". This matches the project's wording rule: "selection of the published threshold is not reported".
- The same benchmark is run with different vocabularies across papers. For Potsdam, SegEarth-OV uses `road,parking lot` / `low vegetation` / `clutter,background`, while SegEarth-OV3 uses `road` / `grass` / `clutter`. Cross-paper tables therefore mix model changes with vocabulary changes.
- ProC-SAM3's Table III suggests prompt choice alone can be worth several mIoU points. This makes un-ablated per-dataset rewrites a significant confound.

### Gaps
- SkySense-O (CVPR 2025): the CVF PDF returned 403, so its configs were not checked. Only listing and abstract information is known: Sky-SA dataset, 14 datasets, 4 tasks — [CVF listing](https://openaccess.thecvf.com/content/CVPR2025/html/Zhu_SkySense-O_Towards_Open-World_Remote_Sensing_Interpretation_with_Vision-Centric_Visual-Language_Modeling_CVPR_2025_paper.html), [GitHub](https://github.com/zqcrafts/SkySense-O) [abstract/listing].
- CASS, ProxyCLIP-on-RS, CorrCLIP-on-RS, GeoSeg-OV, TerraMesh-Masks and "Decouple-and-Rectify" were not read in this session; no remote-sensing paper with that last title was found. CoCo-SAM3 (arXiv 2604.19648) is a general-scene OVSS paper. Its PDF text could not be extracted, so nothing beyond title and authors is claimed — [arXiv 2604.19648](https://arxiv.org/pdf/2604.19648).
- ReAttnCLIP (CVPR 2026), RSCLIP (J-STARS 2026), ActiveSAM (arXiv 2606.16996) and VIP (arXiv 2605.12325) are known only from ProC-SAM3's Table I and were not read.
- ProC-SAM3's code (github.com/YanghuiSong/ProC-SAM3) and constraint files were not inspected.

## 2. Background/clutter class handling and its effect on reported mIoU

### Takeaway
How the catch-all class is handled differs across papers, and this difference is part of the method:
- a probability threshold that sends pixels to background;
- `bg_idx` on Potsdam and Vaihingen;
- renaming "clutter" to "background";
- excluding background from IoU (GSNet);
- merging background into "unlabeled" for training.

No paper we read reports mIoU both with and without the catch-all class.

### Cited Findings
- SegEarth-OV3 assigns "pixels with a maximum probability below a threshold" to background "(if it exists)". Per-dataset handling of background is not specified — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- In the configs, Potsdam and Vaihingen set `bg_idx=5` (clutter), UDD5 sets `bg_idx=4`, and LoveDA and UAVid list `background` as a prompted class — [SegEarth-OV-3 configs](https://github.com/earth-insights/SegEarth-OV-3/tree/87e5cc1/configs).
- SegEarth-OV: "we rename 'clutter' to 'background'" for all methods — [arXiv 2410.01768](https://arxiv.org/html/2410.01768). Its Potsdam class file lists `clutter,background` — [cls_potsdam.txt](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/cls_potsdam.txt).
- ConInfer's single-class extraction builds background as a "miscellaneous category" from negatives (forest, vegetation, bare land, river, paved road) — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- GSNet merges background labels into one "unlabeled" class, excludes background gradients in training, and excludes background IoU at test — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- ConceptBank splits natural-scene results into "with background" and "without background" protocols. All four RS datasets it uses include an explicit background class — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- AerOSeg does not describe background handling (fetch-tool reading) — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).
- In this project's own measurements, abstaining to the catch-all raises land-cover (real-class) mIoU. Removing catch-all pixels shifted LoveDA's catch-all IoU from 47.5 to 35.7 under one context method while real-class mIoU rose. Source: project record `/home/priyanshu/fable-ovss/CLAUDE.md` §5-6 (internal, not literature).

### Inferences
- On LoveDA, Potsdam and Vaihingen the threshold mainly decides how many pixels go to background or clutter. Since that threshold is tuned per dataset (§1), part of the reported mIoU is a tuned trade-off between the catch-all class and the real classes.
- Results with and without background are not comparable across papers: GSNet excludes background, while SegEarth-OV3 and ConceptBank include it.

### Gaps
- No paper reports mIoU with and without background on RS benchmarks, so we found no published estimate of how much the threshold choice shifts it.
- SkySense-O's background protocol was not read.

## 3. Seen/unseen class splits in trained OV methods; leakage of class concepts

### Takeaway
The trained remote-sensing OV methods do not use a strict unseen-class protocol:
- **GSNet** trains on a corpus that includes LoveDA and OpenEarthMap and "do[es] not restrict our evaluation to novel classes".
- **RSKT-Seg** trains on DLRSD or iSAID and counts the training dataset in its eight-dataset averages, over "partially disjoint" class sets.
- **AerOSeg** draws its seen and unseen splits from the same dataset, with no stated criterion for choosing them.
- **Pi-Seg** (OVRSISBenchV2) keeps class overlap on purpose, and is the only one to state image-disjointness.

### Cited Findings
- **GSNet (AAAI 2025):**
  - LandDiscover50K (51,846 images, 40 classes) is assembled from OEM, LoveDA, DeepGlobe, SIOR, SOTA, DOTA, DIOR, xBD, Inria, SpaceNet and others — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/33022).
  - Tests are FLAIR, FAST, Potsdam and FloodNet. The paper does "not restrict our evaluation to novel classes as a prerequisite", and says Potsdam emphasises in-vocabulary performance.
  - Label-set similarity to the training set (Tab. 7): FAST 0.79, FLAIR 0.69, Potsdam 0.69, FloodNet 0.71. No per-class seen/unseen breakdown is given.

  Source: [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- **RSKT-Seg / OVRSISBench (AAAI 2026):**
  - Trained on DLRSD or iSAID. Evaluated on DLRSD, iSAID, LoveDA, Potsdam, UAVid, UDD5, Vaihingen and VDD with "partially disjoint category sets".
  - Table 1 includes the training dataset in the "Mean of All Datasets" (fetch-tool reading; verify).
  - Overlap counts appear only in Fig. 2(b).

  Source: [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/37521).
- **AerOSeg (CVPR Workshops 2025):** train and test come from the same dataset (iSAID, DLRSD, OEM, all at 256×256). "Only the seen classes are available during training, while all classes are used during inference". The split is given only by colour coding in Table 1, with no stated selection criterion — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1); venue per [mlanthology](https://mlanthology.org/cvprw/2025/dutta2025cvprw-aeroseg).
- **Pi-Seg / OVRSISBenchV2 (arXiv 2604.15652):**
  - Criticises that "evaluations generally rely on individual training sources and source-dependent downstream configurations".
  - Keeps partial taxonomy overlap on purpose to test seen-category transfer, and states that "no downstream evaluation image is included in GlobalRSOV95K" (about 94,620 images from FAST, SIOR and SOTA).

  Source: [arXiv 2604.15652](https://arxiv.org/html/2604.15652).
- **ConceptBank** uses target-dataset training-split masks, so every evaluated class is "seen" through labelled crops. Its RS gains over SegEarth-OV3 come from that supervision: LoveDA 49.4 vs 47.4, Potsdam 60.5 vs 57.8, Vaihingen 63.0 vs 60.8, iSAID 35.4 vs 27.6 — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- **SCORE (ICCV 2025, instance segmentation)** establishes OV RS instance-segmentation benchmarks across datasets [abstract/listing] — [arXiv 2507.12857](https://arxiv.org/abs/2507.12857). Its split was not read.
- **Project measurement (internal):** RSKT-Seg with released DLRSD weights trails SAM 3 SegEarth-OV3 by +20.34 mIoU on average over unseen-class cells, and the lead is no smaller on seen classes. Source: `/home/priyanshu/fable-ovss/CLAUDE.md` §6 (RSKT-Seg priced).

### Inferences
- "Open-vocabulary" in the trained RS line mostly means cross-dataset transfer with heavy concept overlap, not novel-class recognition. LoveDA in GSNet's training corpus, and DLRSD in RSKT-Seg's averages, inflate any "generalisation" reading.
- A conservative "strict concept map" seen/unseen split, with classes defined by concept rather than by name string, is absent from all the papers we read.

### Gaps
- Exact seen/unseen class lists for AerOSeg (colour coding lost) and RSKT-Seg (Fig. 2(b)) were not recoverable from text.
- SkySense-O's training corpus (Sky-SA) overlap with its test sets was not checked.

## 4. Evaluation protocol inconsistencies; re-implemented baselines differing from published numbers

### Takeaway
The same benchmark name hides different protocols:
- input sizes of 448 (long side), 448×448 (aspect ratio not kept), 1008×1008, 640→384 slide, or 256×256;
- different splits (validation, test, or a random 20%);
- different crop schemes.

Re-implementations disagree with the published numbers by up to about 6 mIoU. The largest case is ProC-SAM3's reproduction of SegEarth-OV3 on LoveDA: 41.6 against 47.4 published.

### Cited Findings
- SegEarth-OV resizes to "long side of 448" with "slide inference with a 224 × 224 window and 112 stride". It uses validation sets for OEM, LoveDA, iSAID, Potsdam, Vaihingen and UDD5, test sets for UAVid and VDD, and "a random 20% test split" for WBS-SI — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- SegEarth-OV3 resizes to 1008×1008. Sliding windows are mentioned only for one large image. Splits and class mappings per dataset are not specified — [arXiv 2512.08730](https://arxiv.org/html/2512.08730). In its config, only OpenEarthMap slides, with 512/512 — [cfg_openearthmap.py](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cfg_openearthmap.py).
- ConInfer resizes to 448×448 "without sliding windows". iSAID and UAVid use dataset-specific crops, e.g. iSAID becomes 11,644 images (patch 896, overlap 384) — [arXiv 2603.29271](https://arxiv.org/html/2603.29271). The config uses `keep_ratio=False` — [cfg_loveda.py](https://github.com/Dog-Yang/ConInfer/blob/ebaddcc/configs_ConInfer/cfg_loveda.py).
- GSNet resizes to 640×640 and slides 384×384 patches. Its Potsdam test set is 5,472 patches of 512×512 — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- AerOSeg uses 256×256 crops for everything — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).
- **Baseline discrepancies:**
  - ConInfer lists SegEarth-OV at LoveDA 35.79 and Potsdam 47.94 — [arXiv 2603.29271](https://arxiv.org/html/2603.29271). SegEarth-OV3's table lists SegEarth-OV at LoveDA 36.9 — [arXiv 2512.08730](https://arxiv.org/html/2512.08730). ProC-SAM3 lists 36.9 / 48.5 — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
  - ProC-SAM3 reproduces SegEarth-OV3 at LoveDA 41.6, Potsdam 57.2, iSAID 26.0, OEM 41.0 and UAVid 54.7, "evaluated using the SegEarth-OV3 class definitions". SegEarth-OV3's own paper reports LoveDA 47.4 and Potsdam 57.8 — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863), [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
  - ConceptBank's own reproduction of SegEarth-OV3 gives LoveDA 47.4, Potsdam 57.8, Vaihingen 60.8 and iSAID 27.6 — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
  - This project reproduces LoveDA 47.38 with the released code and config — `/home/priyanshu/fable-ovss/CLAUDE.md` §4 (internal).
- SegEarth-OV3's general-scene comparison: the authors "refine category names" for VOC20 and Cityscapes. The paper does not say whether the baselines got the same names (fetch-tool reading) — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- SegEarth-OV3 does not say whether its RS baselines were rerun or copied. Rows marked † in Table 5 are copied from Su et al. (2026) — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- SegEarth-OV does not state whether its RS baselines were re-implemented — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- RSKT-Seg says "training and evaluation splits are consistent across all methods" but does not say whether baselines were retrained. Its input size is not stated — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).
- GSNet retrains baselines under two settings (COCO-Stuff pre-trained, or LandDiscover50K only). Its headline "3.54%" margin appears to compare against a CAT-Seg number from the other setting (fetch-tool reading; verify against Tab. 2) — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- ProC-SAM3 notes that averages are "computed over available entries" for methods that do not report all datasets — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- **Internal inconsistencies in ConInfer:** Vaihingen is 29.73 in Table 8 (λ = 0.6) but 31.37 in Tables 1 and 6. xBD is 41.82 in Table 9 but 41.34 in Table 3 (fetch-tool reading; verify) — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- **ConInfer batch dependence (internal measurement):** at its published `batch_size=50`, LoveDA / Potsdam read 39.79 / 50.52. At batch 8 they read 36.99 / 47.32. The sorted order beats all 23 random orders. The paper reports no sensitivity to group size or order — `/home/priyanshu/fable-ovss/CLAUDE.md` §4, §5 (internal); [arXiv 2603.29271](https://arxiv.org/html/2603.29271).

### Inferences
- A roughly 6-point disagreement on LoveDA between two independent reproductions of SegEarth-OV3 (ProC-SAM3 41.6 vs ConceptBank and this project 47.4) is about as large as most claimed improvements. The likely cause is per-dataset thresholds or vocabulary not being carried over, which is untested. Numbers across papers are not comparable without a shared config.
- ConInfer's batch and order dependence shows how an unreported inference setting (group size) can carry about 3 mIoU in a method labelled training-free.

### Gaps
- We could not determine why ProC-SAM3's SegEarth-OV3 reproduction is lower; its code was not inspected.
- SkySense-O's protocol and baseline sources were not read.

## 5. Statistical reporting and cross-dataset generalisation claims

### Takeaway
Every paper read reports single-run point estimates, with no seeds, intervals or significance tests, even when the margins are 1-3 mIoU. Pi-Seg is the one exception that mentions seed stability, in an appendix not read. Ablations are routinely run on the reported test sets.

### Cited Findings
- No variance, error bars, multiple runs or seeds are reported in:
  - SegEarth-OV3 — [arXiv 2512.08730](https://arxiv.org/html/2512.08730);
  - SegEarth-OV — [arXiv 2410.01768](https://arxiv.org/html/2410.01768);
  - ConInfer — [arXiv 2603.29271](https://arxiv.org/html/2603.29271);
  - ConceptBank — [arXiv 2602.06333](https://arxiv.org/html/2602.06333);
  - GSNet — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1);
  - RSKT-Seg — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2);
  - AerOSeg — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1);
  - ProC-SAM3 — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- Pi-Seg refers to random-seed stability in Appendix A.4.2. That appendix was not read — [arXiv 2604.15652](https://arxiv.org/html/2604.15652).
- GSNet uses its test sets for ablations (Tabs. 3, 4, 6). No held-out model-selection split is described — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- ProC-SAM3 ablates on UDD5, OEM and LoveDA, which are reported benchmarks — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- SegEarth-OV3's fusion ablation covers four datasets: on LoveDA, instance-only 32.2, semantic-only 35.4, fused 47.4. Presence filtering has only a qualitative figure — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- **Internal evidence on the statistical unit:** scene-level design effects are 3.23-8.24. Seven of 26 tile-significant steps lose significance at the scene unit. LoveDA's random tile split means 36% of evaluation tiles touch a labelled tile. Source: `/home/priyanshu/fable-ovss/CLAUDE.md` §5-6 (internal).

### Inferences
- Gains of 1-4 mIoU (e.g. ConceptBank +2.0 on LoveDA, ProC-SAM3 +3.9 average) are reported without uncertainty. Tiles within a scene are correlated, so naive tile-level intervals would also overstate significance.
- "Generalisation" is claimed from cross-dataset tables whose training corpora overlap with test concepts (§3), and whose hyperparameters were tuned per target (§1).

### Gaps
- No RS OVSS paper reporting scene-level or bootstrap intervals was found in this session.

## 6. Cost reporting

### Takeaway
Cost reporting is uneven:
- SegEarth-OV, SegEarth-OV3 and ConInfer report no inference time or memory.
- ConceptBank, RSKT-Seg, GSNet and ProC-SAM3 report FPS, FLOPs or construction time, but without matched hardware. The paper text also shows inconsistencies.
- LLM-based prompt construction cost goes unreported.

### Cited Findings
- SegEarth-OV3 reports no runtime, memory or compute cost. It notes only "No test-time augmentation or extra post-processing method" — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- SegEarth-OV reports only SimFeatUp training ("two 4090 GPUs to train 1 epoch with batch size set to 8") — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- ConInfer gives hardware only (one RTX 4090), with no runtime or memory — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- ConceptBank:
  - offline construction takes 1.9-22.1 min per dataset;
  - relative FPS is 1.25× against 1.00× for single-prompt SAM 3 and 0.18× for multi-prompt SAM 3;
  - prompt expansion uses GPT-5.2, with cost not reported.

  Source: [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- RSKT-Seg reports 65.11 ms against Cat-Seg's 114.88 ms, with timing hardware not stated. That is about 1.8×, against the abstract's "about 2×". The trainable parameter count is 59.89M in Table 8 but "only 29.89 M" in the text (fetch-tool reading; verify) — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).
- GSNet reports 243M parameters, 29M of them trainable, and 2,160 GFLOPs, against CAT-Seg's 660 GFLOPs — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- ProC-SAM3 reports FPS with and without its batching, e.g. Potsdam 1.35 → 2.42 and LoveDA 0.66 → 1.01 on an RTX 4090. It attributes part of the gain to replacing fp32 with bf16, and Qwen3-VL is "unloaded from GPU memory before SAM3 inference" — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- Pi-Seg reports 155.6M parameters against CAT-Seg's 154.3M, and 66.89 against 66.30 FPS — [arXiv 2604.15652](https://arxiv.org/html/2604.15652).

### Inferences
- Speed comparisons between SAM 3-based methods mix precision changes (bf16 vs fp32) with algorithmic changes, so FPS gains are not attributable to the method alone.
- The cost of MLLM- or LLM-based prompt construction is a hidden per-dataset cost in ConceptBank and ProC-SAM3.

### Gaps
- No paper reports memory together with s/tile and the number of forward passes in one table for the training-free SAM 3 pipelines.

## 7. What the papers list as limitations

### Takeaway
Explicit limitations sections are rare. SegEarth-OV3, SegEarth-OV and AerOSeg have none. The limitations stated elsewhere are about failure cases, not about protocol (threshold selection, label use, leakage).

### Cited Findings
- **SegEarth-OV3** has no limitations section. On GID, "the performance of SegEarth-OV3 (42.2% mIoU) is lower than that of SegEarth-OV (46.3% mIoU)", attributed to "a notable domain gap for SAM 3" and "blurred textures". The authors call the work "a preliminary exploration" — [arXiv 2512.08730](https://arxiv.org/html/2512.08730).
- **SegEarth-OV** lists only difficult cases: "The special shape of the road makes it difficult to be extracted in a training-free OVSS manner" — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- **ConInfer:** patch-level operation "limits its capability in fine-grained boundary delineation", and roof tiles are misclassified as background on UDD5 — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- **ConceptBank:** fixed taxonomies and static prompts constrain OVS. Concept drift and annotation inconsistency are hard to separate, and calibration cannot fully resolve subjective labelling rules — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- **RSKT-Seg:** shadows cause misclassification, and the model cannot separate low vegetation from trees without height. Depth is proposed as future work — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).
- **Pi-Seg:** it does not win on every dataset, and fine-grained classes (ship, airplane) get confused with "vehicle", attributed to coarse "a photo of {class}" prompts — [arXiv 2604.15652](https://arxiv.org/html/2604.15652).
- **GSNet:** substituting RemoteCLIP degrades performance, and "More complex structures can be used to further improve the performances" — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- **AerOSeg:** no limitations section. The fetch tool noted that its SegEarth-OV comparison (supplementary Table 8) uses a different setup, with all-class mIoU against h-mIoU — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).

### Inferences
- None of the papers lists among its limitations the per-dataset threshold or vocabulary selection, the dependence on target labels for that selection, the absence of variance, or seen/unseen leakage. These are the gaps an audit-style paper can address.

### Gaps
- Limitations of SkySense-O, SCORE, CASS, SegEarth-R1 and the 2026 CLIP papers (ReAttnCLIP, RSCLIP) were not read. SegEarth-R1 (arXiv 2504.09644) is a supervised LLM reasoning-segmentation method (EarthReason, 5,434 masks) — [arXiv 2504.09644](https://arxiv.org/abs/2504.09644) [abstract/listing]. It is outside the training-free scope.
