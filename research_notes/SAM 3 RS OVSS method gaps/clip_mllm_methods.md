# CLIP-family and MLLM-based open-vocabulary segmentation for remote sensing (2025-2026): assumptions, own-table failures, benchmark findings, and method-fixable gaps

Scope: method-fixable gaps only. Evaluation-accounting points already made in `reports/Remote sensing segmentation research gaps.md` are not repeated: per-dataset thresholds, single runs, split leakage, copied baselines, and uncounted labels. Where a point overlaps, it is cited once and not developed.

Read-depth legend:
- **[full text, fetch]**: arXiv HTML read through the summarising fetch tool. Numbers are quoted from its table extraction. A "(verify)" flag marks a fetch-tool inference.
- **[full text, PDF]**: the PDF was downloaded and converted with `pdftotext`, and the text was read directly.
- **[prior note]**: read in an earlier session and recorded in `research_notes/Remote sensing segmentation research gaps/open_vocabulary.md`. It was not re-read here.
- **[abstract]**: abstract, catalogue record or API metadata only.
- **[internal]**: this project's own measurements (CLAUDE.md, results/), not literature.

Not accessible or not read, stated up front:
- *Large multimodal model for OVSS of RS images* (Liu et al., Eur. J. Remote Sens.): tandfonline returned HTTP 403 for both the HTML and the PDF, so only the Semantic Scholar metadata and abstract were read.
- SkySenseGPT and GeoRSMLLM: not read. No search result was returned for GeoRSMLLM.
- EarthDial and GeoGround: abstract only.
- SkySense-O: not read in this session or the prior one (CVF 403 earlier).
- OpenEarth-OVS44 Fig. 4 (per-class IoU bar chart): the PDF text extraction loses the bar values, so no per-class numbers from it are given.
- OVEarth-Bench: the last 7.5k of 207k characters were not read. Pi-Seg: the final 49k characters were not read, including the seed-stability appendix A.4.2.

---

## Q1. What do these methods assume (class names, thresholds, templates, LLM descriptions, image size/GSD, catch-all)?

### Takeaway
Every CLIP-family method in this set reduces a class to its name in a short template, with "a photo of {class}" by far the most common. The trained ones also assume a fixed base-class vocabulary, training data with the same look, and a fixed input crop (256–640 px). The catch-all is handled ad hoc: excluded, merged into "other", built from negative words, or thresholded. The MLLM methods add an assumption, never tested: that LLM-written text (category standards, scene type, click coordinates) is more reliable than the name it replaces.

### Cited Findings

#### Per-paper notes (assumptions)

**SegEarth-OV (CVPR 2025, arXiv 2410.01768) [full text, fetch; configs in prior note]**
- Template: the OpenAI ImageNet template ("a photo of a {class name}").
- Input: long side resized to 448, 224 px sliding window with stride 112.
- γ = 0.1 and λ = 0.3 "for all datasets" — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- SimFeatUp is trained on 16k unlabelled Million-AID images ("needs to be trained on a few images-only data beforehand") — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- The paper motivates the method by "stuff" (grassland, cropland, roads, forests) occupying "much more area than things", and by object size spanning metres to kilometres — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).

**GSNet (AAAI 2025, arXiv 2412.19492) [full text, fetch]**
- Architecture: a CLIP ViT-B/16 generalist plus a frozen DINO ViT-B/8 specialist, pretrained self-supervised on LandDiscover50K images.
- Template: plain "A photo of a {class}", with no handcrafted prompts.
- Input: resized to 640×640 at inference and slid in 384 patches.
- Background is excluded from training gradients and from IoU "because its definition varies across source datasets".
- Source: [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).

**AerOSeg (CVPRW 2025, arXiv 2504.09203) [full text, fetch]**
- Templates: four RS templates per class ("A satellite image of a [CLS]", "An aerial image of a [CLS]", …).
- Rotations: four (0/90/180/270°), with a frozen SAM ViT-L as the guidance encoder.
- Data: everything is cut to 256×256. Seen and unseen classes are drawn from the same dataset, train and test.
- Background handling is not described.
- Source: [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).

**SCORE (ICCV 2025, arXiv 2507.12857) [full text, fetch]**
- Task: open-vocabulary *instance* segmentation. Test category names are known at inference.
- Encoders: frozen RemoteCLIP ViT-L/14 for context, frozen general CLIP for out-of-vocabulary classification.
- Training: one source dataset (iSAID or SIOR), inputs resized to 512×512.
- Templates: Sec. 3.5 ("satellite imagery of …") and Sec. 4.2 (RESISC45 templates) disagree.
- Source: [arXiv 2507.12857](https://arxiv.org/html/2507.12857).

**RSKT-Seg / OVRSISBench (AAAI 2026, arXiv 2509.12040) [full text, fetch]**
- Architecture: CLIP ViT-B/16 or ViT-L/14@336, with four rotations, plus a DINO encoder pretrained on RS data (taken from GSNet).
- "Multiple prompt templates"; the number is not stated.
- Training: one source dataset (DLRSD or iSAID).
- Input size, class-name handling and background handling are not stated.
- Source: [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).

**ConInfer (CVPR Findings 2026, arXiv 2603.29271) [full text, fetch]**
- Input: 448×448 with no sliding window. Output is patch-level, then upsampled.
- Context: a GMM over DINOv3 patch features, fitted per scene. DINOv3 is ViT-H+/16 for VDD and UAVid, ViT-L/16 elsewhere.
- GMM settings: uniform mixture weights; the temperature τ is not given.
- Class names: a synonym set per class (Table 5).
- Background: for single-class extraction it is a "miscellaneous" category built from negative words (forest, vegetation, bare land, river, paved road).
- Source: [arXiv 2603.29271](https://arxiv.org/html/2603.29271).

**Pi-Seg / unified multi-domain benchmark (arXiv 2604.15652v3) [full text, fetch, partial]**
- Encoders: frozen CLIP. Learnable perturbation distributions on text and image features.
- Template: "a photo of {class}". No MLLM and no class descriptions.
- Input: 384×384 (ViT-B) or 336×336 (ViT-L).
- Training corpus: GlobalRSOV95K (94,620 images, 35 classes, from FAST, SIOR and SOTA).
- Source: [arXiv 2604.15652](https://arxiv.org/html/2604.15652).

**Training-free text-based RS segmentation (Sosa et al., arXiv 2602.17799, Feb 2026) [full text, fetch; final 35k characters (references) not read]**
- OVSS path: no LLM at all. SAM-L proposes masks from a 29×29 click grid, and CLIP ViT-B/16 keeps a mask if more than 50% of its pixels have foreground probability > 0.5.
- Template and names: the ImageNet template, with class renames "following SegEarth-OV" (their Table 9).
- Input: CLIP at 448 long side with a 224/112 slide; SAM at native resolution up to 1024.
- Background: unassigned pixels stay background.
- LLM role: only in the referring/reasoning path. GPT-5 (zero-shot) or Qwen3-VL-2B (LoRA-fine-tuned) outputs positive and negative click coordinates as text for a frozen SAM.
- The LLM never defines classes or rewrites prompts.
- Source: [arXiv 2602.17799](https://arxiv.org/html/2602.17799).

**TSMNet (Dai et al., arXiv 2604.24125, Apr 2026; "Integrating Object-Level Label and Scene-Level Semantic Features for Multimodal RS") [full text, PDF]**
- Architecture: optical + SAR pseudo-Siamese ViT encoders, a CLIP text encoder with the template "a photo of a [CLS]" plus learnable context, and a BERT branch for scene-level descriptions.
- Text input: hand-written scene descriptions for every image pair ("Each pair of images is manually labeled with detailed text descriptions").
- Inference: the method figure lists "a set of text descriptions" as a network input. The inference section describes only class-name encoding, so whether a human description is needed at test time is unclear.
- Catch-all: "we classify them as 'other' categories for unified training".
- Data: 256×256 tiles. A random 800 tiles train and the rest test; there is no unseen-class split (see Q2).
- Source: [arXiv 2604.24125](https://arxiv.org/pdf/2604.24125).

**Large multimodal model for OVSS of RS images (Liu, Chen, Yu, Feng, Yue, Yu; Eur. J. Remote Sens., published online 30 Dec 2024, DOI 10.1080/22797254.2024.2447344) [abstract]**
- LLaVA "interprets the images and vocabulary". SAM extracts visual features, and both feed a mask decoder.
- Evaluated on categories such as airplanes, ships, rivers and lakes.
- Training data, splits, numbers and failure cases could not be read (HTTP 403).
- Source: [Semantic Scholar record](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1080/22797254.2024.2447344?fields=title,authors,year,venue,abstract); [DOI](https://doi.org/10.1080/22797254.2024.2447344).
- Note on the date: the publication date is 30 Dec 2024. The user's "2025" is probably the volume year (unverified).

**GR-CoT (Zhou et al., arXiv 2602.08206v2, May 2026) [full text, fetch]**
- Model: Qwen-VL-Max (cited to the Qwen3-VL report; the exact version is unclear). Prompting only; no training is described.
- Offline: the MLLM writes per-class "category standards" covering morphology, spectral-spatial attributes and spatial exclusivity, and resolves confusable pairs (greenhouse and plastic mulch → agriculture).
- Online, per image: it anchors a macro scene type (urban, rural or industrial), lists visual evidence and uncertain regions, and keeps the classes that pass a "verify" step. That step is not specified.
- Downstream segmenter: never named. Its "OVSeg only" row equals the RSKT-Seg GID5 row exactly (42.20 / 61.40), which suggests the segmenter is RSKT-Seg (inference).
- Templates, thresholds and background handling are not specified.
- Source: [arXiv 2602.08206](https://arxiv.org/html/2602.08206).

**MM-OVSeg (CVPR 2026, arXiv 2603.17528) [full text, fetch]**
- Inputs: a co-registered SAR image is required at test time.
- Prompt: "a photo of {CLASSLIST}".
- Training: CLIP is trained; the SAR DINO encoder is aligned on 25,087 RGB–SAR pairs (SpaceNet6, DFC2023).
- Clouds: every cloudy test condition uses *synthetic* clouds.
- Unseen classes: road and water in every dataset (plus building on OEM).
- Source: [arXiv 2603.17528](https://arxiv.org/html/2603.17528v1); venue per [CVPR 2026 poster page](https://cvpr.thecvf.com/virtual/2026/poster/38871).

**Pixel-output RS MLLMs**
- **GeoPixel** (arXiv 2501.13925) [full text, fetch]:
  - Model: IXC-2.5 7B with LoRA, a frozen CLIP ViT-L/14 at 560, a frozen SAM-2 encoder and a trained pixel decoder.
  - Training data: GeoPixelD, built from iSAID crops. Scene captions are generated by IXC, phrases are merged and paraphrased by Llama-3.1-8B, and about 350 man-hours of manual curation were spent.
  - Source: [arXiv 2501.13925](https://arxiv.org/html/2501.13925).
- **GeoMag** (arXiv 2507.05887) [full text, fetch]:
  - Model: LLaVA-v1.5-7B with LoRA, frozen SAM2 and a trained pixel decoder.
  - Its own training data is not specified.
  - Source: [arXiv 2507.05887](https://arxiv.org/html/2507.05887v2).
- **GeoGround** (arXiv 2411.11904) [abstract]: box, oriented-box and mask grounding "through the Text-Mask technique" with no added decoder — [arXiv 2411.11904](https://arxiv.org/abs/2411.11904).
- **EarthDial** (arXiv 2412.15190) [abstract]: the task list ("classification, detection, captioning, question answering, visual reasoning, and visual grounding") includes no segmentation. It covers multispectral, SAR and multi-temporal inputs — [arXiv 2412.15190](https://arxiv.org/abs/2412.15190).
- **SkySenseGPT**: a search summary says GeoPixel's comparison table lists it as having no pixel-level output (not verified against the table) — [search result: GeoPixel](https://arxiv.org/html/2501.13925v1).

**RS-specific CLIPs as used for segmentation** (results are given in Q2)
- RemoteCLIP, GeoRSCLIP and SkyCLIP are dropped into SegEarth-OV (ViT-B/32), AerOSeg (ViT-L), GSNet/CAT-Seg and SCORE.
- In every case the class is still the name in a template — [arXiv 2410.01768](https://arxiv.org/html/2410.01768); [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1); [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1); [arXiv 2507.12857](https://arxiv.org/html/2507.12857).

**SAM 3-era prompt producers that use LLMs [prior note]**
- **ProC-SAM3** (arXiv 2606.21863): builds an offline prompt pool per dataset "using Qwen3-VL-8B under constraint files" — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- **ConceptBank** (arXiv 2602.06333): expands prompts with GPT-5.2 and mines the bank from target training-split masks (2,522 LoveDA images) — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).

### Inferences
- **"The class is its name" is the shared assumption.** Of the trained methods, only AerOSeg (RS templates) and TSMNet (human scene descriptions) change the text side at all. The MLLM methods change it with generated text, but none tests that text against a human-written definition or against simply better names (Q4).
- **Input crops fix the scale the model sees:** 256 (AerOSeg, TSMNet, PIE/DDHR), 384–448 (Pi-Seg, ConInfer, SegEarth-OV), 512 (SCORE), 640/384 (GSNet), 1008 (SegEarth-OV3). None of these papers states a GSD-dependent rule for choosing the crop.
- **No method in the set treats the catch-all as a modelled class with its own definition.** It is excluded (GSNet), merged into "other" (TSMNet), built from negative words (ConInfer) or left implicit (AerOSeg, RSKT-Seg, GR-CoT).

### Gaps
- Whether TSMNet needs a human scene description at test time cannot be settled from the text.
- RSKT-Seg's template count and input size are not stated.
- Liu et al. (Eur. J. Remote Sens.): every assumption beyond the abstract is unknown (403).

---

## Q2. Where do they fail by their own tables (classes, datasets, stuff vs things, GSD, cross-sensor)?

### Takeaway
By their own tables, the methods fail in the same five places:
1. fine-grained or functional subclasses (iSAID, ship/plane → vehicle);
2. height- or context-defined stuff (low vegetation vs tree, roof tiles → background, shadows);
3. roads and other thin structures;
4. unseen classes for every trained model (gaps of 16–30 points between seen and unseen);
5. RS-specific CLIP backbones, which lose to general CLIP as open-vocabulary classifiers in four independent papers.

The MLLM click and pixel models trail fine-tuned models badly zero-shot, and none of them is evaluated on a semantic-segmentation legend.

### Cited Findings

**Fine-grained classes and things**
- SegEarth-OV's weakest semantic benchmark is iSAID (21.7), attributed to "the fine-grained category delineation" — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- Sosa et al. (2602.17799) beat SegEarth-OV on 7 of 8 multi-class datasets (average 41.3 vs 39.2) but lose on OpenEarthMap (34.2 vs 40.3).
  - iSAID stays at 21.9 (vs 21.7).
  - They name iSAID's fine-grained categories, tree/vegetation errors and building/road confusion in crowded scenes as failure sources.
  - Source: [arXiv 2602.17799](https://arxiv.org/html/2602.17799), Table 1.
- Pi-Seg's failure figure: fine-grained ship and airplane are confused with "vehicle", which the authors attribute to "coarse semantic prototypes derived from short class prompts" — [arXiv 2604.15652](https://arxiv.org/html/2604.15652) (Fig. 8b).

**Height, shadow and context-defined stuff**
- RSKT-Seg: "the presence of shadows causes misclassification" (Fig. 10). "The model confuses low vegetation with trees, which is a significant shortcoming" (Fig. 11).
- Vaihingen low vegetation is 7.54 IoU for RSKT-Seg and 7.72 for OVRS (Table 10): every method fails that class.
- The authors propose depth/height as future work.
- Source: [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).
- ConInfer: its only loss is UDD5 (46.86 vs SegEarth-OV 49.64, −2.78; Table 1), with "roof tiles misclassified as background instead of building" (Fig. 3).
- ConInfer's patch-level output "limits its capability in fine-grained boundary delineation".
- In ConInfer's Table 4 the decoupled variant beats joint ConInfer on Vaihingen (32.80 vs 31.37).
- Source: [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- TSMNet notes that image-only multimodal models misjudge bare land and trees as low vegetation (Fig. 6 discussion) — [arXiv 2604.24125](https://arxiv.org/pdf/2604.24125).

**Roads and thin structures**
- SegEarth-OV: road extraction is "unsatisfactory, with a best IoU of only 35.4%" (CHN6-CUG). Massachusetts is 11.5 and DeepGlobe 17.8 (Table 2). The paper blames the "special shape of the road" and OSM-derived fixed-width labels — [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- ConInfer's smallest gains are on roads: Massachusetts +1.73, DeepGlobe +1.78 (Table 3) — [arXiv 2603.29271](https://arxiv.org/html/2603.29271).
- MM-OVSeg: road is the weakest class even for the full model (21.2 IoU on DDHR-SK, vs 84.8–87.3 for the other four classes; Table 3) — [arXiv 2603.17528](https://arxiv.org/html/2603.17528v1).

**Resolution and GSD**
- SegEarth-OV: a larger input helps building extraction (Inria 44.6 → 48.9, xBD 37.0 → 43.1) but hurts road and water (CHN6-CUG 35.4 → 32.8, WBS-SI 60.2 → 57.9) — [arXiv 2410.01768](https://arxiv.org/html/2410.01768), Table 2.
- GeoPixel: inference with 1 patch instead of 9 drops RS-GCG mIoU from 52.1 to 47.8 (Table 4) — [arXiv 2501.13925](https://arxiv.org/html/2501.13925).

**Unseen classes in trained methods**
- AerOSeg, averaged: s-mIoU 62.37 vs u-mIoU 46.25. The paper says other methods "tend to overfit seen classes" — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).
- MM-OVSeg, averaged: seen 62.5 vs unseen 32.3. On PIE-clean: seen 77.7 vs unseen 23.5 (Table A3) — [arXiv 2603.17528](https://arxiv.org/html/2603.17528v1).
- Pi-Seg, unseen mIoU on UAVid: 24.30 vs CAT-Seg 23.70 vs RSKT-Seg 12.50. On UDD5: 78.26 / 64.17 / 33.62 (Table 6) — [arXiv 2604.15652](https://arxiv.org/html/2604.15652).

**Cross-dataset and cross-sensor**
- GSNet trained on a single source dataset averages 11.45–15.22 mIoU (LoveDA, DeepGlobe, SIOR, SOTA, OEM). Trained on the merged LandDiscover50K it reaches 31.25 (Table 4).
- SAN beats GSNet on FLAIR (22.48 vs 20.00).
- Source: [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- SCORE's semantic-segmentation transfer to Potsdam is 26.51, against GSNet 43.29 and CAT-Seg 39.57 (supplement Table A) — [arXiv 2507.12857](https://arxiv.org/html/2507.12857).
- RSKT-Seg's worst cell is UDD5 at 13.94 (iSAID-trained ViT-B). It loses to GSNet or OVRS on Vaihingen and DLRSD in several settings (Table 1) — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).
- MM-OVSeg: SegEarth-OV collapses on DDHR-SK (17.6) and OEM-thin (18.5) (Table 2) — [arXiv 2603.17528](https://arxiv.org/html/2603.17528v1).

**RS-specific CLIPs vs general CLIP**
- SegEarth-OV Table 3 (ViT-B/32, average of 8): CLIP 30.6, RemoteCLIP 23.9, GeoRSCLIP 32.9, SkyCLIP 31.0.
  - RemoteCLIP is lower on 6 of 8 datasets.
  - GeoRSCLIP is lower than CLIP on Potsdam, Vaihingen and UDD5.
  - The paper: "a small amount of domain data diminishes the model's transfer capability".
  - Source: [arXiv 2410.01768](https://arxiv.org/html/2410.01768).
- GSNet Table 2: CAT-Seg with RemoteCLIP averages 19.88, against 27.64 with CLIP — [arXiv 2412.19492](https://arxiv.org/html/2412.19492v1).
- AerOSeg supplement, iSAID h-mIoU: CLIP ViT-L 72.74 vs GeoRSCLIP ViT-L 60.38 vs SkyCLIP ViT-L 61.95 — [arXiv 2504.09203](https://arxiv.org/html/2504.09203v1).
- SCORE: RemoteCLIP is best as the *context* encoder (Table 3), but general CLIP beats RS CLIPs as the *open-vocabulary classifier* on every test set (Table 6), "RS CLIPs … exhibit weaker generalization" — [arXiv 2507.12857](https://arxiv.org/html/2507.12857).

**Pixel-output MLLMs**
- Zero-shot GPT-5 clicks + SAM on Sosa et al.'s Table 3:
  - RRSIS-D 25.8 / 24.9 and EarthReason 46.0 / 47.4 (val / test);
  - the LoRA-tuned Qwen3-VL-2B gets 68.1 / 67.6 and 70.6 / 72.7;
  - the authors attribute this to VLMs struggling "with spatial reasoning and referring on remote sensing imagery".
  - GPT-Image-1 producing masks directly: 20.1 / 17.2.
  - Source: [arXiv 2602.17799](https://arxiv.org/html/2602.17799).
- GeoPixel:
  - errors come from wrong decisions about object presence, count and instance-vs-semantic masks;
  - instance masks are confused in dense scenes;
  - the "semantic-only" subset has the lowest mIoU (44.1, Table 5);
  - there are no LoveDA, Potsdam or OVSS results;
  - source: [arXiv 2501.13925](https://arxiv.org/html/2501.13925).
- GeoMag: referring/GCG only. It reports no semantic segmentation and no open-vocabulary results — [arXiv 2507.05887](https://arxiv.org/html/2507.05887v2).

### Inferences
- The class-level failures (low vegetation vs tree, roof tile vs background, mall vs residential, road subclasses) are **definition- or context-dependent** classes. They are separated by height, function or surroundings, not by local appearance plus a name. This matches the project's specification thesis. The legend swap S1/S2 passed and definition queries gave UAVid +4.92 (internal; `results/definition_queries/SCORECARD.md`).
- Four papers independently show that RS-specific CLIPs help as *feature or context* encoders (SCORE context, GSNet's DINO specialist) but hurt as the *text-matching classifier*. A method that needs RS knowledge should therefore inject it outside the name–image similarity.
- The 16–30 point seen–unseen gaps say that training on base classes buys mainly seen-class accuracy. That is the label-use question again, not a recognition advance.

### Gaps
- No paper in this set reports results stratified by GSD within a dataset, or stuff vs things as a table. Only SegEarth-OV's input-size table and GeoPixel's patch-count table touch scale.
- Per-class tables are missing for AerOSeg, GSNet and Pi-Seg in the read text.

---

## Q3. Do the new benchmarks (OpenEarth-OVS44, OVEarth-Bench, OVRSISBench and its successor) expose failure modes such as unseen classes, multimodality, hierarchy and cross-region? What do they find?

### Takeaway
Yes. Two 2026 benchmarks expose failures that the older eight-dataset suites hide.
- **OpenEarth-OVS44** (44 classes, RGB+SAR, a held-out Japan track) shows that coarse taxonomies mask near-total failure on subclasses. SegEarth-OV scores Road 91.4 IoU coarse but 6.4 mIoU over six road subclasses. Training on the benchmark lifts seen classes by about 27 points but unseen by at most 7.1, and the gain on seen classes shrinks by about 12 points in a new region.
- **OVEarth-Bench** (172 classes, 520 images, GSD 0.08–305.7 m) shows that MLLM-plus-grounder pipelines lead. It also shows that presence/absence rejection is poor (MCC ≤ 0.35 for most models), and that rankings on small category sets are unstable.
- **The two benchmarks contradict each other on SegEarth-OV3** (1.4 vs 31.68 mIoU), and neither diagnoses why.

### Cited Findings

**OpenEarth-OVS44 (Wei, Chen, …, Yokoya; arXiv 2610.29642, 21 Oct 2026) [full text, PDF]**
- **Composition:**
  - 290,587 expert-verified segments;
  - 2,832 RGB images at 512×512, and 1,341 RGB-SAR pairs (Umbra Spotlight SAR);
  - 40 cities in France, Japan and the USA;
  - optical GSD 0.15–0.5 m, SAR 0.2–0.6 m;
  - 44 classes under 9 base categories (Table 1);
  - about 512 person-hours of expert review;
  - "The dataset and code will be released" (not yet available).
- **Split:** 31 seen and 13 unseen classes. Unseen = all 9 Road and Water subclasses, plus windmill, beach, barren/exposed soil and expressway toll station (Table 2). Unseen classes hold 20.5% of pixels.
- **Tracks:**
  - Optical: 1,936 images, 1,008 / 160 / 768;
  - Cloudy: 1,341 triplets, 43 classes, synthetic clouds from SatelliteCloudGenerator;
  - Cross: 896 Japan images, test only, 40 classes.
- **Zero-shot, Table 4 (overall mIoU, Optical / Cloudy / Cross):** SegEarth-OV 14.4 / 6.1 / 16.3; **SegEarth-OV3 1.4 / 1.0 / 1.8**.
  - The authors read this as "simply adopting a stronger frozen vision backbone is insufficient for fine-grained remote-sensing recognition".
  - They do not report SegEarth-OV3's threshold or vocabulary settings, and give no diagnosis of a near-zero score.
- **Trained, Table 4:**
  - CAT-Seg ViT-L/14, unseen / seen / overall: Optical 17.2 / 41.6 / 34.4; Cross 19.1 / 29.7 / 26.8.
  - RSKT-Seg ViT-L/14: Optical 14.9 / 39.4 / 32.2; Cross 16.1 / 26.5 / 23.7.
  - Over the best training-free baseline, the unseen gain is +2.8 (Optical), +2.1 (Cross) and +5.3 (Cloudy).
- **Cross-region (computed from Table 4):** the Japan track costs trained models about 12–13 points on *seen* classes (CAT-Seg-L 41.6 → 29.7; RSKT-Seg-L 39.4 → 26.5). Unseen classes barely move (17.2 → 19.1; 14.9 → 16.1).
- **Hierarchy, Table 5 (SegEarth-OV, coarse names queried on merged masks):**
  - Road 91.4 IoU coarse vs 6.4 fine mIoU (roundabout 2.6, railway 5.3, bridge 3.4, highway 13.8, normal road 13.2, airport runway 0.0);
  - Water 91.8 vs 12.9 (sea/lake/pond 28.7, river 0.6, swimming pool 9.5);
  - "coarse taxonomies can mask the inability of existing OVS models to distinguish semantically and functionally distinct subclasses".
- **Weather:** in the cloudy track SegEarth-OV loses 7.8 unseen mIoU. MM-OVSeg (with SAR) is best at 27.9 overall.
- **Authors' stated directions:**
  - "stronger visual-text alignment for rare categories" via "category-specific prior knowledge". Tower, chimney and toll station fail even for CAT-Seg.
  - "refined text prompt design": "a photo of {class name}" is "overly simplistic and may introduce textual ambiguity".
- Context dependence is named in the introduction: "shopping malls and factories are distinguished mainly through surrounding cues such as parking footprint and loading-dock layout".
- Source: [arXiv 2610.29642](https://arxiv.org/pdf/2610.29642).

**OVEarth-Bench (Li, Xin, …, Cao; arXiv 2607.27278v2, Aug 2026) [full text, fetch, ~96% read]**
- **Composition:**
  - 172 categories in 7 top-level domains (GB/T 21010-2017, EarthNets, OSM);
  - 520 new images, 590 masks;
  - GSD 0.08–305.7 m/px (median 0.30);
  - queries: 1,067 positive and 2,168 negative vocabulary phrases, 732 referring and 1,056 reasoning queries. Reasoning queries describe function "without naming the category".
- **Vocabulary segmentation, Q-mIoU (Tables 2/6):**
  - Rex-Omni+SAM (MLLM grounding + SAM) 38.75;
  - SegEarth-OV3 31.68;
  - SAM3 21.15;
  - SegEarth-OV 17.50;
  - CAT-Seg-L 16.28;
  - CLIP 4.55.
  - MLLM-based methods hold 9 of the top 10. "Only one EO-specific variant ranks among the top ten".
- **Presence:** "Accurately localizing present concepts does not imply reliable rejection of absent concepts". MCC is at most 0.35 for most models; Qwen3-VL-4B+SAM reaches 0.60.
  - Recommendation: "presence prediction should be treated as a calibrated objective rather than a mere by-product of localization".
- **Category breadth:** the median Spearman ρ with the full ranking is 0.84 at 5 categories, 0.95 at 20 and 0.98 at 50. Top-5 recovery is 0.6 at K = 5.
- **Query form:** SegEarth-R2 drops 27.21 → 19.77 (−7.43) from vocabulary to referring queries. LocateAnything+SAM rises 23.93 → 32.05 (Table 10).
- **Not tested:** SegEarth-OV3 is not run on referring or reasoning (name-free) queries.
- **Stuff:** non-instanceable classes (cropland, grassland, road sections) score *higher* than instanceable ones for every selected model. For example, Rex-Omni+SAM scores 53.88 on that subset.
- **Limitations (App. G):**
  - "does not assess localization at different levels of the taxonomy";
  - "some categories contain only one or two samples";
  - overlap with foundation-model pretraining corpora cannot be ruled out;
  - the MLLM-versus-grounding conclusions are descriptive, because training data, scale and inference budgets vary together.
- **Protocol:** CLIP methods run at 896–1008 px with sliding windows. Thresholds for each method are not stated in the read text.
- Source: [arXiv 2607.27278](https://arxiv.org/html/2607.27278).

**OVRSISBench (RSKT-Seg, AAAI 2026) [full text, fetch]**
- Protocol: train on DLRSD or iSAID, test on 8 datasets with "partially disjoint category sets". Overlap is shown only in Fig. 2(b).
- Finding: it exposes cross-dataset drops (UDD5 13.94) but no seen/unseen per-class analysis — [arXiv 2509.12040v2](https://arxiv.org/html/2509.12040v2).

**Pi-Seg's unified multi-domain benchmark (arXiv 2604.15652) [full text, fetch, partial]**
- Composition: train on GlobalRSOV95K; a downstream suite of 75,416 images and 88 categories, image-disjoint from training. Taxonomies "only partially overlap" with the training classes, on purpose.
- Criticism of earlier suites: they "generally rely on individual training sources".
- No hierarchy, GSD or cross-region analysis in the read text.
- Source: [arXiv 2604.15652](https://arxiv.org/html/2604.15652).

**MM-OVSeg benchmarks (PIE-RGB-SAR, DDHR, OEM-SAR) [full text, fetch]**
- Classes: 5–8 per dataset, and road and water are always unseen.
- Clouds are synthetic, so weather robustness on real clouds is untested.
- Source: [arXiv 2603.17528](https://arxiv.org/html/2603.17528v1).

### Inferences
- **The SegEarth-OV3 contradiction is a method-fixable signal, not only a protocol one.** SegEarth-OV3 scores 1.4 on OVS44 (44 classes) and 31.68 on OVEarth-Bench (172 classes, presence-aware phrases).
  - Likely causes, all untested: a fixed per-dataset threshold carried over; SAM 3's per-class presence gating suppressing everything when many near-synonymous fine classes compete; or a configuration fault.
  - Either way, a SAM 3 pipeline with no rule for setting its threshold or vocabulary on a new legend can collapse.
  - The project has measured that the threshold cannot be set label-free (threshold law; Idea 1, Stage 0 closed). The hazard is therefore real, and its remedy is labelled calibration, not a new label-free rule.
- The cross-region result (seen classes −12 to −13 points, unseen unchanged) is the benchmark-scale version of the project's G3: labels from one LoveDA region lose to zero labels. Trained open-vocabulary models learn the region's look, not the class.
- **Hierarchy is exposed but not evaluated as a method target.** OVS44 Table 5 runs only coarse vs fine for SegEarth-OV, and OVEarth-Bench says it does not assess taxonomy levels. No paper decodes fine classes *consistent with* a coarse parent, or uses the parent to gate children.

### Gaps
- OVS44's per-class bar chart (Fig. 4) values could not be extracted, so the rare-class failures (tower, chimney, toll station) are known only from the text.
- Neither benchmark reports SegEarth-OV3's threshold or vocabulary file, so the 1.4 vs 31.68 discrepancy cannot be attributed from the papers.
- No 2026 RS OVSS benchmark found uses *real* cloudy imagery or reports results per GSD bin.

---

## Q4. Do MLLM-based methods reason about class definitions or scene context, and is that ever evaluated against simple alternatives at equal labels?

### Takeaway
Two families exist.
1. **MLLMs as vocabulary or prompt producers** (GR-CoT, ProC-SAM3, ConceptBank's GPT-5.2 expansion, SAM3-Agent) do reason about class standards and scene type.
2. **MLLMs as pixel or click producers** (GeoPixel, GeoMag, SegEarth-R1, Sosa et al.'s generative path, Liu et al. LLaVA+SAM) reason about referring expressions, not legends. None is evaluated on a semantic-segmentation legend.

**No paper compares MLLM reasoning against simple alternatives at equal labels.** Such alternatives would be hand-written definitions, a synonym list, a few labelled tiles for calibration, or a student. The one zero-label head-to-head (ProC-SAM3) found that open-ended MLLM prompts are *worse* than plain class names.

### Cited Findings
- **GR-CoT** reasons explicitly about definitions ("category standards": morphology, spectral-spatial attributes, spatial exclusivity, confusable pairs) and scene context ("macro-scenario anchoring": urban, rural or industrial).
- **GR-CoT ablation** (Table IV, apparently GID5):
  - OVSeg only: 42.20 mIoU;
  - + MLLM category knowledge: 43.31 (+1.11);
  - + full reasoning: 45.34 (+3.14).
  - There is no synonym or description-only baseline, no LLM swap and no per-stage ablation.
- **GR-CoT per-class costs:** background IoU is 10.57 on LoveDA and 19.77 on GID5 (vs RSKT-Seg 46.96 on GID5), and forest on GID5 is 60.11 vs RSKT-Seg 67.91. Neither is discussed.
- **GR-CoT consistency:** per-class LoveDA IoUs average about 42.5, not the reported 41.39 (fetch-tool arithmetic; verify).
- **GR-CoT reporting:** no cost or token reporting, and SegEarth-OV/SegEarth-OV3 are not compared.
- GR-CoT source: [arXiv 2602.08206](https://arxiv.org/html/2602.08206).
- **ProC-SAM3** Table III (UDD5/OEM/LoveDA average, all zero-label): class names 51.4, open-ended MLLM prompts 44.1, constraint-guided pool 56.1. Unconstrained MLLM text loses 7.3 points to the plain name, and constrained text gains 4.7 [prior note] — [arXiv 2606.21863](https://arxiv.org/pdf/2606.21863).
- **ConceptBank** uses GPT-5.2 expansion *and* target training-split masks. Its gains over SegEarth-OV3 (LoveDA 49.4 vs 47.4) are labelled gains, compared against a zero-label baseline, not against calibration at the same labels [prior note] — [arXiv 2602.06333](https://arxiv.org/html/2602.06333).
- **Sosa et al.:**
  - the LLM never touches the OVSS path;
  - in referring/reasoning, zero-shot GPT-5 reaches 24.9–47.4 vs 67.6–72.7 after LoRA fine-tuning on the task's training split;
  - Qwen3-VL-2B with 6 clicks beats Qwen2.5-VL-7B (Table 5);
  - there is no with/without-LLM ablation and no equal-label comparison;
  - the contrastive path costs 14.0 vs SegEarth-OV's 4.1 (units not stated; Table 7) for +1.3 on LoveDA (38.2 vs 36.9).
  - Source: [arXiv 2602.17799](https://arxiv.org/html/2602.17799).
- **TSMNet:**
  - Human-written scene descriptions are the only "definitions" in the set that are not machine-written.
  - Language ablation (Table 5, mIoU), A no language → D both: SWJTU 47.99 → 48.83 (+0.84); YESeg 64.79 → 66.69 (+1.90).
  - Category text only: +0.37 / +0.60. Description only: +0.54 / +0.75.
  - Single run, random 800-tile training split.
  - Table 2/3 per-class columns are "User's Accuracy", not IoU.
  - **Despite the title, no unseen-class evaluation is run**: the same 7/8 classes are trained and tested.
  - Source: [arXiv 2604.24125](https://arxiv.org/pdf/2604.24125).
- **OVEarth-Bench:** MLLM-plus-grounder pipelines lead (Rex-Omni+SAM 38.75 vs SegEarth-OV3 31.68). The authors call the MLLM-vs-grounding conclusions "descriptive" because "training data, scale, output interfaces, and inference budgets vary together" — [arXiv 2607.27278](https://arxiv.org/html/2607.27278).
- **SAM3-Agent:** with Qwen2.5-VL-7B proposing noun phrases, it scores only 21.88 (referring) and 20.26 (reasoning) on OVEarth-Bench (Table 7) — [arXiv 2607.27278](https://arxiv.org/html/2607.27278).
- **Liu et al.** (Eur. J. Remote Sens.): the abstract says LLaVA "interprets" images and vocabulary. Whether it reasons about definitions, and what it is compared against, could not be read — [Semantic Scholar](https://api.semanticscholar.org/graph/v1/paper/DOI:10.1080/22797254.2024.2447344?fields=title,authors,year,venue,abstract).
- **Internal (not literature):**
  - the project's definition-query run on UAVid gives written definitions − plain prompt +4.92 [+2.82, +5.83] and benchmark names alone +4.30;
  - definitions alone (66.47) exceed 200 calibration tiles (64.83, descriptive);
  - one dataset, 7 scenes;
  - source: `/home/priyanshu/fable-ovss/results/definition_queries/SCORECARD.md`; CLAUDE.md §6 item 9.

### Inferences
- **The MLLM literature has not separated three things:**
  - (a) the *information* in a definition (human-written, from the benchmark's own legend);
  - (b) the *MLLM's* rewriting of it;
  - (c) per-image scene reasoning, i.e. vocabulary pruning.

  GR-CoT bundles (b) and (c). ProC-SAM3 shows that (b) unconstrained is harmful. Nobody tests (a) alone, which is the cheap baseline. The project's definition-query result is, on this reading, the only measurement of (a).
- **GR-CoT's very low background IoU** suggests that per-image vocabulary pruning removes the catch-all or the absent-class evidence (an untested inference). This matches OVEarth-Bench's finding that presence judgment is the weak link.
- **No MLLM pixel model is benchmarked on LoveDA-style legends.** "MLLM segmentation for RS" today means referring/GCG on iSAID-derived data. Whether MLLM reasoning helps legend-defined land cover is unmeasured.

### Gaps
- No paper found compares MLLM-generated definitions with human-written legend definitions, synonyms, or k labelled tiles at an equal budget.
- GR-CoT's segmenter is never named, and its verify function is unspecified.
- The Liu et al. full text was inaccessible.

---

## Q5. Which limitations are shared, and does any paper already fix one? (cross-paper table)

### Takeaway
Seven method-level limitations recur across the CLIP and MLLM families.
1. Name-only class semantics.
2. Fine-grained and functional subclasses.
3. Height- or context-defined stuff.
4. The seen–unseen gap in trained models.
5. Region shift.
6. Weak presence/absence rejection, including the catch-all.
7. RS-specific CLIPs that underperform as classifiers.

Partial fixes exist for some: RS templates, MLLM constraint pools, SAR fusion, and DINO/RS features used for context rather than classification. None is shown to fix fine-grained subclasses, hierarchy consistency, presence calibration or region shift.

### Cited Findings

Cross-paper table. Key:
- **✗** = the paper's own text, tables or figures show the limitation;
- **~** = partly addressed;
- **F** = the paper proposes a fix with its own evidence;
- **—** = not tested or not applicable.

Read depth in the header: SegOV, GSNet, AerO, SCORE, RSKT, ConInf, Pi-Seg, Sosa, GR-CoT, MM-OVSeg, GeoPixel and OVEarth were read as full text via fetch; TSMNet and OVS44 as full text from the PDF; ProC-SAM3 from the prior note.

| # | Limitation | SegOV | GSNet | AerO | SCORE | RSKT | ConInf | Pi-Seg | Sosa 2602.17799 | TSMNet | GR-CoT | ProC-SAM3 | MM-OVSeg | GeoPixel | OVS44 (bench) | OVEarth (bench) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Class = name in a short template | ✗ | ✗ | ~ (4 RS templates, +1.9 to +5.1 h-mIoU) | ~ | ✗ | ~ (synonym sets) | ✗ (named as failure cause) | ✗ | ~ (human scene text, +0.8 / +1.9) | F? (MLLM standards, +1.1 alone) | F (constrained pool +4.7 over names; open-ended −7.3) | ✗ | — | ✗ (named) | ~ (name-free reasoning queries) |
| 2 | Fine-grained / functional subclasses fail | ✗ (iSAID 21.7) | — | — | — | — | — | ✗ (ship/plane → vehicle) | ✗ (iSAID 21.9) | — | — | — | — | ✗ (dense scenes) | ✗ (road 91.4 → 6.4) | ✗ (rare classes, 1–2 samples) |
| 3 | Height/shadow/context-defined stuff | ~ (road shape) | — | — | F (context helps, instances only) | ✗ (low veg 7.5; shadows) | ✗ (roof tile → bg) | — | ✗ (bldg/road crowded) | ✗ (baselines) | ~ (scene anchoring) | — | ~ (SAR; road 21.2) | — | ✗ (mall vs residential named) | — |
| 4 | Seen ≫ unseen after training | — | — (no split) | ✗ (62.4 vs 46.3) | — | — | — | ~ (better unseen) | — | ✗ (no unseen test at all) | — | — | ✗ (62.5 vs 32.3) | — | ✗ (41.6 vs 17.2) | — |
| 5 | Region/sensor shift | — | ✗ (single source 11–15 vs 31) | — | ✗ (Potsdam 26.5) | ✗ (UDD5 13.9) | — | — | — | — | — | — | ~ (DDHR-CH 42.6) | — | ✗ (seen −12 to −13 in Japan) | — |
| 6 | Presence/absence and catch-all weak | — | ✗ (bg excluded) | — | — | — | ✗ (bg via negative words) | — | — | ✗ (merged to "other") | ✗ (bg 10.6 / 19.8) | — | — | ✗ (presence/count errors) | — | ✗ (MCC ≤ 0.35 for most) |
| 7 | RS-CLIP worse as classifier | ✗ (RemoteCLIP 23.9 vs 30.6) | ✗ (19.9 vs 27.6) | ✗ (60.4 vs 72.7) | ✗ (Table 6) | ~ (RS-DINO helps) | ~ (DINOv3 context) | — | — | — | — | — | — | — | — | — |
| 8 | Optical-only / weather | — | — | — | — | ✗ (depth proposed) | — | — | — | F (SAR +1.2 to +1.9) | — | — | F (SAR, synthetic clouds only) | — | ✗ (cloudy −7.8 unseen) | — |
| 9 | LLM / extra-model cost unreported or high | — | ✗ (2,160 GFLOPs) | — | — | — | ✗ (no runtime) | — | ✗ (14.0 vs 4.1) | — | ✗ (none) | ~ (FPS, bf16 mixed) | ✗ (331M, 116.9 ms) | — | — | — |

Sources for every cell are the per-paper citations in Q1–Q4:
- [SegEarth-OV](https://arxiv.org/html/2410.01768); [GSNet](https://arxiv.org/html/2412.19492v1); [AerOSeg](https://arxiv.org/html/2504.09203v1); [SCORE](https://arxiv.org/html/2507.12857); [RSKT-Seg](https://arxiv.org/html/2509.12040v2);
- [ConInfer](https://arxiv.org/html/2603.29271); [Pi-Seg](https://arxiv.org/html/2604.15652); [Sosa et al.](https://arxiv.org/html/2602.17799); [TSMNet](https://arxiv.org/pdf/2604.24125); [GR-CoT](https://arxiv.org/html/2602.08206);
- [ProC-SAM3](https://arxiv.org/pdf/2606.21863); [MM-OVSeg](https://arxiv.org/html/2603.17528v1); [GeoPixel](https://arxiv.org/html/2501.13925); [OpenEarth-OVS44](https://arxiv.org/pdf/2610.29642); [OVEarth-Bench](https://arxiv.org/html/2607.27278).

**Existing fixes and their limits**
- **Row 1:** the best evidence of a fix is ProC-SAM3's constraint files (+4.7 over names, zero labels). Which images condition the expansion is not stated (prior note). AerOSeg's RS templates are a cheap partial fix.
- **Row 3:** SCORE's regional context injection is the only context fix with an ablation (RAI + GCA 38.68 vs 33.25 mAP, iSAID-trained average). It is for instances and is trained.
- **Row 8:** MM-OVSeg fixes weather only when co-registered SAR exists at test time and the model is trained. Its clouds are synthetic.

### Inferences
Gaps a new method could address, ranked by strength of evidence and relevance to a SAM 3 pipeline. These are inferences, and each is checked against the project's closed results as CLAUDE.md requires.

1. **Hierarchy-consistent decoding (coarse parent → fine children).**
   - Evidence: OVS44 Table 5 (coarse 91.4 vs fine 6.4), OVEarth-Bench's stated limitation (no taxonomy-level evaluation), and no paper read decodes with parent–child consistency.
   - Project evidence pointing the other way: the legend swap found that the union of member maps beats the merged name (S1/S2 passed). This supports *fine→coarse* aggregation, not the reverse.
   - Closed result that may predict failure: the joint query (a list of names is not read as "any of these"), relevant if the parent is queried as a list.
   - Status: untested and unread as prior art beyond these two benchmarks. A prior-art search (hierarchical OVSS in natural images) is owed before any claim.
2. **Definitions as the specification, tested against MLLM rewriting and labels at equal budget.**
   - Evidence: OVS44 asks for "more informative and less ambiguous prompts". GR-CoT and ProC-SAM3 use MLLM text without a human-definition baseline. ProC-SAM3 shows unconstrained MLLM text is harmful.
   - The project already measured definitions on UAVid (+4.92). The open gap is breadth: OVS44's 44-class legend has written category definitions (annotators labelled "according to unified category definitions"), which would allow a second dataset once released.
   - This is a measurement or method on the existing direction, not a new direction.
3. **Calibrated presence/absence as an objective.**
   - Evidence: OVEarth-Bench (MCC ≤ 0.35; its explicit recommendation), GeoPixel (presence/count errors) and GR-CoT (background collapse).
   - Closed results that predict failure: lever 4 (presence power) is null, the presence swap showed the gain is dense evidence plus gating, and label-free threshold estimation is closed.
   - At least two closed results predict failure for a *label-free* presence fix. A labelled-calibration version would need to state what is new.
4. **Region shift of label-trained open-vocabulary models.**
   - Evidence: OVS44 (seen classes −12 to −13 in Japan) and GSNet (single-source training 11–15 mIoU) agree with the project's G3.
   - This is a shared, unfixed limitation, but the project's own record predicts that labels from one region do not travel. A method claim would need a new mechanism.
5. **Not recommended as directions:**
   - RS-specific CLIP backbones: four papers agree they hurt as classifiers.
   - MLLM pixel decoders for land-cover legends: no evidence base, and they are trained on iSAID-derived referring data.
   - Specialist or SAR fusion: needs paired data. The project's specialist panel is closed.

**The SegEarth-OV3 collapse on OVS44 (1.4) against 31.68 on OVEarth-Bench** is worth a short root-cause check once OVS44 is released. A 44-class legend with siblings such as highway, normal road and railway is exactly where a single global threshold and SAM 3's per-class presence gating would interact. The project's threshold law predicts that this is a calibration failure (inference).

### Gaps
- No paper read reports hierarchy-consistent prediction, per-GSD results, or real-cloud evaluation for RS OVSS.
- SkySense-O, SkySenseGPT, GeoRSMLLM and Liu et al.'s full text were not read, so whether any of them reasons about legends or reports equal-label comparisons is unknown.
- OVS44's dataset and code are not yet released, so its SegEarth-OV3 configuration cannot be checked.
- Several fetch-tool arithmetic flags need verification against the PDFs before any is cited in a paper:
  - GR-CoT's per-class average;
  - ConInfer's Table 1 vs Table 8 mismatch;
  - RSKT-Seg's Table 9 vs Table 1 mismatch;
  - SCORE's stated 5.53% vs the 5.93 computed from its table.
