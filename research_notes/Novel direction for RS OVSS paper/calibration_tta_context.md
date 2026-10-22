# Label-free / few-shot calibration, test-time adaptation, and large-context inference for open-vocabulary and foundation-model segmentation (2023–2026): what is published and what is still open

**Researched 22 Oct 2026.** Method note: arxiv.org, export.arxiv.org and alphaxiv.org did not resolve from this sandbox (DNS failure), so **no paper's full text was fetched**. Findings marked *verified* come from search-engine abstracts and snippets of the primary pages: arXiv listings, CVF open access, PMLR and NeurIPS proceedings. Items marked *(prior knowledge, not re-fetched)* come from my training data. Their arXiv IDs are given as I remember them and should be checked before citing. Items marked *(from repo)* come from this project's own results files.

## Q1. Per-class thresholding and calibration for segmentation and open-vocabulary detection/segmentation: is per-class threshold fitting for OVSS published?

### Takeaway
I found no published paper that fits one threshold per class, or a per-class score scale, on a small labelled set for a training-free OVSS pipeline. The standard practice is one global or per-dataset threshold, and some papers explicitly mention per-class tuning and then decline to do it. Calibration in the OV literature means confidence calibration (ECE or temperature) for CLIP classification or detection, not decision-threshold fitting for segmentation mIoU. The underlying mathematics is published: the F1/IoU-optimal threshold and per-class vector or temperature scaling. The user's contribution therefore has to rest on the setting, the measurement across pipelines and datasets, and the "equal supervision" comparison, not on the technique.

### Cited Findings
- In "From Open-Vocabulary to Vocabulary-Free Semantic Segmentation" (arXiv 2502.11891), the best assignment threshold is one dataset-level number tuned per benchmark: 0.6–0.7 for A-847, PC-459 and A-150, 0.5 for PC-59 and 0.1 for VOC-20. The authors report no consistent trend in the optimal threshold across datasets. — [arXiv 2502.11891](https://arxiv.org/html/2502.11891v1)
- FA-Seg (arXiv 2506.23323) assigns background by thresholding the score maps globally, with the best values around 0.5–0.6 depending on the dataset. — [arXiv 2506.23323](https://arxiv.org/pdf/2506.23323)
- An open-set aerial segmentation paper (arXiv 2001.10063) chose a single global threshold (0.7). It states the threshold "could be tuned per class" and did not tune it per class for cost reasons. — [arXiv 2001.10063](https://arxiv.org/pdf/2001.10063)
- The SAM 3 paper calibrates its baselines (OWLv2, GroundingDINO) by sweeping one detection threshold in steps of 0.1 to maximise LVIS cgF1. That is a single global threshold per model. — search snippet of [SAM 3, arXiv 2511.16719](https://arxiv.org/html/2511.16719v2)
- Calibration of OV classifiers: "Open-Vocabulary Calibration for Fine-tuned CLIP" (Wang et al., ICML 2024, arXiv 2402.04655) proposes Distance-Aware Calibration (DAC). DAC scales the softmax temperature by the distance between the predicted text label and the base classes. Prompt-tuned CLIP is found underconfident on base classes and overconfident on novel ones. The evaluation covers 7 prompt-learning methods and 11 classification datasets, with no segmentation. — [PMLR v235](https://proceedings.mlr.press/v235/wang24bw.html); [arXiv 2402.04655](https://arxiv.org/pdf/2402.04655)
- Calibration of OV detectors: ProCal (arXiv 2607.01759, Jul 2026) is an inference-time proposal-score calibration for OV detection, reporting +2.5 AP_r on OV-LVIS with CLIPSelf ViT-L/14. It targets localisation-aware ranking of novel objects, not per-class decision thresholds. — [arXiv 2607.01759](https://arxiv.org/abs/2607.01759)
- YOLO-World is poorly calibrated, and temperature scaling lowers its ECE from about 6.78% to 2.31% (Ingrisch et al., Applied Sciences 2025, not on arXiv). — [MDPI Appl. Sci. 15(22):12062](https://www.mdpi.com/2076-3417/15/22/12062)
- "On Calibration of Object Detectors" (Kuzucu et al., arXiv 2405.20459) proposes a joint calibration-and-accuracy evaluation. Post-hoc calibrators (Platt scaling, isotonic regression) beat recent train-time calibration methods. Closed-set detectors only. — [arXiv 2405.20459](https://arxiv.org/abs/2405.20459v1)
- "Calibration" also appears in OVSS method titles in a different sense: SCAN (CVPR 2024, arXiv 2312.04089) and a 2026 "Semantic Calibration Network" (arXiv 2606.08001) are trained architectures that recalibrate CLIP features. Neither fits decision thresholds. — [CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Liu_Open-Vocabulary_Segmentation_with_Semantic-Assisted_Calibration_CVPR_2024_paper.pdf); [arXiv 2606.08001](https://arxiv.org/html/2606.08001)
- CoCo-SAM3 (arXiv 2604.19648) targets "concept conflict" in SAM 3 OVSS, that is, arbitration between classes. It is a likely reviewer comparison for lever 2. — [arXiv 2604.19648](https://arxiv.org/pdf/2604.19648)
- *(prior knowledge, not re-fetched)* Lipton, Elkan & Naryanaswamy, "Thresholding Classifiers to Maximize F1 Score" (arXiv 1402.1892) shows that the F1-optimal threshold of a calibrated classifier is F1*/2. The project already cites it for its IoU form. — [arXiv 1402.1892](https://arxiv.org/abs/1402.1892)
- *(prior knowledge, not re-fetched)* C-TPT (Yoon et al., ICLR 2024, arXiv 2403.14119) studies calibration of test-time prompt tuning for CLIP and adds a text-feature-dispersion term. It is classification only. — [arXiv 2403.14119](https://arxiv.org/abs/2403.14119)

### Inferences
- "Fit N thresholds instead of 1 on the same labels the baseline already spends" appears unpublished as a systematic OVSS study. The closest precedents are the single-threshold sweeps above. Novelty risk is low for the measurement claim and high for any claim of a new technique: vector/temperature scaling (Guo et al. 2017) and F1-optimal thresholding (Lipton et al. 2014) are both textbook. The project's existing framing ("a per-class threshold is a per-class calibration"; attribute the identity to Lipton) is the right one.
- DAC's finding that the miscalibration depends on the class is a useful citation for the observation that the raw threshold is backbone-specific. DAC uses no labels in the target domain, which contrasts with the user's 12 failed label-free estimators.
- A reviewer will cite CoCo-SAM3 and the ProC-SAM3 audit against lever 2 (the per-class scale that moves the argmax). The project's audit results already cover that.

### Gaps
- I could not open the full SAM 3 paper to check whether SAM 3 ships per-concept thresholds for semantic segmentation.
- I found no 2024–2026 paper on "class-wise threshold" or "per-class decision rule" for OVSS benchmarks, but absence in search is not proof of absence. An arXiv full-text search for "per-class threshold" with "open-vocabulary segmentation" was not possible here.

## Q2. Test-time adaptation and transductive methods for OVSS and CLIP: assumptions, failure modes (batch dependence), realistic-evaluation critiques

### Takeaway
TTA and transductive VLM methods are a crowded, well-published area: TPT, TDA, MTA, ZERO, TransCLIP and StatA for classification, and MLMP, Seg-TTO and SemLA for OVSS. A CVPR 2025 paper (StatA) already argues that transductive VLM methods are evaluated under unrealistic batch assumptions and can erode zero-shot robustness. A new TTA method is therefore not an open direction. What does not appear to be published is a measurement that a published training-free OVRSS method (ConInfer, GMM over the batch) changes its own predictions with dataloader batch composition, at the size the project measured (+6.18 / +1.93 mIoU). That would be a cautionary protocol finding, and it is supported by StatA's framing.

### Cited Findings
- **TransCLIP** (Zanella, Gérin, Ben Ayed, NeurIPS 2024, arXiv 2406.01837) is a transductive plug-in for zero- and few-shot VLMs. It optimises a regularised maximum-likelihood objective with a KL term to the text-encoder predictions, using Block Majorize-Minimize, and is designed to scale to large datasets. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/71d7dbe2652bd4662d29fa269f059db4-Abstract.html); [arXiv 2406.01837](https://arxiv.org/pdf/2406.01837)
- **StatA, "Realistic Test-Time Adaptation of Vision-Language Models"** (Zanella, Fuchs, De Vleeschouwer, Ben Ayed, CVPR 2025, arXiv 2501.03729). Previous transductive and TTA methods assume favourable conditions, such as every class being present in the batch. The authors evaluate with a variable number of effective classes per batch and with non-i.i.d. online batches. Existing methods "can erode the zero-shot robustness" of VLMs in those conditions, and StatA adds a statistical-anchor regulariser. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.html); [arXiv 2501.03729](https://arxiv.org/html/2501.03729v1)
- **ZERO, "Frustratingly Easy Test-Time Adaptation of VLMs"** (Farina et al., NeurIPS 2024). ZERO augments the input, keeps the most confident views and marginalises them at temperature zero, in one batched forward pass with no backpropagation. It is about 10× faster and 13× more memory-efficient than TPT, with matching or better accuracy. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e92cb6f981a2cacb2a710ecaa0d7b141-Abstract.html)
- **MLMP** (arXiv 2505.21844, NeurIPS 2025) is the first TTA method specifically for OVSS. It minimises entropy across intermediate encoder layers and multiple prompt templates, is plug-and-play, needs no labels or extra data, and works on a single test sample. It ships a benchmark of 7–9 datasets and 82–87 scenarios (the count differs between v1 and the camera-ready). — [NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/6c5b82193c5d8e6aa5806239676ddc97-Abstract-Conference.html); [arXiv 2505.21844](https://arxiv.org/abs/2505.21844v1)
- **Seg-TTO** (arXiv 2501.04696) is test-time optimisation for OVSS in specialised domains, using a self-supervised per-image objective. — [arXiv 2501.04696](https://arxiv.org/abs/2501.04696v2)
- **SemLA** (arXiv 2503.21780) is training-free test-time domain adaptation for OVSS. It retrieves and merges LoRA adapters indexed by CLIP embeddings. A secondary summary reports +2–4% mIoU on a 20-domain benchmark (unverified). — [arXiv 2503.21780](https://arxiv.org/abs/2503.21780v1)
- **ConInfer** (arXiv 2603.29271) is training-free OVRSS that fits a GMM over DINOv3 features and fuses it with the VLM prior. The project measured it as batch-transductive: alone vs in its batch of 8, about 79% of pixels agree. — [arXiv 2603.29271](https://arxiv.org/pdf/2603.29271) *(batch result from repo: SPILLOVER_RESULTS.md §8)*
- *(prior knowledge, not re-fetched)* **TPT** (Shu et al., NeurIPS 2022, arXiv 2209.07511) is episodic prompt tuning by marginal-entropy minimisation over augmentations of one image. **TDA** (Karmanov et al., CVPR 2024, arXiv 2403.18293) is a training-free dynamic key-value cache adapter. It depends on stream order. **MTA** (Zanella & Ben Ayed, CVPR 2024, arXiv 2405.02266) uses a MeanShift over augmented views with no prompt optimisation. — [TPT](https://arxiv.org/abs/2209.07511); [TDA](https://arxiv.org/abs/2403.18293); [MTA](https://arxiv.org/abs/2405.02266)
- *(prior knowledge, not re-fetched)* "On Pitfalls of Test-Time Adaptation" (TTAB, Zhao et al., ICML 2023, arXiv 2306.03536) is a benchmark showing that TTA gains depend heavily on hyperparameters, batch size and distribution-shift type, and that many methods fail under non-i.i.d. streams. — [arXiv 2306.03536](https://arxiv.org/abs/2306.03536)

### Inferences
- A dedicated OVSS-TTA method (MLMP) now exists at NeurIPS 2025. Entropy-based or prototype-based TTA for OVRSS would need a clear differentiator, and the user's own findings (TTA absorbed by lever 2; self-exemplar absorbed) suggest such methods mostly move per-class score levels, which calibration already sets. "Does published TTA for OVSS survive equal per-class calibration?" is a natural extension of the project's absorption audit and appears unpublished. It would require running MLMP and is classed as *inferred open*.
- The batch-transductive finding for ConInfer fits StatA's critique, applied to dense prediction and remote sensing. I found no paper documenting that a published OVRSS number depends on dataloader batch size or batch composition. StatA studied classification only.
- The user's "label-free threshold estimation fails because class-conditional score distributions shift by appearance" is consistent with StatA's anchoring argument. Unsupervised transductive estimates drift when the class mix or appearance differs. That supports presenting the 12 failures as a bound rather than an omission.

### Gaps
- I could not verify whether MLMP or Seg-TTO evaluate on any remote-sensing dataset, or report per-class thresholds.
- I did not find a TTA-for-SAM paper (prompt or adapter adaptation at test time for SAM/SAM 2/SAM 3) in this session's searches. The literature likely exists (medical SAM TTA) but is unverified here.

## Q3. Conformal and risk-controlling prediction for segmentation: pixel vs image level

### Takeaway
Conformal segmentation is an active 2024–2026 line, and its standard treats the image as the exchangeable unit. It controls coverage or false-negative/false-positive rates per image, with a calibrated threshold or morphological shrink. The project's direction-A result agrees with this: pixel-pooled certificates are invalid, and image/tile-level ones hold. That is already the field's practice, so it is not novel. What remains open in remote sensing is the scene or cluster unit, where the number of scenes is small. The project found scene-level certificates valid but nearly vacuous with ≤ 20 scenes, which is a limitation rather than a method.

### Cited Findings
- Mossina, Dalmau & Andéol, "Conformal Semantic Image Segmentation: Post-hoc Quantification of Predictive Uncertainty" (CVPRW 2024 SAIAD, arXiv 2405.05145). It is post-hoc and low-cost, applies to existing segmentation models, and produces prediction sets that contain the ground-truth mask at a chosen confidence, with heatmap visualisation. — [CVF](https://openaccess.thecvf.com/content/CVPR2024W/SAIAD/html/Mossina_Conformal_Semantic_Image_Segmentation_Post-hoc_Quantification_of_Predictive_Uncertainty_CVPRW_2024_paper.html); [arXiv 2405.05145](https://arxiv.org/abs/2405.05145v1)
- Mossina & Friedrich, "Controlling False Positives in Image Segmentation via Conformal Prediction" (arXiv 2511.15406, Nov 2025). It builds a "confidence mask" by raising the threshold or eroding the prediction, calibrated on a small labelled set, with a finite-sample image-level guarantee. It is model-agnostic and needs no retraining. Experiments are on binary polyp segmentation. Earlier conformal segmentation targeted coverage or false negatives. — [arXiv 2511.15406](https://arxiv.org/html/2511.15406v1)
- Pixel-wise rejection with conformal calibration on uncertainty scores, evaluated on DINOv2, Mask2Former and SegFormer (LiSS, COCO) (Dagstuhl OASIcs AEiC 2026). — [OASIcs AEiC 2026](https://drops.dagstuhl.de/storage/01oasics/oasics-vol143-aeic2026/OASIcs.AEiC.2026.1/OASIcs.AEiC.2026.1.pdf)
- Conformal risk control applied to active learning for segmentation (CRC-AL; ITU). — [ITU](https://research.itu.edu.tr/en/publications/reducing-annotation-effort-in-semantic-segmentation-through-confo/)
- *(prior knowledge, not re-fetched)* Conformal Risk Control (Angelopoulos et al., arXiv 2208.02814) and Learn-then-Test (arXiv 2110.01052) are the general frameworks. Both use images as the exchangeable unit for segmentation examples. — [arXiv 2208.02814](https://arxiv.org/abs/2208.02814); [arXiv 2110.01052](https://arxiv.org/abs/2110.01052)
- *(from repo)* The project's own result: pixel-pooled precision certificates miss at 0.17–0.50 vs a nominal 0.10. Tile-level ones hold across held-out scenes. Scene-level ones are valid but near-empty with ≤ 20 scenes (CERTIFIED_MAPS_RESULTS.md).

### Inferences
- Conformal per-class precision maps for OVRSS would read as an application of Mossina et al. 2025 / CRC. Low novelty, as the project already concluded.
- Possibly open, *inferred*: conformal guarantees under cluster or scene dependence with few clusters (cluster-conformal or exchangeability-of-groups) applied to RS benchmarks. The project's evidence that scene-level guarantees are nearly vacuous suggests a negative result rather than a usable method.

### Gaps
- No remote-sensing-specific conformal segmentation paper was found in this session.

## Q4. Large-image and context inference for RS segmentation and for SAM-class models; SAM's fixed input resolution vs GSD

### Takeaway
Wide-context inference for RS segmentation is well established for trained models: GLNet, global-local networks, and "Looking outside the window" (Ding et al., TGRS 2022). In training-free OVRSS, Lim et al. (IEEE Access 2026) already name tile isolation and add within-image context. SAM-on-RS studies report performance degrading with coarser GSD. I found **no** paper that studies the interaction between SAM 3's fixed ~1008 px input and benchmark tile size, i.e. a "resolution budget" where context helps only when the tile is smaller than the model input. That interaction, measured across pipelines with flat-surround and wrong-neighbourhood controls, still looks open.

### Cited Findings
- GLNet (Chen et al., CVPR 2019) is credited with balancing GPU memory and accuracy for ultra-high-resolution images through global and local branches. Follow-ups: Fast-GLNet (DeepGlobe mIoU 71.6 → 72.1%, memory 1865 → 1639 MB), GLCANet (arXiv 2506.19406). — [PMC 10255981](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10255981/); [arXiv 2506.19406](https://arxiv.org/pdf/2506.19406)
- SAM on RS imagery: a zero-to-one-shot study (arXiv 2306.16623) reports Dice from about 0.44 to 0.96 across targets at 0.01–0.45 m resolution, depending on the prompt type, and a noticeable accuracy drop at resolutions coarser than 30 cm. — [arXiv 2306.16623](https://arxiv.org/html/2306.16623v1)
- A MDPI study of SAM on agricultural and urban green space finds arable land segmented better at 0.5–1 m. At ≥ 3 m, smaller image sizes and more point prompts help, which is an image-size × GSD interaction for SAM 1 with point prompts. — [Remote Sens. 16(2):414](https://www.mdpi.com/2072-4292/16/2/414)
- A snippet reports single-pass SAM2 coverage of 30–68% across scenes from 5 cm to 4.78 m GSD, rising to 91–98% with the authors' approach. The approach was not identified (unverified). — search result for [Remote SAMsing, ScienceDirect](https://www.sciencedirect.com/science/article/pii/S1569843226004449)
- TASAM (arXiv 2509.15795) reports zero-shot SAM at 48.3 mIoU on LoveDA vs 60.5 fine-tuned (ViT-B). — [arXiv 2509.15795](https://arxiv.org/pdf/2509.15795)
- "Promptable Concept Segmentation from Above" (Dabaja & Celik, arXiv 2607.09583, Jul 2026) evaluates SAM 3 zero- and one-shot on RS classification, detection and instance segmentation. Text prompts add a "ground-level semantic bias" that degrades localisation, while visual prompts align better. Failures include a text prompt for a harbour segmenting the water. The abstract says SAM 3 is "fundamentally limited by subpixel accuracy". Numbers not retrieved. — [arXiv 2607.09583](https://arxiv.org/pdf/2607.09583)
- *(from repo; verify against the paper)* Lim et al., "Dual Context-Conditioned OVSS in Remote Sensing", IEEE Access 14:43664–43678 (Mar 2026, doi 10.1109/ACCESS.2026.3674757), names "processing each tile independently without considering surrounding contexts" and adds context from other windows inside the benchmark image. Ding et al. 2022 (TGRS, "Looking outside the window") and Liu et al. 2023 (ICCV, "Seeing beyond the patch") are the supervised wide-context line. — CONTEXT_PADDING_RESULTS.md §12
- *(from repo)* U-Net's overlap-tile strategy (Ronneberger et al. 2015) is the origin of "predict on a larger window, keep the centre".

### Inferences
- Novelty of "add orthophoto context" as a technique: none (overlap-tile, GLNet, Ding 2022). Novelty of "tile isolation loses context in training-free OVRSS": pre-empted by Lim et al. 2026.
- What is plausibly open: (a) a resolution × context decomposition for frozen foundation models with a fixed internal input size. The project's finding is that the gain appears where tiles are smaller than SAM 3's 1008 px input (Potsdam/Vaihingen) and cancels where they fill it (LoVEDA 1024), and that ConInfer breaks at 896 px. That is a statement about the evaluation protocol of frozen models, which neither GLNet-style trained models nor Lim et al. address. (b) Cross-pipeline measurement (SAM 3, ProC-SAM3, SegEarth-OV, ConInfer) with matched-scale controls. I found no equivalent.
- The GSD studies above concern SAM 1/2 with geometric prompts. None concerns SAM 3's text-concept semantic head and its presence gate, so "SAM 3 effective GSD after its internal resize" appears unstudied (*inferred*, search-based).

### Gaps
- I could not retrieve the original Ding et al. 2022 or Lim et al. 2026 texts to confirm their exact protocols, and the latter's details rely on the repo note.
- I found no paper on "resolution budget" or "input-size-aware tiling" for SAM 3 or ViT-based OVSS, but a full-text search was not possible.

## Q5. Contextual failure (assimilation vs contrast), co-occurrence bias, context attacks on VLMs and segmentation

### Takeaway
Context and co-occurrence bias in CLIP is well documented (train/tracks, boat/sea, backgrounds driving labels), and SAM 3 false positives under "context conflict" have a 2026 counterfactual benchmark (CAFE, arXiv 2605.09591). The user's specific findings are different and I found them nowhere: a *real* surround (not an adversarial patch or counterfactual prompt) paints a class onto a tile lacking it (assimilation, SAM 3 and ProC-SAM3), versus the opposite contrast effect in a GMM-transductive method (ConInfer erasing 38–41% of a tile's own class). The assimilation/contrast framing, measured across pipeline families, looks open. It must cite CAFE and the CLIP co-occurrence work.

### Cited Findings
- CLIP-DINOiser (arXiv 2312.12359): CLIP gives similar features to "train" and "train tracks", and to "boat" and "sea", attributed to co-occurrence. The authors also argue that the supervised-style evaluation setup limits OV work. — [arXiv 2312.12359](https://arxiv.org/pdf/2312.12359)
- "From Pixels to Concepts: Do Segmentation Models Understand What They Segment?" (CAFE, arXiv 2605.09591) builds positive prompts with misleading negatives (Superficial Mimicry, Context Conflict, Ontological Conflict). SAM 3's image-level presence head improves robustness in some cases but is insufficient for ontological conflicts, and an MLLM agent reduces false positives and concept swaps. — [arXiv 2605.09591](https://arxiv.org/html/2605.09591v1)
- Background-driven CLIP predictions: a 2025 benchmark finds strong background–class correlations, e.g. railway backgrounds push predictions toward locomotive classes (arXiv 2511.12978). — [arXiv 2511.12978](https://arxiv.org/pdf/2511.12978)
- Counterfactual calibration of object–scene co-occurrence in CLIP using PMI (arXiv 2510.26466). Pasting a rarely co-occurring object lowers CLIP zero-shot accuracy by up to 10% (arXiv 2507.08000). Co-occurrence prompts cause hallucination in multi-label zero-shot (DualPrompt, ICLR 2026). — [arXiv 2510.26466](https://arxiv.org/pdf/2510.26466); [arXiv 2507.08000](https://arxiv.org/html/2507.08000v1); [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009604)
- SAGE (AAAI 2026, arXiv 2511.13005) selects prompts training-free to mitigate spurious background bias. Classification only. — [arXiv 2511.13005](https://arxiv.org/html/2511.13005v1)
- SAM 3 in RS: text prompts mis-segment the context, e.g. harbour → water, and confuse look-alike concepts (tennis vs basketball courts) (arXiv 2607.09583). — [arXiv 2607.09583](https://arxiv.org/html/2607.09583v1)

### Inferences
- "SAM 3 hallucinates concepts from context" is partly published (CAFE: context conflict; Dabaja & Celik: RS examples). A paper should not claim to discover that context causes false positives.
- Plausibly open (*inferred*): (i) quantifying spillover from **real, deployment-realistic surrounds** with tile-only scoring, a presence-vs-dense decomposition, and replication across sensors; (ii) the opposite-sign contrast effect in batch/frame-transductive methods (GMM, TransCLIP-like). I found no source describing "contrast" errors for transductive VLM segmentation. StatA's critique concerns batch class composition in classification, which is the nearest.

### Gaps
- I did not find adversarial-patch or "context hijacking" attacks on SAM 3 specifically. Searches returned only counterfactual-prompt benchmarks.
- I did not verify whether CAFE includes aerial imagery.

## Q6. Label-efficient RS segmentation baselines (10–200 labelled images) vs training-free methods

### Takeaway
Few-shot RS segmentation is benchmarked (OEM-GFSS; FoMA won its first phase), and training-free few-shot segmenters now claim to beat training-based few-shot methods on RS (FROST, 2026). I found no paper comparing *training-free OVRSS* against a *small supervised student trained on the same labels the baseline spent tuning τ*, i.e. the equal-budget comparison and break-even curve that the project measured. The OVRSISBench line itself reports trained methods (Pi-Seg 45.64 on DLRSD) well above training-free ones (≤ 26.31). Saying "a small student beats calibrated SAM 3; fusion is best" is a credible, under-reported baseline result, not a new method (FoMA-style fusion exists).

### Cited Findings
- OEM-GFSS (arXiv 2409.11227, IEEE) describes itself as the first generalised few-shot segmentation benchmark for RS. Baseline DIaM. FoMA (foundation-model-assisted) outperformed all other methods on novel-class mIoU and the final weighted average in phase 1. — [arXiv 2409.11227](https://arxiv.org/html/2409.11227); [IEEE](https://ieeexplore.ieee.org/document/10741284/)
- A general FSS benchmark for the foundation-model era (arXiv 2401.11311) argues that classic FSS benchmarks emphasise in-domain generalisation and suit web-trained VFMs poorly, and compares VFMs under simple adaptation. — [arXiv 2401.11311](https://arxiv.org/pdf/2401.11311)
- "Towards Realistic Open-Vocabulary RS Segmentation" (OVRSISBench / Pi-Seg, arXiv 2604.15652): training-free methods suffer severe domain gaps on RS-specific concepts, and the trained Pi-Seg beats training-free baselines. — [arXiv 2604.15652](https://arxiv.org/html/2604.15652v2) *(numbers 45.64 vs 26.31 from repo BASELINE_NUMBERS.md)*
- FROST (arXiv 2606.31136): a training-free few-shot segmenter with frozen features and nonparametric statistics that claims to beat the strongest training-based few-shot methods on RS at every support size (unverified). Also a training-free entity-level few-shot RS segmenter (arXiv 2607.29278). — [arXiv 2606.31136](https://arxiv.org/pdf/2606.31136); [arXiv 2607.29278](https://arxiv.org/pdf/2607.29278)
- DINOv3 for OVSS of RS imagery (arXiv 2605.03175) and a CVPRW 2026 EarthVision training-free CLIP+SAM text-based RS segmentation paper (Sosa et al.) are recent training-free competitors. — [arXiv 2605.03175](https://arxiv.org/pdf/2605.03175); [CVPRW 2026](https://openaccess.thecvf.com/content/CVPR2026W/EarthVision/html/Sosa_Enabling_Training-Free_Text-Based_Remote_Sensing_Segmentation_CVPRW_2026_paper.html)
- *(prior knowledge, not re-fetched)* Oliver et al., "Realistic Evaluation of Deep Semi-Supervised Learning Algorithms" (NeurIPS 2018, arXiv 1804.09170) is the methodological precedent the project cites for "does the ranking survive equal supervision". — [arXiv 1804.09170](https://arxiv.org/abs/1804.09170)

### Inferences
- The "equal-supervision" critique of training-free OVRSS is analogous to Oliver et al. 2018 for semi-supervised learning and to StatA 2025 for VLM TTA. I found no OVRSS paper making it. This is the most defensible open slot: a realistic-evaluation paper, with negatives that are bounded rather than a new method.
- FROST's claim (training-free few-shot beats training-based few-shot on RS) cuts against the project's "200-tile student beats calibrated SAM 3". The two differ in setting: FROST is few-shot with support images, the student is trained. A careful paper should address FROST if it is peer-reviewed by submission.

### Gaps
- FoMA's paper (CVPRW 2024) was not retrieved, so the exact number of labelled images and its fusion design are unverified.
- No full-text check of FROST's or Pi-Seg's tables was possible.

## Overall: what is published vs open (for the report writer)

| proposed contribution | status | why |
|---|---|---|
| per-class τ / scale as a *technique* | published in substance | Lipton 2014; vector/temperature scaling; DAC for CLIP |
| per-class τ fitted for *OVSS mIoU*, multi-pipeline, equal budget | **appears open** | only single/global thresholds found (2502.11891, SAM 3 baselines) |
| label-free threshold estimation | crowded, and the project's negatives are consistent with StatA/TTAB | report as a bound |
| new TTA/transductive OVSS method | published (MLMP NeurIPS 2025, Seg-TTO, SemLA, TransCLIP) | low novelty |
| batch-dependence of a published OVRSS number (ConInfer) | **appears open** as a dense-prediction / RS finding | StatA covers classification only |
| conformal per-class precision maps | published framework (Mossina 2024/2025, CRC) | low novelty |
| orthophoto context restores accuracy | technique published (overlap-tile, GLNet, Ding 2022); tile-isolation noticed (Lim 2026) | claim only the measurement |
| resolution-budget × context interaction for frozen fixed-input models | **appears open** | no SAM 3 input-size × tile-size study found |
| context spillover: assimilation (SAM 3) vs contrast (GMM transduction) | **partly open** | CAFE (2605.09591) covers counterfactual context conflict, not real surrounds or contrast |
| small supervised student vs calibrated training-free OVRSS at equal labels | **appears open** as an evaluation; fusion itself not new (FoMA) | OVRSISBench shows trained > training-free but not at equal small budgets |
