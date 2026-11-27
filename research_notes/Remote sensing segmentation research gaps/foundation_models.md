# Remote-sensing foundation models and how their segmentation is evaluated (2023-2026)

Read depth, per source (so the writer knows what was verified):
- FULL TEXT (pdftotext of the arXiv PDF, read directly): PANGAEA (arXiv 2412.04204), GEO-Bench (arXiv 2306.03831, NeurIPS 2023 D&B).
- FULL TEXT through an HTML fetch, summarised by a fetch tool (quotes taken from that output; the last 10-50k characters of each page were not read): GEO-Bench-2 (2511.15658), Copernicus-FM / Copernicus-Bench (2503.11849), TerraMind (2504.11171), Prithvi-EO-2.0 (2412.02732), Galileo (2502.09356), AnySat (2412.14123), SkySense (2312.10115), Scale-MAE (2212.14532).
- ABSTRACT ONLY: Xu et al. "Specialized Foundation Models Struggle to Beat Supervised Baselines" (2411.02796); Pant, "Auditing GeoFM Evaluation for Field-Extent Segmentation" (2611.00054, TMLR 08/2026); alpine habitat change benchmark (2511.00073, Remote Sensing 2026); RemoteCLIP (2306.11029); SkySense abstract; SkySense V2 (search snippets only).
- SEARCH SNIPPETS ONLY (not opened): Corley et al., CVPRW 2024 (2305.13456).
- NOT READ (no claims made): SatMAE, CROMA, DOFA, SpectralGPT, GeoRSCLIP, SatlasPretrain, SSL4EO-S12 original papers; PANGAEA leaderboard page; "Scalable and Trustworthy EO Foundation Models" (2607.07758, appeared only as a search hit).

## Q1. Do foundation models consistently beat simple supervised baselines (UNet/ResNet) on segmentation, and at which label budgets?

### Takeaway
No. Under PANGAEA's frozen-encoder protocol, a UNet trained from scratch is top-2 most often at 100% labels. GFMs gain ground only at 10% labels. Later models (TerraMind) beat UNet on the average, but not on every dataset. GEO-Bench and GEO-Bench-2 find that natural-image (ImageNet) backbones match or beat RS-specific models on high-resolution RGB segmentation. Independent audits (Xu et al., Pant 2026) reach the same conclusion: well-tuned simple supervised models match or beat GFMs.

### Cited Findings
- PANGAEA abstract: GFMs "do not consistently outperform supervised models." Fig. 1 caption, full labels: "supervised baselines – especially UNet – outperform most of the models". At 10% labels: "some GFMs – e.g. CROMA – excel and outperform both other GFMs and supervised baselines, although still competitive." — [PANGAEA, arXiv 2412.04204](https://arxiv.org/abs/2412.04204)
- PANGAEA §5.1, "Strong Convolutional Baseline": "UNet achieves the best results on HLS Burn Scars (84.51 % mIoU), Sen1Floods11 (91.42 % mIoU), and AI4SmallFarms (46.34 % mIoU) ... learning the features through convolution is the best approach for one-class datasets." On regression (BioMassters), "even supervised baselines do better than GFMs (35.67 RMSE w.r.t. second best 36.11 RMSE with SpectralGPT)." — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA §5.2: "UNet achieves a score of 6 for this metric [#Top-2] with fully labeled datasets, but its score decreases to 4 and 2 for the 50% and 10% labeled data scenarios ... CROMA achieving a score of 6 in the 10% labeled data scenario." The paper is internally inconsistent: §5.1 says UNet is top-2 "5 times", while Table 5 and §5.2 say 6. — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA Table 6 (50% labels), selected rows (mIoU): UNet AI4Farms 45.02 vs the best GFM 29.27 (Prithvi); UNet Sen1Floods11 90.91 vs CROMA 90.57; UNet HLS Burns 82.39 vs CROMA 81.52; UNet MADOS 43.87 vs GFM-Swin 63.37. — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA also gives a resolution / pre-training-domain explanation: "Multi-spectral datasets tend to use low-resolution images, on which UNet excels. GFMs trained on high-resolution images, e.g. Scale-MAE, underperform in this setting." — [PANGAEA](https://arxiv.org/abs/2412.04204)
- TerraMind on PANGAEA (Table 6), average mIoU / average rank: TerraMind-v1-L 59.57 / 3.44, v1-B 58.35 / 3.94, UNet 57.58 / 4.89, best other GFM CROMA 55.29 / 6.61, ViT 54.13 / 10.28. The paper claims to be "the only foundation model approach in EO that across the PANGAEA benchmark outperforms task-specific U-Net models", but per the table UNet still beats TerraMind-v1-B on BurnScar, Sen1Floods11, FBP, DEN, SN7 and AI4Farms. TerraMind also excludes xView2 and BioMassters ("we could not reproduce the reported performances"). — [TerraMind, arXiv 2504.11171](https://arxiv.org/abs/2504.11171)
- The TerraMind text says v1-L improves by "approximately 2pp avg. mIoU" over v1-B; its Table 6 gives 59.57 vs 58.35 (≈1.2 pp). This is a prose-vs-table mismatch. — [TerraMind](https://arxiv.org/abs/2504.11171)
- Prithvi-EO-2.0 vs U-Net (fine-tuned): US crop segmentation 50.7 (600M) / 48.6 (300M) vs U-Net 42.6 mIoU. Burn intensity 31.1–31.2 vs 26.3. Landslide4Sense full data 71.3 (300M) vs 70.4, and at ~1% data 67.0 (600M) vs 59.7. PASTIS: 53.4 (600M) / 51.6 (300M) vs U-TAE 52.9. Above-ground biomass: the BioMassters winning baseline (RMSE 27.49) beats the best Prithvi (33.40). — [Prithvi-EO-2.0, arXiv 2412.02732](https://arxiv.org/abs/2412.02732)
- GEO-Bench (classification, RGB): "perhaps disappointingly, the existing model pre-trained on remote sensing data does not exhibit any improvement compared to their timm pre-trained weights, i.e., ResNet18-MoCo-S2, ResNet50-MoCo-S2, and ResNet50-SeCo-S2 are all comparable to ResNet18 on the aggregated performance." Its segmentation baselines are only ImageNet (timm) ResNet U-Net/DeepLabV3 (§6.3, App. A.3). No RS foundation model is evaluated on its segmentation track in the paper. — [GEO-Bench, arXiv 2306.03831](https://arxiv.org/abs/2306.03831)
- GEO-Bench-2: "no single model dominates across all tasks". ImageNet ConvNeXt models "excel on high-resolution tasks"; TerraMind, Prithvi and Clay "outperform them on multispectral applications such as agriculture and disaster response". GeoFMs beat ResNet-50 under full fine-tuning but "not larger models trained on natural images like ConvNeXt, particularly for high-resolution RGB-only tasks." — [GEO-Bench-2, arXiv 2511.15658](https://arxiv.org/abs/2511.15658)
- Copernicus-Bench (frozen encoder + UPerNet, 3 runs), Table 4: a supervised-from-scratch column beats Copernicus-FM on Cloud-S3 (63.0 ± 0.8 vs 62.0 ± 0.7 mIoU) and DFC2020-S2 (66.2 ± 0.7 vs 64.5 ± 0.1). Caveat: the column headers were ambiguous in the extracted text (two "Supervised" columns). — [Copernicus-FM, arXiv 2503.11849](https://arxiv.org/abs/2503.11849)
- AnySat: on FLAIR the pretrained model is 0.5 points behind training from scratch, which the authors attribute to noise. Pretraining helps more "for smaller datasets like TreeSatAI-TS" than for dense segmentation. — [AnySat, arXiv 2412.14123](https://arxiv.org/abs/2412.14123)
- Scale-MAE, SpaceNet v1 buildings, UperNet: Scale-MAE 78.9 mIoU vs SatMAE 78.0, vanilla MAE 77.9, ConvMAE 77.6, ViT-L from scratch 71.6. Margins over other SSL methods are about 1 mIoU, single runs. — [Scale-MAE, arXiv 2212.14532](https://arxiv.org/abs/2212.14532)
- Xu et al. (abstract only), across genomics, satellite imaging and time series: supervised models "no more complicated than a lightly modified wide ResNet or UNet" can "match or even outperform the latest foundation models"; "the benefits of large-scale pretraining have yet to be realized in many specialized areas". — [Xu et al., arXiv 2411.02796](https://arxiv.org/abs/2411.02796)
- Pant 2026 (abstract only, TMLR), field-extent segmentation: a from-scratch U-Net reached 0.89–0.98 AUROC and beat a frozen Prithvi linear probe in 5 of 6 regions. "The U-Net led the full 30-transfer matrix." — [Pant, arXiv 2611.00054](https://arxiv.org/abs/2611.00054)
- Alpine habitat change detection (abstract only), Clay v1.0 vs transformer U-Net (MiT-B2): macro IoU 0.233 vs 0.209, paired 95% CI +0.001 to +0.045. The best GFM beat a strong supervised U-Net, but only by a hair. — [arXiv 2511.00073](https://arxiv.org/abs/2511.00073)

### Inferences
- "GFM beats UNet" depends on the protocol (frozen GFM + UPerNet vs end-to-end UNet), the resolution and band match, and the label budget. At full labels on low-resolution multispectral or single-class tasks, UNet is usually as good or better. GFMs' relative advantage appears at 10% labels, and on high-resolution multi-class tasks when the GFM was pretrained at matching resolution.
- At high resolution (closest to our VHR OVSS setting: LoVEDA, Potsdam-like data), GEO-Bench-2 shows natural-image backbones (ConvNeXt) at least matching RS-specific GFMs. This argues for always including an ImageNet/natural-image baseline.
- Margins between SSL GFMs are often ~1 mIoU from single runs (Scale-MAE), within run-to-run noise as PANGAEA measured it (see Q2).

### Gaps
- I did not read CROMA, DOFA, SpectralGPT, SatMAE, SSL4EO-S12 or SatlasPretrain in full. Their own UNet comparisons, if any, are not verified here.
- Which supervised baselines Xu et al. used for satellite imaging (which datasets, which FMs) is not visible in the abstract.
- The PANGAEA leaderboard (updated results for newer models) was not checked.

## Q2. Evaluation-protocol inconsistencies: decoders, frozen vs fine-tuned, resolution/bands, tuning budgets, selection on test sets, subsets

### Takeaway
Protocols differ on almost every axis between papers and between benchmarks:
- frozen + UPerNet (PANGAEA, Copernicus-Bench) vs full fine-tuning with a 16-trial HPO (GEO-Bench, GEO-Bench-2) vs linear probe (Galileo, AnySat);
- zero-padding vs resizing of missing bands;
- numbers copied from other papers (SkySense);
- datasets dropped because they could not be reproduced (TerraMind);
- validation sets substituted for unreleased test sets (AnySat on SICKLE).

GEO-Bench-2 shows that the frozen-vs-fine-tuned choice alone changes the ranking of more than 20% of model pairs.

### Cited Findings
- PANGAEA motivation: GFM "evaluation remains inconsistent and narrow. Existing works often evaluate on suboptimal downstream datasets and tasks, that are often too easy or too narrow". EuroSAT is "virtually solved (MTP [6] reports > 99% accuracy)". — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA protocol (§4):
  - "we evaluate the representation abilities of the models using frozen encoders" with a UPerNet decoder, while UNet and ViT baselines are "trained from scratch in an end-to-end manner". The comparison is therefore frozen GFM vs fully trained baseline.
  - Single hyperparameter set for all: "80 epochs using the Adam optimizer with an initial learning rate of 1e-4, a batch size of 8, and a weight decay of 0.05".
  - "The best-performing checkpoint on the validation set is kept and used to evaluate the model on the test set."
  - "we either crop (for larger images) or resize (for smaller images) the input images"; missing bands get "zero-padding".
  - RGB GFMs use only RGB of multispectral data.
  - xView2 required a deviation (batch size 32 instead of 8; App. A.5.1).
  - — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA §5.9, learning-rate sensitivity (7 LRs, 1e-2 to 1e-5, on MADOS and HLS Burn Scars): mostly stable. However, S12-Data2Vec gains +22% and S12-DINO +13% relative on MADOS with tuning (44.36 → 54.29; 49.37 → 55.75). The authors also note "the stochasticity of running multiple training runs is in the same order of magnitude as the gains achievable by learning rate tuning." — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA §5.8: end-to-end encoder fine-tuning has an effect that is "not consistent". — [PANGAEA](https://arxiv.org/abs/2412.04204)
- GEO-Bench recommendations (§4):
  - fine-tuning encouraged ("more representative of practical usage");
  - HPO "within a maximum budget of 16 trials per task" (footnote: "this favours models that are less sensitive to hyperparameter tuning");
  - early stopping on validation;
  - augmentations limited to 90° rotations and flips (random crop/resize "reduces the spatial resolution, which is often crucial");
  - footnote 7: "all datasets have been modified from their original version. Hence, our results are not directly comparable to other published results."
  - — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- GEO-Bench also subsampled large classes "to have near-uniform class sizes", to prevent "clever class imbalance techniques". Its benchmark therefore no longer measures long-tailed performance. — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- GEO-Bench-2:
  - "evaluation lacks standardized protocols";
  - HPO ≤ 16 trials per dataset on validation only, the best configuration repeated 5 times, UNet decoder for segmentation, IQM with stratified bootstrap;
  - "full fine-tuning consistently outperformed the frozen backbone approach", with ranking changes for over 20% of model pairs;
  - "the linear decoder consistently underperformed across most datasets";
  - datasets subsampled to ≤ 5,000 samples for pixel-wise tasks.
  - — [GEO-Bench-2](https://arxiv.org/abs/2511.15658)
- Copernicus-Bench: frozen encoder + UPerNet, AdamW, 50 epochs, "simple grid search over learning rates", test metrics at the best validation score, 3 runs mean ± std. Supervised baselines are trained for 80 epochs, so the epoch budget differs from the GFM arms. — [Copernicus-FM](https://arxiv.org/abs/2503.11849)
- Prithvi-EO-2.0 on GEO-Bench: 10 Bayesian HPO trials per model and dataset, 10 seeds. Decoders differ by backbone ("UNet for ResNets and UPerNet for transformer backbones"). Images resized to 224×224, and "each model received only the bands it was pretrained on". Other tasks use LoRA or full fine-tuning with fixed learning rates per task. The protocol therefore varies within the paper. — [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732)
- Galileo: "Input normalization, image sizes, and hyperparameter selections impact performance" (citing Corley et al.). The authors "re-run evaluations for all comparisons and sweep normalization methods and learning rates" instead of copying numbers. Segmentation (MADOS, Sen1Floods11, PASTIS) is evaluated by linear probing only, at 100/20/5/1% partitions. — [Galileo, arXiv 2502.09356](https://arxiv.org/abs/2502.09356)
- AnySat:
  - its segmentation head is "a simple linear layer applied to each subpatch", while its Table 1 lists baselines as "linear or UperNet probing";
  - competitors "use resizing (on PASTIS-HD and TreeSatAI) and sliding window aggregation (on SN7)";
  - SICKLE: "the test set has not been released, we use the validation set";
  - a PASTIS-HD fold inconsistency (text "Fold 5", table caption "Fold 1");
  - the paper does not say whether baseline numbers were rerun or copied (fetch-tool reading of the text).
  - — [AnySat](https://arxiv.org/abs/2412.14123)
- SkySense (CVPR 2024): UperNet head, "consistent fine-tuning settings for fairness". Some competitor entries are marked † "the code and weights are not released until November 11th, 2023, thus we report the metrics from the paper". Potsdam is reported as mF1 (93.99 vs BFM† 92.12, the latter copied from its paper), not mIoU. No seeds or variance. — [SkySense, arXiv 2312.10115](https://arxiv.org/abs/2312.10115)
- Scale-MAE: earlier work used PSANet. For "even comparison, we test the current state-of-the-art SatMAE and ConvMAE methods with UperNet as well". PSANet rows (e.g. GASSL 78.5) still appear in the same table as UperNet rows. — [Scale-MAE](https://arxiv.org/abs/2212.14532)
- Corley et al., CVPRW 2024 (search snippet only): matching resizing and normalization to pre-training yields large gains, e.g. +32.28 OA on the So2Sat random split. "ImageNet pre-training remains a competitive baseline". The authors recommend comparing against simple baselines (ImageNet weights, random conv features, image statistics). — [Corley et al., arXiv 2305.13456](https://arxiv.org/abs/2305.13456)
- Pant 2026 (abstract): "Label proxies inflate results". Replacing polygon labels with ESA WorldCover cropland raised random-forest AUROC from 0.55–0.82 to 0.79–0.96. Frozen vs fine-tuned were equivalent in 9 of 12 region×model cells (TOST, ε = 0.02 AUROC, 10 seeds). — [Pant, arXiv 2611.00054](https://arxiv.org/abs/2611.00054)

### Inferences
- The headline "UNet beats GFMs" (PANGAEA) and "GFMs beat ResNet" (GEO-Bench-2) are not contradictory. They measure different things: frozen features + one fixed LR vs full fine-tuning + 16-trial HPO. Any claim must state which.
- Practices that recur across papers and threaten comparability:
  1. mixing copied and rerun numbers in one table (SkySense †, Scale-MAE PSANet rows);
  2. asymmetric budgets (frozen GFM vs end-to-end baseline; 50 vs 80 epochs);
  3. heterogeneous decoders within a table (AnySat linear vs UPerNet; Prithvi UNet for ResNet vs UPerNet for ViT);
  4. modified or subsampled datasets that break comparison with published numbers (GEO-Bench footnote 7; GEO-Bench-2 ≤ 5,000 samples);
  5. validation-as-test where test labels are unreleased (AnySat SICKLE);
  6. silently dropped datasets (TerraMind drops xView2, BioMassters).
- I found no paper among those read that selected checkpoints on the test set. All state validation-based selection. The exceptions are the validation-as-test substitution and CropHarvest in Galileo ("no validation sets against which the hyperparameters can be selected"; defaults used instead).

### Gaps
- Whether PANGAEA's numbers for each GFM match those in the GFMs' own papers (reproduction gap) was not tabulated here.
- I did not check whether SkySense V2 copies competitor numbers or reruns them (only search snippets: 16 datasets / 7 tasks, +1.8 average over SkySense).

## Q3. Label-efficiency claims: how are few-label regimes evaluated (random subsets, single draw, variance)?

### Takeaway
Few-label regimes are almost always fixed fractions of the training set (1–50%), drawn once:
- PANGAEA uses stratified 10/50%;
- GEO-Bench releases official 1–100% subsets;
- Galileo uses 1/5/20%.

Variance across seeds is reported only in some benchmarks (GEO-Bench 10 seeds, Copernicus-Bench 3 runs, GEO-Bench-2 5 repeats, Galileo 5 linear-probe runs). Variance across different draws of the labelled subset is, as far as I read, never reported. PANGAEA's tables are single numbers with no std.

### Cited Findings
- PANGAEA: "In data-scarce scenarios, we implement stratified sampling to preserve the overall distribution of the dataset ... organizing samples into bins that represent unique combinations of category proportions ... draw a proportionate number (e.g. 10%, 50%) of samples from each bin". Tables 5–7 report single values without std. Limitations promise future "release of a fixed stratified subsample for each dataset, and an arena-mode benchmarking, with fixed command lines and randomness". At publication, then, subsets and randomness were not fixed for outside users. — [PANGAEA](https://arxiv.org/abs/2412.04204)
- GEO-Bench:
  - "official subsets of the training sets with train ratios of (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)", with fixed validation and test sets;
  - "3-5 seeds are not enough to obtain reliable confidence intervals ... we recommend retraining the selected hyperparameter configuration for at least 10 different seeds";
  - IQM with bootstrap (n = 1000);
  - "we can observe the noise due to the hyperparameter selection process that is not accounted for by repeating 10 seeds with fixed hyperparameters";
  - ConvNeXt-B-timm "only requires 2% of the training set to obtain aggregated performances comparable to that of ResNet18-Rnd".
  - — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- GEO-Bench also notes that the confidence interval it plots is the uncertainty of the IQM, "significantly smaller than the variance of the raw seeds". — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- Galileo: partitions of 100/20/5/1%. "we run the linear probes 5 times and average the results". The feature-scaling choice is made on the first run, then fixed. — [Galileo](https://arxiv.org/abs/2502.09356)
- Prithvi-EO-2.0: Landslide4Sense at "~1% data" (67.0 vs U-Net 59.7); AGB 5–50% and PASTIS 10% subsets "assessed sample efficiency". The fetch output gives no per-subset draw variance. — [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732)
- SkySense: label efficiency is tested only for scene classification (AID, 1% training data, "4.17% higher OA than the second best Scale-MAE"). There is none for segmentation. — [SkySense](https://arxiv.org/abs/2312.10115)
- Copernicus-Bench: 3 runs per setting, mean ± std; no label-fraction study was visible in the read portion. — [Copernicus-FM](https://arxiv.org/abs/2503.11849)

### Inferences
- PANGAEA's central label-efficiency claim (UNet falls from 6 → 4 → 2 top-2 placements, CROMA rises to 6) rests on single runs of a single stratified draw per fraction. Its own §5.9 says run-to-run noise is comparable to LR-tuning gains. The claim is therefore not statistically supported as written.
- "Labelled fraction" is not a label budget in annotation effort: 10% of xView2 and 10% of AI4SmallFarms are very different pixel and tile counts. None of the read papers reports budgets in tiles, pixels or annotation time.
- No paper read varies which tiles are labelled (draw-to-draw variance) separately from training-seed variance. GEO-Bench's subsets are "official" (one draw).

### Gaps
- Whether GEO-Bench-2 has label-fraction experiments was not visible in the read portion.
- Whether CROMA's or DOFA's own papers report few-label segmentation with multiple draws: not read.

## Q4. Cross-region, cross-sensor and temporal generalization: tested or not?

### Takeaway
It is rarely tested, and where it is tested the drops are large. PANGAEA's one cross-region test (Five Billion Pixels) shows CROMA losing about 65% relative mIoU. Benchmarks acknowledge a Europe/North-America bias. Most GFMs are evaluated in-distribution, on the dataset's own split.

### Cited Findings
- PANGAEA §5.6: "The cross-region adaptation task on FBP presents a great challenge, primarily due to spatial autocorrelation". CROMA falls from 51.83 to 18.38 mIoU (another passage gives 21.10), and GFM-Swin from 67.18 to 35.39. The two CROMA figures are internally inconsistent. The FBP out-of-domain test set was created by the authors: "we created an out-of-domain test set (which wasn't available in the original release)". — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA introduction: "Many geospatial models are tested primarily on narrow tasks and datasets, leaving their ability to handle domain shifts—such as varying geographic regions, sensors, or temporal conditions—largely unexplored". Most benchmarks are "geographically biased towards North America and Europe". — [PANGAEA](https://arxiv.org/abs/2412.04204)
- PANGAEA multi-temporal: Prithvi scored the lowest mIoU on DynamicEarthNet (27.86%) and SatlasNet the lowest on PASTIS-R (17.51%), even though both are the GFMs that natively handle time; uni-temporal CROMA + L-TAE beat them. Multi-modal: "utilizing optical data alone generally yields superior results compared to incorporating SAR information". — [PANGAEA](https://arxiv.org/abs/2412.04204)
- GEO-Bench-2 limitations: "Dataset coverage remains biased toward Europe and North America"; "A SAR-specific capability is missing"; "Predictive uncertainty is not assessed." — [GEO-Bench-2](https://arxiv.org/abs/2511.15658)
- GEO-Bench limitations: it does not evaluate "fine-tune temporal data nor perform fusion with other types of data", and "spatial coverage could still be largely improved". Splits are spatially separated when generated ("ensuring no spatial overlap"). — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- Prithvi-EO-2.0: generalisation tests include leave-one-year-out cross-validation over 37 flux towers (GPP) and 12-frame inputs from a 4-frame-pretrained model (Sen4Map). Sen4Map (Europe) and PASTIS (France) are single-region. No cross-region segmentation test was visible. — [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732)
- AnySat: GeoPlex pretraining data "primarily covers the northern hemisphere"; probing "cannot be used ... for sensors too different from the training mix". — [AnySat](https://arxiv.org/abs/2412.14123)
- Copernicus-FM: the scope is limited to the Sentinel series and about one year of data (fetch summary of limitations). — [Copernicus-FM](https://arxiv.org/abs/2503.11849)
- TerraMind: geolocation over-predictions in North Africa and the Middle East, where the model "might confuse bare land and urban areas". Zero-shot water mapping reaches 45.4% IoU vs 82.2% for fine-tuned DeCUR. — [TerraMind](https://arxiv.org/abs/2504.11171)
- Pant 2026 (abstract): in a 30-transfer cross-region matrix the from-scratch U-Net led on AUROC and AP. Excluding Kenya, frozen decoders beat their fine-tuned counterparts across regions. — [Pant](https://arxiv.org/abs/2611.00054)
- Alpine habitat benchmark (abstract): one region (Gesäuse NP), a 2013 → 2019/2020 temporal transfer, 3 seeds. No other region was tested. — [arXiv 2511.00073](https://arxiv.org/abs/2511.00073)

### Inferences
- Cross-region drops (≈50–65% relative on FBP) dwarf the ~1–3 point margins by which GFMs beat each other in-distribution. In-distribution benchmark gains do not establish "foundation" generality.
- Random in-region splits (e.g. PANGAEA's "random 60-20-20 split" for one dataset, and stratified 70/10/20 for FBP's in-domain split) carry spatial autocorrelation, which PANGAEA itself names as the cause of the cross-region gap.

### Gaps
- Systematic cross-sensor tests (train on one sensor, test on another) for segmentation were not found in the papers read.
- I could not confirm whether SkySense or SkySense V2 test any cross-region segmentation split.

## Q5. Compute and carbon cost reporting; fair comparison at equal compute

### Takeaway
Pretraining GPU-hours are increasingly reported: Prithvi-EO-2.0 ~21k / ~58k, TerraMind ~9.2k for B and ~30k total, AnySat 1,760, Galileo 200–573 per model. SkySense reports hardware only. Carbon (tCO2) was not reported in any paper read. Benchmarks report parameters/GMACs but compare models at equal fine-tuning recipe, not equal compute. No paper read compares a GFM against a baseline given the same total compute (pretraining included).

### Cited Findings
- Prithvi-EO-2.0: 300M models used 80 GPUs for "∼21,000 GPU-hours"; 600M used 240 GPUs for "∼58,000 GPU-hours" (A100 40GB). "all fine-tuning experiments conducted in this work require a single GPU". No tCO2 in the read portion. — [Prithvi-EO-2.0](https://arxiv.org/abs/2412.02732)
- TerraMind: v1-B training "took 12 days on 32 A100 GPUs, i.e., 9'216 GPU hours". Pretraining experiments in total are roughly 30K GPU hours. No carbon reporting was visible. — [TerraMind](https://arxiv.org/abs/2504.11171)
- AnySat: "pretrained on GeoPlex using 1760 GPU-hours on an NVIDIA H100 GPU". "Fine-tuning takes between 10 and 40 hours"; linear probing about 2 h. — [AnySat](https://arxiv.org/abs/2412.14123)
- Galileo: Table 12 gives ViT-Nano 200, ViT-Tiny 259, ViT-Base 573 GPU-hours (500 epochs, H100). — [Galileo](https://arxiv.org/abs/2502.09356)
- SkySense: "pre-trained with a batch size of 240 samples, distributed over 80 A100-80GB GPUs". Total GPU-hours were not in the read portion. — [SkySense](https://arxiv.org/abs/2312.10115)
- PANGAEA Table 4 reports GMACs and parameters (e.g. CROMA 139.23 GMacs vs UNet 27.38). Limitations: "the computational resources required for training and fine-tuning GFMs may limit accessibility". Largest GFMs ≈ 350M params vs CLIP ViT-L/14 ≈ 430M; pretraining data of 1 TB (Prithvi) or 30 TB (Satlas) vs LAION-5B > 200 TB. — [PANGAEA](https://arxiv.org/abs/2412.04204)
- GEO-Bench reports params, memory, forward time and convergence time (App. A.6). It argues that smaller benchmarks need "less energy for computation". The 7-ratio label sweep costs "about 1.88 times longer than just training on the full training set". — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- Pant 2026 (abstract): for Prithvi, a frozen decoder trains "about 110× fewer parameters than full fine-tuning", with equivalent results in 9 of 12 cells. — [Pant](https://arxiv.org/abs/2611.00054)

### Inferences
- The "foundation" premium is a pretraining cost (10^3–10^4.8 GPU-hours) set against downstream margins over a from-scratch UNet that are often near zero or negative at full labels. No paper read amortises this or reports equal-compute comparisons.
- Inference cost per tile (needed for a cost table like ours) is rarely given; AnySat's per-tile latency (≈3 ms vs ≈10 ms for Scale-MAE) is an exception.

### Gaps
- No tCO2 / energy figures were found. This may exist in appendices not read (e.g. the second halves of the Prithvi-EO-2.0 and SkySense pages).

## Q6. What the benchmark papers list as open problems

### Takeaway
The benchmarks converge on several open problems:
- multi-temporal and multi-modal (SAR+optical) fusion, where GFMs underperform;
- geographic bias;
- missing uncertainty assessment;
- reproducibility (fixed subsets and randomness);
- saturation of easy datasets;
- single aggregate scores hiding capabilities.

### Cited Findings
- PANGAEA:
  - the need for "dedicated multi-temporal foundation models";
  - optical+SAR fusion "remains a significant challenge for GFMs";
  - geographic and domain coverage should expand, including "aerial and drone datasets";
  - reproducibility features planned ("fixed stratified subsample", "arena-mode benchmarking");
  - conclusion: specialised baselines "most of the time can still be a strong counterpart", and "We advocate for surveying and testing a representative set of GFM approaches".
  - — [PANGAEA](https://arxiv.org/abs/2412.04204)
- GEO-Bench limitations:
  - no temporal or fusion evaluation;
  - limited spatial coverage;
  - "as pre-trained models become stronger, they will get closer to the theoretical limit ... we expect a bigger overlap between error bars when comparing 2 different models";
  - GeoLifeClef 2022 was discarded because "all models were performing equally badly", and m-eurosat had "limited discriminativity".
  - — [GEO-Bench](https://arxiv.org/abs/2306.03831)
- GEO-Bench-2: "Single-aggregate metrics obscure GeoFM's strengths and constrain research directions". Missing SAR capability; Europe/NA bias; "Predictive uncertainty is not assessed". Model adaptation "remains an active research area with significant variation across models and task types". — [GEO-Bench-2](https://arxiv.org/abs/2511.15658)
- TerraMind: "none of the benchmarking model can be applied in a zero-shot context" (EO GFMs need task-specific decoders and labels). — [TerraMind](https://arxiv.org/abs/2504.11171)
- Corley et al. (snippet): always compare against simple baselines and match the resize/normalisation of pre-training. — [Corley et al.](https://arxiv.org/abs/2305.13456)
- Xu et al. (abstract): new FMs should be compared against strong, well-tuned supervised baselines, and the authors release automated workflows for that. — [Xu et al.](https://arxiv.org/abs/2411.02796)

### Inferences (relevant to an OVSS-on-VHR paper)
- The EO GFM benchmarks (PANGAEA, GEO-Bench, Copernicus-Bench) are dominated by Sentinel/Landsat-scale data. VHR land-cover segmentation (LoveDA, Potsdam, Vaihingen, UAVid) appears only sparsely (SkySense uses Potsdam with mF1; PANGAEA lists aerial/drone data as future work). This leaves a gap our setting can occupy.
- The recurring missing pieces map onto standard good practice:
  - equal-label comparison with a well-tuned from-scratch / ImageNet baseline;
  - variance over labelled-subset draws, not only seeds;
  - budgets in tiles/pixels, not percentages;
  - cross-region splits;
  - per-tile inference cost;
  - no mixing of copied and rerun numbers.
- None of the read GFM benchmarks evaluates open-vocabulary (text-queried) segmentation. RemoteCLIP's own abstract lists no segmentation task; PANGAEA evaluates RemoteCLIP only as a frozen image encoder with a trained UPerNet.

### Gaps
- The PANGAEA v2 / leaderboard and any 2026 benchmark updates (e.g. newer GEO-Bench-2 results) were not read.
- "Scalable and Trustworthy Earth Observation Foundation Models" (arXiv 2607.07758) appeared in search with a summary saying GFMs often fail to beat supervised baselines. I did not open it, so no claim from it is made here.
