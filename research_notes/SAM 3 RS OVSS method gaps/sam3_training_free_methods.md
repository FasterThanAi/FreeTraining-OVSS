# Training-free (parameter-free) SAM 3 methods for remote-sensing OVSS, 2025-2026: assumptions, failures, missing experiments

Read on 1 Dec 2026. Read-depth tags used on every claim:
- **[full]**: the arXiv PDF text was extracted and the method, setup, tables, ablations and conclusion were read.
- **[partial]**: the PDF was extracted, but only the abstract, setup and grep-located passages were read.
- **[code]**: the released repository (config files and source) was read.
- **[abstract]**: the abstract or a search snippet only.
- **[3rd-party table]**: a number taken from another paper's comparison table, not from the method's own paper.

Evaluation-accounting points already in `reports/Remote sensing segmentation research gaps.md` are not repeated here (single runs, protocol drift, uncounted label use as an accounting problem). They appear only where they also show a method-fixable gap.

## Q0. Which papers exist, and what does each one do and assume? (per-paper notes)

### Takeaway
Ten SAM 3-based methods were found. Seven evaluate remote-sensing (RS) semantic segmentation themselves. CoCo-SAM3 and ActiveSAM evaluate natural images only; their RS numbers come from other papers' reproductions. CPR-SAM3 has no public paper; only code and a README exist. Every RS method keeps SAM 3 frozen, resizes inputs to 1008 px, and decides the catch-all class with a per-dataset threshold or a per-dataset output rule. Five of the seven RS papers change *which words are queried*. Prompt or description selection is the dominant lever in their own ablations.

### Cited Findings

**SegEarth-OV3 (Li et al., arXiv 2512.08730v2): [full] for the method, setup, Tables 1-4 and the conclusion; the change-detection and 3D sections were skimmed.**
- *Method.* Instance-head maps are aggregated by a confidence-weighted max. They are max-fused with the semantic head, multiplied by the presence score, and argmaxed. Pixels below τ become "background". For multi-prompt classes, the prompt with the highest probability is kept (Sec. 3.2) — [arXiv](https://arxiv.org/abs/2512.08730)
- *Assumptions, from its own text.*
  - "Input images are resized to 1008×1008".
  - "some categories are augmented with synonyms".
  - "The background threshold τ and the initial confidence threshold for the Transformer decoder are slightly adjusted for each dataset to achieve roughly optimal performance" (Sec. 4.1).
  - The released class files rewrite names, e.g. LoveDA `barren,bareland,soil` [code, cited in the context file] — [arXiv](https://arxiv.org/abs/2512.08730); [cls_loveda.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_loveda.txt)
- *Own failures.*
  - On GID (GF-2), 42.2 mIoU, below SegEarth-OV (CLIP) at 46.3 (Table 3). The authors blame lower resolution, blurred textures and "continuous macroscopic land-cover categories (e.g., forest and farmland)", and say CLIP methods are better "for such low-resolution or continuous scenes" (Sec. 4.4).
  - Weakest binary tasks: Massachusetts roads 27.7 IoU, SpaceNet 35.6, WHU Sat.II buildings 44.2 (Table 2) — [arXiv](https://arxiv.org/abs/2512.08730)
- *Own ablation.* The only ablation is head fusion (Table 4):
  - instance-only: LoveDA 32.2, UAVid 50.4, xBD 61.4, CHN6-CUG 38.4;
  - semantic-only: 35.4 / 47.1 / 44.9 / 39.5;
  - fused: 47.4 / 54.7 / 64.3 / 49.6.
  - No numeric ablation of presence filtering was found in the read text; it is argued by Fig. 3 (qualitative) — [arXiv](https://arxiv.org/abs/2512.08730)
- *Headline.*
  - Eight-dataset mean 53.4: LoveDA 47.4, Potsdam 57.8, Vaihingen 60.8, iSAID 27.6, OEM 42.9, UAVid 54.7, UDD5 71.7, VDD 64.5.
  - SegFormer-b0 "Oracle" on full training data: 50.0 / 74.3 / 61.2 / 36.2 / 64.4 / 59.7 / 56.5 / 62.9 (Table 1). SegEarth-OV3 exceeds it only on UDD5 and VDD.
  - It is far below the oracle on Potsdam (−16.5), OEM (−21.5) and iSAID (−8.6) — [arXiv](https://arxiv.org/abs/2512.08730)
- *Scope beyond 2D.* Change detection (LEVIR-CD, WHU-CD, S2Looking) and 3D (STPLS3D) are included. The only multi-temporal handling is bi-temporal change detection — [arXiv](https://arxiv.org/abs/2512.08730)

**ProC-SAM3 (Song et al., arXiv 2606.21863v2): [full] + [code].**
- *Method.*
  - OPC: Qwen3-VL-8B generates candidate prompts per class; a "Category Matcher" and "Expansion Constraints" filter them.
  - POBI: cached text embeddings and batched decoding.
  - PGRF: a presence × confidence × agreement gate on the instance residual, then a pixel-wise max over prompts (Sec. II) — [arXiv](https://arxiv.org/abs/2606.21863)
- *Claims.*
  - "training-free and GT-free". ConceptBank is criticised because "its concept bank is built from ground-truth masks".
  - Mean 56.1 on eight datasets vs 52.2 for its reproduction of SegEarth-OV3 (Table I) — [arXiv](https://arxiv.org/abs/2606.21863)
- **Code finding: the "MLLM prompt pool" is the hand-written constraint file.**
  - The released configs use `optimize_method='hybrid_strict'`.
  - In `core/qwen_agent.py`, that mode ends with `_apply_strict_constraint_projection`, whose docstring reads: "Project any refined prompt pool back onto the exact exp-file constraint set. This keeps the final serialized pkl aligned with the constraint file, while still allowing image-based refinement to happen internally for analysis/logging". The function returns the constraint prompts unchanged.
  - The final prompts are therefore the hand-written `configs/cls_*_exp.txt`, e.g. LoveDA `background,cluttered ground,miscellaneous land` and `agricultural,cropland,farmland,cultivated field` — [qwen_agent.py](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/core/qwen_agent.py); [cls_loveda_exp.txt](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/configs/cls_loveda_exp.txt) [code]
- *Code: the images the MLLM sees come from the evaluation split.*
  - `eval.py` collects "candidate validation image directories" from `test_dataloader.dataset.data_prefix.img_path`.
  - The repo ships `QwSAM3TestData/` with 20 LoveDA images (ids 2522-3355), 20 Potsdam tiles (scenes 2_13 to 5_14), 20 Vaihingen tiles and 23 iSAID tiles — [eval.py](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/eval.py); [repo tree](https://github.com/YanghuiSong/ProC-SAM3) [code]
- *Code: per-dataset decision settings.*
  - `prob_thd` 0.1 (LoveDA, Potsdam, Vaihingen), 0.3 (UAVid).
  - `confidence_threshold` 0.4 / 0.4 / 0.4 / 0.3.
  - About 20 `class_aggregation_*` constants per config.
  - The paper reports none of these — [cfg_loveda.py](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/configs/cfg_loveda.py) [code]
- *Own ablations.*
  - Table II (UDD5 / OEM / LoveDA): baseline 71.6 / 41.0 / 41.6; +OPC 72.8 / 48.3 / 44.3; +PGRF 73.4 / 48.9 / 46.1.
  - Table III, prompt source (UDD5 / OEM / LoveDA):
    - class name 71.6 / 41.0 / 41.6;
    - **open-ended MLLM 66.4 / 31.3 / 34.6 (mean 44.1, −7.3 vs class names)**;
    - text-only expansion 72.3 / 40.6 / 42.8;
    - image-conditioned 72.7 / 45.1 / 44.3;
    - constraint-guided 73.4 / 48.9 / 46.1 — [arXiv](https://arxiv.org/abs/2606.21863)
- *Baseline mismatch.*
  - Its reproduced SegEarth-OV3 is 41.6 on LoveDA and 41.0 on OEM, against 47.4 and 42.9 published.
  - ProC-SAM3's own LoveDA 46.1 is below SegEarth-OV3's *published* 47.4 (Table I) — [arXiv](https://arxiv.org/abs/2606.21863)
- *Cost.*
  - POBI raises Potsdam from 1.35 to 2.42 FPS (Fig. 5).
  - Qwen3 runs offline, "unloaded from GPU memory before SAM3 inference".
  - Prompt batch size is 1 for UDD5 / VDD / UAVid and 4 elsewhere. RTX 4090 — [arXiv](https://arxiv.org/abs/2606.21863)
- No limitations section. No per-class table. No variance — [arXiv](https://arxiv.org/abs/2606.21863)

**CoCo-SAM3 (Chen et al., arXiv 2604.19648v1): [full]. Not a remote-sensing paper.**
- *Benchmarks.* VOC20/21, PC59/60, COCO-Object/Stuff, Cityscapes, ADE20K only. "remote" does not occur in the method or experiments — [arXiv](https://arxiv.org/abs/2604.19648)
- *Method.*
  - Synonym evidence is aggregated by log-sum-exp.
  - Cross-class softmax normalisation over "the full candidate set C" gives "a unified comparable scale" (App. A, Eqs. 6-7).
  - The structural branch decodes the canonical name once.
  - Background is "obtained by rejecting low-confidence pixels in the unified score space". The value of that threshold was not found in the text read — [arXiv](https://arxiv.org/abs/2604.19648)
- *Results.*
  - Mean 64.3 vs vanilla SAM 3 57.5.
  - +3.9 on with-background benchmarks and +8.5 without background: the gain is largest when there is no catch-all class (Sec. 5.2).
  - Cost 902 → 934 ms/img, 10,563 → 10,722 MB (Table 5) — [arXiv](https://arxiv.org/abs/2604.19648)
- *Assumptions.*
  - Synonyms come from an LLM with a rule forbidding "hypernyms, hyponyms, parts, attributes ... that expand the original category boundary" (App. C). Gemini-3 Pro gives 64.0, GPT-5.2 64.3 (Table 6).
  - The prior weight λ = 0.7 was chosen because "Across the five datasets, prior = 0.7 achieves the best or near-best": selected on evaluated benchmarks (Sec. 5.3) — [arXiv](https://arxiv.org/abs/2604.19648)

**ConceptBank, "Taming SAM3 in the Wild" (Pei et al., arXiv 2602.06333): [full] (via the project's 27 Nov full-text reading in `docs/CONCEPTBANK.md`, re-checked against the PDF today) + [code, via that note].**
- *Method.*
  - Class prototypes come from mask-pooled SAM 3 embeddings of ground-truth crops of the **training split** (LoveDA 2,522 images, Table 9).
  - K representative crops are mined.
  - LLM candidate phrases are scored by Dice on those crops and fused into one embedding per class — [arXiv](https://arxiv.org/abs/2602.06333); [project note](/home/priyanshu/fable-ovss/docs/CONCEPTBANK.md)
- *RS results (Table 2).*
  - LoveDA 49.4, Potsdam 60.5, Vaihingen 63.0, iSAID 35.4 (mean 52.1).
  - Vanilla SAM 3 with class names: 35.6 / 54.1 / 49.1 / 17.7 (39.1). Against SegEarth-OV3 the gain is only about +2.0 / +2.7 / +2.2 / +7.8 (project note, from its App. Table 12) — [arXiv](https://arxiv.org/abs/2602.06333)
- *Own ablations, RS mean.*
  - Prompt expansion alone: 42.1 (Gemini) / 42.2 (GPT), +3.0 (Table 4).
  - Prototype anchoring: 45.5; representative mining: 48.2; full: 52.1 (Table 3).
  - **K = 1 crop per class already gives 48.1**; then K = 5: 51.0, K = 10: 52.1, K = 50: 52.5, K = 100: 51.8 (Table 6).
  - J = 1 (single best prompt): 48.1 (Table 7) — [arXiv](https://arxiv.org/abs/2602.06333)
- *Own limitation.* "When class definitions are ambiguous, overlapping, or evolve across datasets, the boundary between concept drift and annotation inconsistency becomes ill-posed, and even a calibrated concept bank cannot fully resolve inherently subjective labeling rules" (Limitation and Future Work) — [arXiv](https://arxiv.org/abs/2602.06333)
- *Cost.* A one-time build of 1.87-2.72 min for the RS datasets (Table 9). Inference relative FPS 1.25 vs 0.18 for on-the-fly multi-prompt (Table 5) — [arXiv](https://arxiv.org/abs/2602.06333)

**PhraseSAM (Zhu et al., arXiv 2611.36989v1, 27 Nov 2026): [full] for the method, setup, Tables I-VI and the ablation text.**
- *Method.*
  - An LLM receives "the full class list, with a definition and an initial query for each class" and generates foreground candidate phrases plus a **background phrase set** for the residual label.
  - Foreground phrases are selected on an unlabelled image pool for own-class support, separation and unique coverage.
  - "Directed correction": for competing class pairs (a → b), a log-score-difference threshold is set from "calibration pixels". These are confident *pseudo*-labelled pixels (top score ≥ 0.5 and ≥ 1.5× the second), not annotations. Each pixel gets at most one correction (Sec. III) — [arXiv](https://arxiv.org/abs/2611.36989)
- *Assumptions, from its own text.*
  - "the main experiments sample the image pool directly from the unlabeled test images to select phrases and configure correction rules": **transductive**, up to 256 images, all 40 for UDD5 and VDD (Table I).
  - "Following SegEarth-OV and SegEarth-OV3, we tune the background floor for each dataset" (Sec. IV-B).
  - The initial query may differ from the label name: "road initializes the impervious-surface class in Potsdam".
  - The LLM instruction "restricts traffic-road synonyms to roadway phrases".
  - About ten fixed constants (σ_core 0.5, ρ_core 1.5, n_core 32, τ_own 0.2, τ_sep 1.5, τ_cross 0.4, s_cal 8, n_cal 1, ...) are shared across datasets — [arXiv](https://arxiv.org/abs/2611.36989)
- *Results (Table II).*
  - 48.4 / 63.2 / 67.7 / 39.7 / 46.4 / 74.5 / 75.4 / 69.0, mean 60.5.
  - With a separate pool drawn from the training splits: mean 60.0 (−0.5).
  - Its re-run of SegEarth-OV3 without tiling gives UAVid 60.1 vs 54.7 published — [arXiv](https://arxiv.org/abs/2611.36989)
- *Own per-class failures (Table III).*
  - LoveDA: background 45.7, barren 34.3, forest 37.1.
  - Potsdam: clutter 22.4, tree 50.0. Vaihingen: clutter 36.9.
  - iSAID: baseball diamond 0.0, basketball court 3.1, helicopter 7.3, bridge 14.3, running track 16.0.
  - OpenEarthMap: bareland 0.3 — [arXiv](https://arxiv.org/abs/2611.36989)
- *Own ablation side effects (Table IV).*
  - Foreground expansion cuts VDD background −10.4, VDD road −6.8, Potsdam tree −5.4 and Potsdam building −4.1.
  - Directed correction "mislabels an additional 3.3 million facade pixels as roof and 3.8 million low vegetation pixels as tree", while still raising mIoU (Sec. IV-E) — [arXiv](https://arxiv.org/abs/2611.36989)
- *Sensitivity (Table V)* is run on the evaluated test sets. For example, τ_sep 1.5 → 2.5 lowers VDD from 75.4 to 72.5, and OEM ranges 45.5-48.2 over the grid — [arXiv](https://arxiv.org/abs/2611.36989)
- Code: github.com/crosage/phrasesam, created 22 Nov 2026 (GitHub API). Not read — [GitHub API](https://api.github.com/repos/crosage/phrasesam)

**ActiveSAM (Tien and Shen, arXiv 2606.16996v2): [full] for the setup, conclusion, appendices B-D and the ethics statement. A natural-image paper.**
- *Benchmarks.* Only VOC, Context, COCO-Object/Stuff, Cityscapes and ADE20K. RS work (SegEarth-OV3) is only cited in related work — [arXiv](https://arxiv.org/abs/2606.16996)
- *Method.*
  - Canonicalised prompts plus WordNet hypernym tokens.
  - A low-resolution presence preview prunes the vocabulary per image ("active set").
  - "Exclusive concept decoding" compares each pixel's joint score vector with class signatures. Background is a "null signature".
  - Signatures are estimated once from **9,858 COCO train2017 images** ("No annotation file is used"), shared across all benchmarks — [arXiv](https://arxiv.org/abs/2606.16996)
- *It is the only paper here with one global configuration.*
  - "no per-dataset hyperparameter tuning". It criticises SegEarth-OV3 for adjusting its thresholds per dataset.
  - Its sensitivity table keeps all 14 variants at ≥ 65.1 mean.
  - Calibrating on evaluation images would give 66.40 vs 66.02, "but we do not use it" (App. C) — [arXiv](https://arxiv.org/abs/2606.16996)
- *Own limitations (ethics statement).* "Its English lexical resources and calibration pool may underrepresent some concepts. Prompt filtering can also omit small or occluded objects" — [arXiv](https://arxiv.org/abs/2606.16996)
- *On RS, per others' reproductions [3rd-party table].*
  - LoveDA 41.1, Potsdam 40.6, Vaihingen 45.1, iSAID 28.3, OEM 40.7, UDD5 72.1, VDD 62.2, UAVid 53.3 (mean 47.9).
  - That is 17.2 below SegEarth-OV3 on Potsdam and 15.7 below on Vaihingen (ProC-SAM3 Table I; ROSE-SAM3 Table I) — [ProC-SAM3](https://arxiv.org/abs/2606.21863); [ROSE-SAM3](https://arxiv.org/abs/2611.28112)

**CPR-SAM3 (Chen et al., "Complementary Prediction Reconciliation"): [code] only. No arXiv or other paper found.**
- *Availability.*
  - A web search for the title and acronym (1 Dec 2026) found no arXiv or published version. This is a gap by absence, not a confirmed fact.
  - The README cites it as "Unpublished manuscript" (2026) — [README](https://github.com/Libai247/CPR-SAM3)
- *Method (README).* Candidates come from "SAM3's heads, decoder layers, and an aligned view". DINOv3 appearance prototypes "built from unlabeled reference images" resolve conflicts — [README](https://github.com/Libai247/CPR-SAM3)
- *Assumptions (docs/REPRODUCIBILITY.md, local clone at `9ab2f54`).*
  - Each benchmark has its own "output family": Vaihingen `direct_vote`, Potsdam `presence_vote`, LoveDA `schema_route`, OpenEarthMap `direct_raw`. These are "benchmark-specific settings, not a validated universal routing policy".
  - The README example builds the bank from `img_dir/val`, "a **transductive** setting".
  - "Exact agreement between this packaged implementation, the manuscript equations, and the ablation definitions has not been established".
  - Runtime and memory are "not measured".
  - Prompt banks are hand-written, e.g. LoveDA background = "background, unlabeled background, other land cover, unclassified area" (`configs/prompt_banks/loveda.json`) — [CPR-SAM3 repo](https://github.com/Libai247/CPR-SAM3) [code]
- *Reported (README).* Vaihingen 62.93, Potsdam 60.15, LoveDA 49.59, OEM 47.23, mean 54.98. The repo says these are "manuscript-reported reference values, not verified outputs of this source release" (`results/reference_metrics.json`) — [CPR-SAM3 repo](https://github.com/Libai247/CPR-SAM3)
- *Project measurement, not from the paper.*
  - The project reproduced the published numbers within 0.03 (Vaihingen 62.95, Potsdam 60.18, LoveDA 49.62).
  - At equal calibration (scale + thresholds on 200 tiles), CPR − SegEarth-OV3: −0.90 / −4.07 / +0.29.
  - Its gain costs 5 / 5 / 25 labelled tiles — [project scorecard](/home/priyanshu/fable-ovss/results/audit_wave2/SCORECARD.md)

**ROSE-SAM3 (Song et al., arXiv 2611.28112v1, 18 Nov 2026): [full] for the setup, Tables I-II and VI-VII, and the conclusion. Not in the assigned list; found by search.**
- *Method.*
  - Candidate descriptions are screened with frozen SAM 3 responses on unlabelled calibration images split into five folds. A candidate is kept if it passes "on at least four of five image folds".
  - A DAG search picks the combination (PromptBank).
  - SICH fuses instance evidence into semantic responses with "a fixed class weight w_c" — [arXiv](https://arxiv.org/abs/2611.28112)
- *Protocol.* "Test images are excluded from selection". OEM uses validation images. But "Dataset-specific decision thresholds are unchanged between clean and corrupted images", and "All correction coefficients, class weights, and the background threshold are fixed before evaluation". How they were chosen is not stated — [arXiv](https://arxiv.org/abs/2611.28112)
- *Results.*
  - Clean mean 57.3: 48.7 / 58.9 / 65.3 / 35.1 / 49.3 / 73.7 / 67.5 / 59.9 (Table I). Its own SegEarth-OV3 reproduction averages 53.8.
  - RS-OVSS-C (six corruptions, same labels): 54.7 vs SegEarth-OV3 51.8 (Table VI).
  - DAG selection gives +2.6 mean on four datasets; SICH +0.1-0.3 (Table II).
  - Cost 4.2 → 2.5 FPS (Table VII note) — [arXiv](https://arxiv.org/abs/2611.28112)
- *Own limitations.*
  - "Thin structures, small objects, and boundaries between visually similar classes remain challenging".
  - Shadow and motion blur "still weaken boundaries and thin structures, so added prompts do not restore spatial detail".
  - "Geographic and sensor shifts are outside this evaluation".
  - "SegEarth-OV3 remains competitive on LoveDA" under corruption — [arXiv](https://arxiv.org/abs/2611.28112)
- *Reproduction drift in one author group.* The same first author (Song) reproduces SegEarth-OV3 at LoveDA 41.6 / OEM 41.0 / UAVid 54.7 in ProC-SAM3, and at 47.4 / 44.2 / 56.8 in ROSE-SAM3 — [ProC-SAM3](https://arxiv.org/abs/2606.21863); [ROSE-SAM3](https://arxiv.org/abs/2611.28112)

**GFMR (Wang et al., arXiv 2610.04300, Oct 2026): [partial]. Found via ROSE-SAM3.**
- D4 (rotation/flip) views: three are selected and features are "repaired" against the original view (MH-D4VS, OAMR).
- PD-TTA "fine-tunes only the parameters of the GroupNorm layers online during inference". A new Adam optimiser is created per image; settings are fixed across experiments.
- It is test-time adaptation, not strictly parameter-free.
- It "follow[s] the text-prompting and prediction-fusion settings of SegEarth-OV3 by default", so it inherits the per-dataset thresholds and rewritten names. Mean 55.6 (abstract) — [arXiv](https://arxiv.org/abs/2610.04300)

**RSGPNet (Wang, Sun, Wang, Zhu, arXiv 2606.28410, JSTARS 2026 per ROSE's references): [partial].**
- SAM 3 is the segmenter. A text-guided coarse mask is turned into box prompts and re-prompted, with a coarse-to-fine consistency check.
- A_min = 80 px and the coarse-mask threshold were chosen by sweeps reported in its ablation tables — [arXiv](https://arxiv.org/abs/2606.28410)
- ROSE-SAM3's table gives it 47.4 / 57.8 / 60.8 / 27.6 / 41.9 / 71.7 / 67.3 / 56.8. That is identical to SegEarth-OV3 on LoveDA, Potsdam, Vaihingen, iSAID, UDD5 and UAVid [3rd-party table] — [ROSE-SAM3](https://arxiv.org/abs/2611.28112)

**GLoP-SAM3 (C. Liu et al., IEEE TGRS vol. 64, 2026, per the PhraseSAM and ROSE references): not accessed. No arXiv version found.**
- Its title per the references: "dual postprocessing framework with global-local prior fusion and reliability gating".
- Numbers [3rd-party table]: 46.2 / 57.9 / 62.2 / 28.0 / 46.6 / 72.6 / 64.7 / 55.4, mean 54.2 — [PhraseSAM](https://arxiv.org/abs/2611.36989); [ROSE-SAM3](https://arxiv.org/abs/2611.28112)

### Inferences
- The field's "method" is mostly a choice of *which words to query and how to merge their maps*. ProC-SAM3 (OPC +3.7 of +4.7 mean), ROSE-SAM3 (DAG +2.6 of +2.8), PhraseSAM (expansion + selection +4.9 of the cumulative gain on VDD and Potsdam) and ConceptBank (concept fusion on top of prototypes) all get most of their gain from the prompt set. The decoder-side changes (PGRF, SICH, GLoP, RSGPNet re-prompting) add ≤ 1 point where they are ablated.
- In the released code, ProC-SAM3's "GT-free MLLM calibration" reduces to hand-written prompt files, because the image-refined pool is overwritten. Its Table III comparison of prompt strategies therefore compares a hand-written list with MLLM outputs. This is an inference from the code; the paper does not say it.
- ProC-SAM3's ablation baseline (LoveDA 41.6) is about 6 points below the published SegEarth-OV3. Its LoveDA result (46.1) is below the published SegEarth-OV3 (47.4). Part of its claimed gain is a weaker reproduction.

### Gaps
- GLoP-SAM3 (TGRS) could not be accessed. No arXiv or open copy was found, so its assumptions are unknown.
- CPR-SAM3 has no manuscript. Its method claims rest on the README and code. Its ablations cannot be checked.
- PhraseSAM's code, and ROSE-SAM3's and GFMR's configs, were not read. Whether their per-dataset thresholds were chosen with labels is not stated in their texts.
- PhraseSAM's "class definitions" given to the LLM: the paper says "We follow SegEarth-OV3 for class definitions". Whether these are written legend definitions or only the class list could not be determined from the text.
- Out of scope but adjacent (not training-free OVSS methods): Dabaja and Celik, arXiv 2607.09583 (zero/one-shot evaluation of SAM 3 in RS), and Blushtein-Livnon et al., arXiv 2512.15564 (light fine-tuning). Shah et al., arXiv 2606.00556, is visual grounding, not OVSS.

## Q1. What does each method assume about the target data, and do they count it as labels?

### Takeaway
Every RS method needs target-specific choices it does not count as supervision:
- per-dataset background thresholds, in all methods that follow SegEarth-OV3, plus PhraseSAM, ROSE-SAM3 and ProC-SAM3;
- hand-rewritten class words or definition-like prompt files (all);
- for most, unlabelled target images, often the evaluation images themselves.

Only ConceptBank counts target labels, and it uses the whole training split. Only ActiveSAM uses one configuration for all datasets, and it was never tested on RS by its authors.

### Cited Findings
- *Per-dataset thresholds, stated in the papers.*
  - SegEarth-OV3: thresholds "slightly adjusted for each dataset to achieve roughly optimal performance" — [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]
  - PhraseSAM: "we tune the background floor for each dataset" — [PhraseSAM](https://arxiv.org/abs/2611.36989) [full]
  - ROSE-SAM3: "Dataset-specific decision thresholds" — [ROSE-SAM3](https://arxiv.org/abs/2611.28112) [full]
- *Per-dataset thresholds, in code only.* ProC-SAM3's configs (prob_thd 0.1-0.3, confidence 0.3-0.4) — [ProC-SAM3 configs](https://github.com/YanghuiSong/ProC-SAM3/tree/main/configs) [code]
- *Per-dataset output logic.* CPR-SAM3 uses a different output family per benchmark; "selecting a different family after checking test mIoU would be test-label tuning" (its own docs) — [CPR-SAM3](https://github.com/Libai247/CPR-SAM3) [code]
- *Global configuration.* ActiveSAM: "no per-dataset hyperparameter tuning", COCO-calibrated signatures — [ActiveSAM](https://arxiv.org/abs/2606.16996) [full]
- *Use of evaluation images.*
  - PhraseSAM main setting: yes (256 test images).
  - ProC-SAM3: its code points at the test image directory and ships evaluation tiles.
  - CPR-SAM3: README example (transductive).
  - ROSE-SAM3: no ("Test images are excluded").
  - ActiveSAM: no (COCO pool).
  - ConceptBank: no (training split, with labels).
  - Sources: [PhraseSAM](https://arxiv.org/abs/2611.36989); [ProC-SAM3 eval.py](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/eval.py); [CPR-SAM3](https://github.com/Libai247/CPR-SAM3); [ROSE-SAM3](https://arxiv.org/abs/2611.28112); [ActiveSAM](https://arxiv.org/abs/2606.16996); [ConceptBank](https://arxiv.org/abs/2602.06333)
- *Hand-written legend knowledge.*
  - PhraseSAM initialises Potsdam "impervious surface" with "road" and gives the LLM per-class definitions. It restricts road synonyms by instruction.
  - Its LLM-generated background sets encode each dataset's legend: UAVid background includes "parking lot, plaza, sidewalk, ... bus stop"; Potsdam clutter includes "swimming pool, shipping container" (Table VI) — [PhraseSAM](https://arxiv.org/abs/2611.36989) [full]
  - ProC-SAM3 and CPR-SAM3 ship hand-written per-dataset prompt banks — [ProC-SAM3](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/configs/cls_potsdam_exp.txt); [CPR-SAM3](https://github.com/Libai247/CPR-SAM3) [code]
- *Labelled support.* ConceptBank builds from "target support set (training split)" with ground-truth masks: LoveDA 2,522 images, Potsdam 3,456, Vaihingen 344 (Table 9) — [ConceptBank](https://arxiv.org/abs/2602.06333) [full]
- *Image size and GSD.*
  - All resize to 1008 px (SegEarth-OV3 Sec. 4.1, CoCo-SAM3 Sec. 5.1, PhraseSAM Sec. IV-B, ProC-SAM3 Sec. III-A).
  - SegEarth-OV3 uses 512/512 sliding windows on OpenEarthMap (per PhraseSAM).
  - None uses ground sampling distance as an input — [SegEarth-OV3](https://arxiv.org/abs/2512.08730); [PhraseSAM](https://arxiv.org/abs/2611.36989)
- *Catch-all class.* Handled by:
  - a threshold (SegEarth-OV3, ProC-SAM3, ROSE-SAM3, CoCo-SAM3, GFMR);
  - a background phrase set (PhraseSAM; the ProC-SAM3 and CPR-SAM3 prompt files);
  - a null signature (ActiveSAM). — sources above

### Inferences
- "GT-free" (ProC-SAM3) and "training-free" (all) are true only of gradients and masks. The per-dataset decision rule and the per-dataset word list carry target knowledge in every RS method. A method that fixes the decision rule and the vocabulary *across* RS datasets, as ActiveSAM does for natural images, does not exist for RS. ActiveSAM's own design, with COCO calibration, loses 15-17 points on Potsdam and Vaihingen in others' reproductions.
- The project has closed label-free per-dataset threshold estimation (threshold law; Idea 1; Stage 0). A new method that "removes the hand-set threshold" is predicted to fail unless it changes what the threshold acts on.

### Gaps
- No paper reports how its per-dataset thresholds were chosen (on which split, with which labels), or what they are worth.

## Q2. Where do they fail by their own tables and ablations?

### Takeaway
The weak spots are the same across papers:
- the catch-all or residual class (Potsdam clutter 22.4, LoveDA background 45.7);
- ambiguous land-cover classes (LoveDA barren 34.3, forest 37.1; OEM bareland 0.3);
- confusable vegetation and roof/facade pairs;
- small or rare iSAID objects (baseball diamond 0.0, basketball court 3.1);
- low-resolution or continuous satellite scenes (GID).

Prompt expansion itself causes collateral losses that the methods then patch.

### Cited Findings
- *PhraseSAM Table III (final per-class IoU).*
  - LoveDA: background 45.7, barren 34.3, forest 37.1, agricultural 48.1.
  - Potsdam: clutter 22.4, tree 50.0, low vegetation 60.7.
  - Vaihingen: clutter 36.9.
  - iSAID: baseball diamond 0.0, basketball court 3.1, helicopter 7.3, bridge 14.3, running track 16.0.
  - OEM: bareland 0.3. — [PhraseSAM](https://arxiv.org/abs/2611.36989) [full]
- *PhraseSAM Table IV.*
  - Foreground expansion lowers VDD background by 10.4 and road by 6.8, and Potsdam tree by 5.4.
  - Directed correction mislabels 3.3 M facade px as roof and 3.8 M low-vegetation px as tree.
  - Potsdam tree pixels assigned to low vegetation fall from 41.7 M to 24.4 M (Sec. IV-H). — [PhraseSAM](https://arxiv.org/abs/2611.36989) [full]
- *SegEarth-OV3.* GID 42.2 < SegEarth-OV 46.3, attributed to GF-2 resolution and "continuous macroscopic land-cover categories (e.g., forest and farmland)". Roads are weakest in the binary tasks (Massachusetts 27.7, SpaceNet 35.6) — [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]
- *ROSE-SAM3.* "Thin structures, small objects, and boundaries between visually similar classes remain challenging". The Vaihingen example shows "increased activation over a rooftop adjacent to the intended road region" — [ROSE-SAM3](https://arxiv.org/abs/2611.28112) [full]
- *ConceptBank.* SAM 3 "shows clear room for improvement on drift-heavy categories and scenes (notably LoveDA and iSAID)". Its own limitation is ambiguous or subjective class definitions — [ConceptBank](https://arxiv.org/abs/2602.06333) [full]
- *ProC-SAM3 Table III.* Open-ended MLLM prompts *lose* 7.3 mean mIoU against class names (OEM 41.0 → 31.3, LoveDA 41.6 → 34.6) — [ProC-SAM3](https://arxiv.org/abs/2606.21863) [full]
- *ActiveSAM.* "Prompt filtering can also omit small or occluded objects". On RS (others' runs) Potsdam 40.6 and Vaihingen 45.1 — [ActiveSAM](https://arxiv.org/abs/2606.16996) [full]; [ProC-SAM3 Table I](https://arxiv.org/abs/2606.21863) [3rd-party table]
- *CoCo-SAM3.* The gain is smaller when a background class exists (+3.9 vs +8.5). A too-strong semantic prior (λ = 0.9) lowers PC59 / ADE / VOC20 — [CoCo-SAM3](https://arxiv.org/abs/2604.19648) [full]
- *SegEarth-OV3 vs oracle.* It is far below a SegFormer-b0 oracle on Potsdam (57.8 vs 74.3) and OEM (42.9 vs 64.4) — [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]

### Inferences
- The failures sit where the legend, not the image, defines the class: clutter / background / barren / bareland, Potsdam low vegetation vs tree, VDD roof vs facade. Every method answers by writing more words, and gets losses on neighbouring classes in exchange (PhraseSAM Table IV; ProC-SAM3 open-ended MLLM).
- Small-object iSAID classes fail for every method that reports them. ROSE-SAM3 reaches the best iSAID (35.1) by prompt selection, not by resolution handling.

### Gaps
- Only PhraseSAM publishes a per-class table. SegEarth-OV3, ProC-SAM3, ROSE-SAM3, ConceptBank, GFMR and CPR-SAM3 report means only in the parts read. Whether their gains come from one or two classes cannot be checked.

## Q3. Do they handle unspecified classes, hierarchical legends, cross-region or cross-sensor transfer, GSD change, multispectral/SAR, or temporal data?

### Takeaway
None handles classes that nobody named. None handles hierarchical or multi-granularity legends. None handles multispectral or SAR input, or GSD as an input. Cross-domain evidence is limited to three items:
- PhraseSAM's separate image pool (−0.5);
- ROSE-SAM3's synthetic corruptions, which explicitly exclude "geographic and sensor shifts";
- ActiveSAM's COCO-calibrated signatures, natural images only.

SegEarth-OV3's change detection is the only temporal use.

### Cited Findings
- *Unspecified classes.* Every method requires the full class list in advance:
  - PhraseSAM's LLM uses "the full class list"; its background phrase set "depends on which categories the dataset treats as foreground".
  - CoCo-SAM3 normalises "over the full candidate set C".
  - ActiveSAM estimates signatures "once per vocabulary".
  - Sources: [PhraseSAM](https://arxiv.org/abs/2611.36989); [CoCo-SAM3](https://arxiv.org/abs/2604.19648); [ActiveSAM](https://arxiv.org/abs/2606.16996) [full]
- *Hierarchy and granularity.*
  - ActiveSAM adds WordNet hypernym tokens to prompts; this is a prompt feature, not a hierarchical output.
  - CoCo-SAM3 forbids hypernyms and hyponyms in synonyms.
  - No paper evaluates merged or split legends — [ActiveSAM](https://arxiv.org/abs/2606.16996); [CoCo-SAM3](https://arxiv.org/abs/2604.19648) [full]
- *Cross-region and cross-split.*
  - PhraseSAM: a training-split pool gives 60.0 vs 60.5 transductive. The authors say training images can be "less representative of the test images" — [PhraseSAM](https://arxiv.org/abs/2611.36989) [full]
  - ROSE-SAM3: "Geographic and sensor shifts are outside this evaluation" — [ROSE-SAM3](https://arxiv.org/abs/2611.28112) [full]
- *Corruptions.* ROSE-SAM3 RS-OVSS-C covers Gaussian noise, motion blur, downsampling (×-then-up), fog, shadow and stripes. Prompt banks selected on clean images still help: +3.1 mean, Vaihingen +5.2 (Table VII) — [ROSE-SAM3](https://arxiv.org/abs/2611.28112) [full]
- *Sensor and resolution.* SegEarth-OV3 alone tests a Chinese satellite (GF-2 GID, GF-7) and finds SAM 3 weaker than CLIP on GF-2 land cover — [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]
- *Geometry.* GFMR is the only method that uses rotation/flip (D4) invariance of overhead imagery. It also needs per-image test-time optimisation — [GFMR](https://arxiv.org/abs/2610.04300) [partial]
- *Temporal and 3D.* SegEarth-OV3 extends to bi-temporal change detection and to STPLS3D 3D via multi-view projection — [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]
- *Multispectral or SAR.* No method uses non-RGB bands. Vaihingen (IR-R-G) is fed as RGB in all of them (inferred from the 3-channel pipelines; no paper discusses it) — [SegEarth-OV3](https://arxiv.org/abs/2512.08730); [GFMR dataset text](https://arxiv.org/abs/2610.04300)

### Inferences
- A method that takes the *legend* (definitions, hierarchy, "everything else") as input, rather than a class-name list, has no competitor among these papers. The project's definition-query result (UAVid D − P_A +4.92) is the only measurement of this lever found. One dataset, 7 scenes.
- Calibrating on source data does not transfer across RS datasets (ActiveSAM's COCO pool on RS, per others' runs). This matches the project's closed cross-dataset results (combiner X1 ⛔, Stage 0 C2 ⛔).

### Gaps
- No paper reports results across GSD levels, a held-out region, or a different sensor of the same legend. Whether any of these methods' prompt banks survive such shifts is unmeasured.

## Q4. What experiments do they not run?

### Takeaway
None reports any of the following:
- variance over seeds, image-pool draws or folds;
- a comparison at equal labels against fine-tuning SAM 3 or a supervised student;
- a cross-dataset transfer of its selected prompts or thresholds;
- a test of what its per-dataset thresholds are worth.

Cost reporting is partial: only frames per second or ms/img, and no LLM or bank cost.

### Cited Findings
- *Variance.*
  - PhraseSAM samples its pool "randomly" but reports one draw.
  - ROSE-SAM3 uses five folds for selection but reports one result.
  - ConceptBank and CoCo-SAM3 report sensitivity sweeps, not repeats.
  - Sources: [PhraseSAM](https://arxiv.org/abs/2611.36989); [ROSE-SAM3](https://arxiv.org/abs/2611.28112); [ConceptBank](https://arxiv.org/abs/2602.06333); [CoCo-SAM3](https://arxiv.org/abs/2604.19648) [full]
- *Equal labels.*
  - ConceptBank uses the full labelled training split and compares only with training-free and full-data-trained methods. It has no few-label arm, although K = 1 already gives a 48.1 RS mean (Table 6).
  - SegEarth-OV3's only supervised reference is a full-data SegFormer-b0 oracle.
  - Sources: [ConceptBank](https://arxiv.org/abs/2602.06333); [SegEarth-OV3](https://arxiv.org/abs/2512.08730) [full]
- *Hyperparameters chosen on evaluated benchmarks.*
  - CoCo-SAM3 λ on five evaluated datasets.
  - PhraseSAM Table V on "six complete evaluation sets".
  - ConceptBank K/J sweeps on the reported benchmarks.
  - RSGPNet A_min = 80 adopted after its sweep.
  - Sources: [CoCo-SAM3](https://arxiv.org/abs/2604.19648); [PhraseSAM](https://arxiv.org/abs/2611.36989); [ConceptBank](https://arxiv.org/abs/2602.06333); [RSGPNet](https://arxiv.org/abs/2606.28410)
- *Cost.*
  - ProC-SAM3: FPS only. Qwen3-VL cost not given.
  - ROSE-SAM3: 4.2 → 2.5 FPS. DAG search cost not found in the parts read.
  - CoCo-SAM3: ms/img and MB.
  - ConceptBank: build minutes and relative FPS.
  - CPR-SAM3: "not measured".
  - GFMR: per-image Adam steps over four views. Cost not found in the parts read.
  - Sources: [ProC-SAM3](https://arxiv.org/abs/2606.21863); [ROSE-SAM3](https://arxiv.org/abs/2611.28112); [CoCo-SAM3](https://arxiv.org/abs/2604.19648); [ConceptBank](https://arxiv.org/abs/2602.06333); [CPR-SAM3](https://github.com/Libai247/CPR-SAM3); [GFMR](https://arxiv.org/abs/2610.04300)
- *Baseline reproduction.* SegEarth-OV3 on LoveDA is 41.6 (ProC-SAM3) vs 47.4 (ROSE-SAM3, ConceptBank, PhraseSAM). UAVid is 54.7 published vs 60.1 without tiling (PhraseSAM) — [ProC-SAM3](https://arxiv.org/abs/2606.21863); [PhraseSAM](https://arxiv.org/abs/2611.36989)

### Inferences
- The project has measured what these papers leave out, for SegEarth-OV3 and CPR-SAM3: equal-calibration survival, label price, fused students, fine-tuned SAM 3. These are measurements, not method gaps; the context file already covers them.

### Gaps
- Whether ROSE-SAM3's DAG search or PhraseSAM's selection costs more GPU time than calibrating thresholds on a few labelled tiles is not reported anywhere.

## Q5. Which limitations are shared, and does any paper already fix one? (cross-paper table)

### Takeaway
Six method-fixable limitations are shared by most papers:
1. a hand-set per-dataset decision rule;
2. a catch-all class decided by threshold or phrase list;
3. class meaning given as names, not legend definitions;
4. no handling of unnamed or hierarchical classes;
5. no GSD, sensor or region adaptation;
6. confusable-pair errors patched post hoc.

Partial fixes exist for 1 (ActiveSAM, natural images only), 2 (PhraseSAM background phrases), 3 (PhraseSAM gives definitions to an LLM) and 6 (CoCo-SAM3, PhraseSAM, ActiveSAM). No paper addresses 4 or 5.

### Cited Findings
Key:
- ✗: has the limitation.
- ~: partial fix.
- ✓: fixes it.
- n/a: not evaluated on RS.
- Read depth per paper: SegEarth-OV3 [full]; ProC-SAM3 [full + code]; CoCo-SAM3 [full]; ConceptBank [full]; PhraseSAM [full]; ActiveSAM [full]; CPR-SAM3 [code]; ROSE-SAM3 [full]; GFMR [partial]; RSGPNet [partial].

| limitation (method-fixable) | SegEarth-OV3 | ProC-SAM3 | CoCo-SAM3 | ConceptBank | PhraseSAM | ActiveSAM | CPR-SAM3 | ROSE-SAM3 | GFMR | RSGPNet | any fix? |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 per-dataset decision rule (threshold / output family) set by hand | ✗ (Sec. 4.1) | ✗ (configs) | ~ (one λ; bg rejection value unstated) | ✗ (label-fitted per-class bg thresholds, project note) | ✗ ("tune the background floor for each dataset") | ✓ global config, COCO pool (natural only) | ✗ (output family per benchmark) | ✗ ("dataset-specific decision thresholds") | ✗ (inherits SegEarth-OV3) | ✗ (inherits / sweeps) | only ActiveSAM, and it is weak on RS in others' runs (Potsdam 40.6) |
| L2 catch-all class by threshold or ad hoc phrase list | ✗ threshold | ✗ hand list | ✗ rejection | ✗ | ~ LLM background phrase set from definitions; clutter still 22.4 | ~ null signature | ✗ hand list | ✗ threshold | ✗ | ✗ | none models "everything else" in the legend |
| L3 class meaning = names / synonyms, legend definitions unused | ✗ rewritten names | ✗ hand-written exp files | ✗ synonyms only (no boundary change allowed) | ~ label-scored phrases | ~ definitions given to the LLM | ✗ names + hypernyms | ✗ hand banks | ✗ native anchors + descriptions | ✗ | ✗ | PhraseSAM only, not ablated |
| L4 unnamed classes, hierarchy, merged/split legends | ✗ | ✗ | ✗ | ✗ | ✗ | ~ hypernym tokens as features | ✗ | ✗ | ✗ | ✗ | none |
| L5 GSD / sensor / region shift (incl. multispectral, SAR) | ✗ (GID failure; 1008 px resize) | ✗ | n/a | ✗ | ~ separate pool only | n/a | ✗ | ~ synthetic corruptions; "geographic and sensor shifts are outside" | ~ D4 views + TTA | ✗ | none for GSD or sensor |
| L6 confusable-class competition | ✗ argmax of independent queries | ✗ max over prompts | ✓ cross-class normalisation (natural) | ✗ | ✓ directed correction (one per pixel; mislabels millions of px) | ✓ exclusive concept decoding (natural) | ~ reconciliation via prototypes | ~ cross-class protection in selection | ✗ | ~ consistency check | partial, three methods |
| L7 small / thin objects | ~ instance head | ~ peak-preserving max | n/a | ✗ | ✗ (iSAID 0.0-16.0 classes) | ✗ (pruning "can omit small objects") | ? | ✗ (stated) | ? | ~ box re-prompting | none convincingly |
| L8 a prompt or bank must be rebuilt per dataset | — | ✗ per dataset | ✗ per dataset | ✗ per dataset | ✗ per dataset | ✓ per vocabulary | ✗ | ✗ per dataset | — | — | ActiveSAM only |

Sources for each cell are the per-paper findings in Q0-Q3 above:
- [SegEarth-OV3](https://arxiv.org/abs/2512.08730)
- [ProC-SAM3](https://arxiv.org/abs/2606.21863) and [ProC-SAM3 code](https://github.com/YanghuiSong/ProC-SAM3)
- [CoCo-SAM3](https://arxiv.org/abs/2604.19648)
- [ConceptBank](https://arxiv.org/abs/2602.06333)
- [PhraseSAM](https://arxiv.org/abs/2611.36989)
- [ActiveSAM](https://arxiv.org/abs/2606.16996)
- [CPR-SAM3 code](https://github.com/Libai247/CPR-SAM3)
- [ROSE-SAM3](https://arxiv.org/abs/2611.28112)
- [GFMR](https://arxiv.org/abs/2610.04300)
- [RSGPNet](https://arxiv.org/abs/2606.28410)

### Inferences
- **The two gaps no paper touches are L4 (unnamed classes, hierarchical or merged legends) and L5 for GSD and sensor.** Of the two, L4 is the one a frozen-SAM 3 method can address.
  - The project's legend-swap S1/S2 ✅ and definition queries (UAVid +4.92) already show that specification is a lever.
  - No closed project result predicts that a definition-driven method fails.
- **L2 + L3 together point to one method gap.** Remote-sensing benchmarks define residual classes by exclusion: clutter, background, low vegetation vs tree. Every method encodes the exclusion by hand (thresholds, phrase lists, "road" for impervious surface). A method that derives residual-class behaviour from the written legend has no competitor. PhraseSAM is the closest, and it does not ablate the role of its definitions.
- **L1 is not a promising method target for this project.** Label-free threshold estimation is closed here: the threshold law, Idea 1 ⛔ and Stage 0 ⛔ predict failure. ActiveSAM's global configuration loses heavily on RS in others' reproductions.
- **L6 has three partial fixes already** (CoCo-SAM3, PhraseSAM, ActiveSAM). A new method there must beat PhraseSAM's directed correction (Potsdam tree 32.2 → 50.0). The project's per-class scale result (unseen-class gains are argmax competition) overlaps it.
- **The prompt-selection line is crowded.** ProC-SAM3, ROSE-SAM3, PhraseSAM, ConceptBank and CoCo-SAM3 all select or fuse descriptions. A new method that is "better prompt selection" would be incremental. The project's own vocabulary result ("no rule picks it") predicts trouble for any rule that claims to generalise.

### Gaps
- No full text of GLoP-SAM3 was available, so its cells are missing. It is a TGRS 2026 paper that could fix L1 or L6 ("reliability gating").
- Whether PhraseSAM's definitions are the benchmark's written definitions could not be confirmed (see Q0 Gaps). That decides whether L3 is already partly taken.
- This table covers papers found by two searches and citation chasing from ROSE-SAM3 and PhraseSAM. Other 2026 SAM 3 RS OVSS papers in journals without arXiv copies may exist.
