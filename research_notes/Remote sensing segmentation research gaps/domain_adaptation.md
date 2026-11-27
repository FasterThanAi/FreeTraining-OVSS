# Domain adaptation and domain generalisation for remote-sensing semantic segmentation (2023-2026): recurring gaps

Read status of sources (so the writer can weight them):
- **Full text read locally (pdftotext, verbatim tables):** LoveDA (arXiv 2110.08733, NeurIPS 2021 D&B); Liu et al., Remote Sens. 18:480 (2026), SSDA/CDCSSP.
- **Full HTML read through a fetch model (summaries; table numbers transcribed by the fetcher):** CrossEarth (arXiv 2410.22629v3, whole text in two passes); SiamSeg (arXiv 2410.13471v2, first ~100k of 122k characters); ST-DASegNet (arXiv 2301.05526 via ar5iv, first ~100k of 129k characters); DGLE (arXiv 2509.18502v1); Lyu et al. SAM-prompted UDA (arXiv 2411.05878v2); FLAIR #1 (arXiv 2211.12979v5); Ericsson et al., "Better Practices for Domain Adaptation" (AutoML-Conf 2023, PMLR 224).
- **Abstract only:** OpenEarthMap (arXiv 2210.10732; full PDF too large / CVF returned 403, so its UDA table was NOT read).
- **Search snippets only (not cited for numbers):** DDF (2403.02784), decomposition-based UDA (2404.04531), prototype SFDA (2509.16942), ASCoR (2611.03382), Niloy et al. TTA (2401.02113).
- Venue note: the arXiv page of CrossEarth lists no venue (v3, 23 Sep 2025). The project's notes record it as TPAMI 48(5), 2026; I did not verify that from a publisher page in this session.

---

## 1. Model selection: do UDA/DG papers pick checkpoints or hyperparameters with target labels, and is it disclosed?

### Takeaway
None of the seven RS adaptation papers read here states how checkpoints or hyperparameters were selected, and none reports a target-label-free validator; several show hyperparameter sweeps whose scores are the reported target-evaluation numbers, and the LoveDA UDA protocol supplies a *labelled* target validation set. General UDA work shows that this choice alone is worth several points.

### Cited Findings
- LoveDA's UDA protocol defines, per direction, a source training set, a **target validation set with labels** (Urban→Rural: Liuhe, Huangpi; Rural→Urban: Yuhuatai, Jintan) and a target test set (Jiangning/Xinbei/Liyang; Jiangye/Wuchang/Wujin). The paper does not say how the validation set was used to select UDA checkpoints; UDA runs are a fixed 10k iterations. — [LoveDA, Wang et al. 2021](https://arxiv.org/abs/2110.08733)
- LoveDA changed one method's schedule for one direction "considering the training stability": IAST used 8k (not 4k) source-only initialisation steps in Urban→Rural only; no selection rule is given. — [LoveDA §A.4](https://arxiv.org/abs/2110.08733)
- CrossEarth gives 30K iterations, batch 1, AdamW, lr 1e-4; comparison models "follow their original settings"; no statement of checkpoint selection, and LoveDA results are reported on the "official validation sets" (the labelled split). — [CrossEarth arXiv 2410.22629v3](https://arxiv.org/html/2410.22629v3)
- SiamSeg: no statement on checkpoint selection; the paper's "τ in Equation 2 is set to 0.999" is inconsistent with its own equations, and loss weights β, γ are never given values. LoveDA Rural→Urban is evaluated on the Urban **val** split (677 images). — [SiamSeg arXiv 2410.13471v2](https://arxiv.org/html/2410.13471v2)
- ST-DASegNet: λ = 0.25 and β = 0.005 are given without a tuning procedure; no checkpoint-selection statement; the GitHub README describes no evaluation interval or best-checkpoint rule (it says only that LoveDA test results were submitted to the server, and "we also provide the evaluation results on validation dataset"). — [ST-DASegNet arXiv 2301.05526](https://ar5iv.labs.arxiv.org/html/2301.05526); [GitHub README](https://github.com/cv516Buaa/ST-DASegNet)
- DGLE (source-free, Neurocomputing 2025) reports sweeps of its iteration count (48.07 at 1 → 52.85 at 4 → 52.88 at 6), confidence percentile (20/40/60/80% → 50.72/51.92/**52.85**/51.46) and diffusion steps, and picks the value giving the reported headline 52.85 on Vaihingen→Potsdam; no held-out validation split is described. — [DGLE arXiv 2509.18502](https://arxiv.org/html/2509.18502v1)
- Lyu et al. (SAM-prompted UDA, ISPRS J. per arXiv listing): no statement on whether target labels were used for selection. — [arXiv 2411.05878v2](https://arxiv.org/html/2411.05878)
- Liu et al. 2026 (SSDA, Remote Sens.): training of their SSL stage "continues until the best validation performance begins to decline across cycles, which signals the optimal stopping point", and the "validation set" (Vaihingen 249 / Potsdam 1694 patches) is the same set on which all tables are reported. — [Remote Sens. 18:480](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- General UDA (anchor): Ericsson et al. cite Musgrave et al. (ECCV 2020) that "most published code did not use consistent or fair model selection criteria" and most results could not be replicated under fair criteria. In their own study, oracle (target-label) selection averaged 69.87% vs 65.55% for source-accuracy validation and 66.26% for the best realistic validator (V-measure); some validators fall below source-only; for SFDA/TTA, many validators pick adapted models worse than source-only. They recommend never tuning on target test labels and splitting a disjoint target validation set. — [Ericsson, Li, Hospedales 2023](https://ar5iv.labs.arxiv.org/html/2309.03879); [PMLR page](https://proceedings.mlr.press/v224/ericsson23a.html)

### Inferences
- In RS UDA the default is silence: model selection is undisclosed in every paper read, so oracle (target-label) selection cannot be ruled out; a 3-4 point oracle-vs-realistic gap (Ericsson et al., classification) is of the same size as the margins RS papers claim over the previous best (+0.6 to +3.8 for ST-DASegNet, +0.7 to +2.5 for Lyu et al., +2.2 to +2.5 for DGLE).
- LoveDA's labelled target validation split means "UDA" on LoveDA is, in practice, UDA plus a labelled target validation set unless a paper says otherwise; papers that report on that same val split (SiamSeg, DGLE, CrossEarth) cannot have both selected on it and evaluated on it fairly — they do not say which.
- DGLE's and Liu et al.'s procedures are concrete instances of selection on the reported evaluation set (DGLE: inferred from the sweep tables; Liu et al.: stated).

### Gaps
- I did not inspect config files (e.g. ST-DASegNet `evaluation=dict(interval=..., save_best=...)`) of any RS UDA repo; whether code saves the best target-val checkpoint is unverified.
- No RS-specific study measuring oracle vs realistic validators for segmentation UDA was found.
- The remaining ~20-25% of SiamSeg and ST-DASegNet HTML (appendix/references region) was not read.

---

## 2. How are domains defined, and are label definitions consistent across domains and papers?

### Takeaway
Domains mix four different shifts (geography, rural/urban, band order IRRG vs RGB, platform), and the "same" benchmark is scored with different class sets (Potsdam/Vaihingen with or without clutter; LoveDA test server vs val split; OpenEarthMap remapped to LoveDA classes), so numbers across papers are frequently not comparable.

### Cited Findings
- LoveDA defines domains by China's "Urban and Rural Division Code" (9 urban, 9 rural districts; 0.3 m, same sensor). The authors say the rural/urban images have similar spectral statistics, which they use to explain why TransNorm (adaptive normalisation) is worst; the main shift is class distribution (rural: few artificial objects; urban: buildings/roads). — [LoveDA](https://arxiv.org/abs/2110.08733)
- CrossEarth's 32 settings span "Unseen Region", "Unseen Spectral Band" (Potsdam RGB vs IRRG), region + band, region + platform (WHU aerial ↔ satellite), and region + climate (CASID). OpenEarthMap labels are "mapped" to LoveDA's 7 classes (rangeland and developed space → background; bareland → barren); CASID background/clutter is "often over 85%" of pixels; clutter is called a hard class that disturbs P(r)2V. — [CrossEarth v3](https://arxiv.org/html/2410.22629v3)
- Clutter handling differs: SiamSeg includes clutter in mIoU; ST-DASegNet includes it (its SegFormer variant scores 0.18 IoU on clutter in Vaihingen→Potsdam IRRG); Lyu et al. report their components "consistently struggle with the 'Clutter' category"; Liu et al. 2026 exclude clutter "in both training and evaluation" (5-class mIoU). — [SiamSeg](https://arxiv.org/html/2410.13471v2); [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526); [Lyu et al.](https://arxiv.org/html/2411.05878); [Liu et al. 2026](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- LoveDA evaluation split differs: LoveDA's benchmark and ST-DASegNet report the test set via the online server; SiamSeg and DGLE evaluate on 677 Urban val images; CrossEarth on the "official validation sets". — [LoveDA](https://arxiv.org/abs/2110.08733); [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526); [SiamSeg](https://arxiv.org/html/2410.13471v2); [DGLE](https://arxiv.org/html/2509.18502v1); [CrossEarth](https://arxiv.org/html/2410.22629v3)
- Patch counts for the same Potsdam/Vaihingen task differ between papers (SiamSeg: Potsdam 2,904/1,694 train/test, Vaihingen 1,296/440; DGLE: 256 source, 2,592 target-train, 864 target-eval patches for Vaihingen→Potsdam; Liu et al.: Vaihingen 210 train / 249 val). SiamSeg's own LoveDA counts conflict between its §IV-A and §IV-D1. — [SiamSeg](https://arxiv.org/html/2410.13471v2); [DGLE](https://arxiv.org/html/2509.18502v1); [Liu et al.](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- Baseline tables are inconsistent: SiamSeg lists CIA-UDA (55.21) as best prior on Potsdam IRRG→Vaihingen IRRG and DCA (46.36) on LoveDA Rural→Urban, while ST-DASegNet (arXiv Jan 2023) had already reported 64.33 and 50.28 on those tasks (SiamSeg: 65.55 and 51.72). — [SiamSeg](https://arxiv.org/html/2410.13471v2); [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526)
- FLAIR #1 defines domains as French départements: 50 domains, 40 train (8 held for validation) and 10 unseen test domains; it reduces 18 classes + "other" to 13, and excludes "other" from mIoU as "ill-defined and equivalent to void" (mIoU over 12). — [FLAIR #1](https://arxiv.org/html/2211.12979v5)
- OpenEarthMap: 5,000 aerial and satellite images, 97 regions, 44 countries, 6 continents, 8 classes at 0.25-0.5 m, with a UDA benchmark (abstract only; settings not read). — [OpenEarthMap abstract](https://arxiv.org/abs/2210.10732)

### Inferences
- "Potsdam→Vaihingen" mIoU is not one quantity: 5-class vs 6-class (clutter), RGB vs IRRG source, and different patching all change it, and baseline tables reuse numbers across these. SiamSeg's "nearly 20%" headline is against its own source-only, and its margin over the strongest earlier method (ST-DASegNet) is ~1.2-1.4 points, not the ~10 its table implies (if ST-DASegNet is indeed absent from its table, as the fetch summary indicates).
- Catch-all classes (clutter, LoveDA background, FLAIR "other", OEM rangeland/developed → background) are where definitions disagree most, and the papers treat them inconsistently (dropped, kept, or remapped).

### Gaps
- OpenEarthMap's continent/region UDA split and numbers were not read (PDF > 10 MB via fetch; CVF 403).
- No paper read audits per-class label-definition mismatch between Potsdam and Vaihingen (e.g. what "low vegetation" or "clutter" covers in each).

---

## 3. Do papers compare UDA against simply labelling a few target images?

### Takeaway
Almost never in UDA papers; the one 2026 paper read that does the comparison finds 10 labelled target patches beat the best UDA method by 5-19 points on Potsdam↔Vaihingen, and with 10 target labels the source domain adds only 0.12 in one direction.

### Cited Findings
- Liu et al. 2026 (Remote Sens. 18:480), target limited to **10 annotated patches**: Pot2Vai — UDA baseline 44.26, SSDA baseline (same + 10 target labels) 61.16 (+16.90), best UDA method FLDA-Net 55.97 (5.19 below the 10-label baseline), CLAN 44.67, their CDCSSP-3 72.72, fully supervised on 210 target images 69.73 (73.55 with their pretraining). — [Remote Sens. 18:480, Table 17](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- Vai2Pot: UDA baseline 32.31, SSDA baseline 66.41 (+34.1), FLDA-Net 47.76, CLAN 33.47; their SSL with 10 target labels and **no source data** (CSSP) 75.51 vs SSDA CDCSSP-3 75.63 (+0.12); supervised on 2,904 target patches 80.06. Authors: "SSDA approaches with few-shot supervision present a more practical alternative to complex UDA methods." Caveat: UDA/SSDA competitors use DeepLabV3+ ResNet-50 while baselines/theirs use SwinV2-B; clutter excluded; selection on the reported set (Q1). — [Remote Sens. 18:480, Table 18](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- Liu et al. state SSDA for RS segmentation "remains significantly underexplored compared to UDA", attributed to field focus and "a lack of standardized benchmarks for the SSDA setting". — [same](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- LoveDA reports an Oracle (target-supervised on 4 target districts: 46.79 R→U, 45.67 U→R) but no few-label point. — [LoveDA Table 6](https://arxiv.org/abs/2110.08733)
- CrossEarth: "DG methods can be flexibly applied to out-of-domain RS scenarios without requiring additional training data"; no comparison with fine-tuning on target labels. — [CrossEarth v3](https://arxiv.org/html/2410.22629v3)
- SiamSeg, DGLE, ST-DASegNet, Lyu et al. report no target-supervised oracle and no few-label arm. — [SiamSeg](https://arxiv.org/html/2410.13471v2); [DGLE](https://arxiv.org/html/2509.18502v1); [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526); [Lyu et al.](https://arxiv.org/html/2411.05878)

### Inferences
- The "price in target labels" of a UDA method is unreported in the literature read; the one measurement found puts several published UDA methods below the value of 10 labelled target patches. This is the same gap as the "label price" of open-vocabulary method steps.
- Without oracle and few-label rows, a reader cannot tell how much of the source→target gap a UDA method closes.

### Gaps
- No paper on LoveDA rural↔urban with a few-label target arm was found.
- Labelling cost is counted in patches, not annotation time, in the one paper found.

---

## 4. Statistical reporting, seed variance, instability of adversarial / self-training

### Takeaway
Every UDA/SFDA paper read reports single runs without seeds or intervals, while claimed margins are often 0.2-2.5 points; instability is acknowledged only indirectly (per-direction schedule changes, methods below source-only).

### Cited Findings
- LoveDA: one number per method; IAST's schedule changed for one direction for "training stability". Several UDA methods fall below source-only: R→U TransNorm 27.73 vs 31.27; U→R DDC 31.36, FADA 28.65, CLAN 30.39, TransNorm 24.62 vs 31.74. "In Urban → Rural experiments, all UDA methods show negative transfer effects for the road class." — [LoveDA Table 6](https://arxiv.org/abs/2110.08733)
- ST-DASegNet: "No random seeds, repeated runs, or standard deviations are reported"; it motivates EMA self-training as a way to stabilise adversarial optimisation. — [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526)
- DGLE and Lyu et al.: single runs, no variance. — [DGLE](https://arxiv.org/html/2509.18502v1); [Lyu et al.](https://arxiv.org/html/2411.05878)
- CrossEarth: no seeds or variance; several claimed wins are small (R2U +0.2, P(i)2Res +0.1, V2P(i) +0.6 over Rein). — [CrossEarth v3](https://arxiv.org/html/2410.22629v3)
- Counter-example (not UDA): FLAIR #1 reports mean ± sd over 5 runs (baseline 0.5443 ± 0.0014; best 0.5570 ± 0.0027; augmentation alone 0.5335 ± 0.0038). — [FLAIR #1](https://arxiv.org/html/2211.12979v5)
- Ericsson et al.: algorithms such as MCD and ATDOC are "highly sensitive to the validator used"; tuning sensitivity should be a selection factor. — [Ericsson et al.](https://ar5iv.labs.arxiv.org/html/2309.03879)

### Inferences
- With single runs and undisclosed selection, sub-point DG/UDA margins (CrossEarth R2U +0.2; P(i)2Res +0.1) are not distinguishable from noise. None of the papers uses a scene/tile-level interval, although LoveDA/Potsdam are few-scene datasets.

### Gaps
- No RS segmentation paper read measures seed variance of adversarial or self-training UDA directly.

---

## 5. Real cross-region generalisation: reported drops, and do methods close them?

### Takeaway
Source-only drops are large (LoveDA ~15 points to oracle; Potsdam↔Vaihingen ~15-40 points to a target-supervised model); UDA closes roughly half to two-thirds of LoveDA's gap at best, DG foundation models add little on LoveDA, and cross-climate / low-to-high-resolution shifts remain open by the authors' own account.

### Cited Findings
- LoveDA (DeepLabV2-R50): R→U source-only 31.27, best UDA CBST 41.32, oracle 46.79; U→R source-only 31.74, best IAST 38.44, oracle 45.67. — [LoveDA Table 6](https://arxiv.org/abs/2110.08733)
- Later LoveDA numbers (different backbones, splits): ST-DASegNet 50.28 (R→U) / 50.08 (U→R); SiamSeg 51.72 (R→U, val); DGLE source-free 46.18 vs source-only 33.86 (R→U, val); CrossEarth DG 57.9 R2U / 46.6 U2R vs Rein 57.7 / 45.6. — [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526); [SiamSeg](https://arxiv.org/html/2410.13471v2); [DGLE](https://arxiv.org/html/2509.18502v1); [CrossEarth](https://arxiv.org/html/2410.22629v3)
- Potsdam↔Vaihingen: SiamSeg source-only (SegFormer) 46.11 → 65.55 (IRRG→IRRG), 36.95 → 55.04 (RGB→IRRG); Lyu et al. (frozen SAM-B + SegFormer-b5 prompts) 66.86 / 61.21 / 56.61 / 57.60 on the four tasks, +0.74 to +2.53 over ST-DASegNet; Liu et al.: target-supervised 69.73-80.06 vs UDA baselines 44.26 / 32.31. — [SiamSeg](https://arxiv.org/html/2410.13471v2); [Lyu et al.](https://arxiv.org/html/2411.05878); [Liu et al.](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)
- CrossEarth DG: largest gains on platform shift (A2S +13.5, A2S-I +9.1 over Rein) and band shift (P(i)2P(r) +6.8, P(r)2V +5.8); losses on S2A (−2.3), D2M road vs MTP (50.5 vs 54.3), CASID Tem2Sub (−2.0), Tem2Tms (−1.1); SOTA on 26 of 32 settings. — [CrossEarth v3](https://arxiv.org/html/2410.22629v3)
- SFDA on Rural→Urban: DGLE acknowledges a "substantial gap" between itself and UDA methods. — [DGLE](https://arxiv.org/html/2509.18502v1)

### Inferences
- On the rural/urban split, gains from DG backbones over a strong frozen-foundation baseline (Rein) are ~0.2-1.0 points, while the label-distribution shift (LoveDA's own diagnosis) is not addressed by style/feature alignment.
- Cross-continent DG evidence in the read material is limited to CrossEarth's U2OEM (49.2 vs Rein 45.9) through a class remapping.

### Gaps
- OpenEarthMap's cross-continent UDA drops and FLAIR #2 domain results were not read.
- No per-region (per-département) FLAIR #1 breakdown is reported in the paper.

---

## 6. Limitations stated by the papers (and SAM-based adaptation)

### Takeaway
Stated limitations focus on compute and data access, not on evaluation protocol; no paper read states model selection, single-run reporting or label-definition mismatch as a limitation.

### Cited Findings
- SiamSeg: "its primary limitation lies in its reliance on joint training with labeled source domain data", one model per task, costly retraining; future work: source-free DA. — [SiamSeg](https://arxiv.org/html/2410.13471v2)
- CrossEarth (App. D): "the first step ... rather than a comprehensive solution"; "may not achieve optimal performance in certain cases"; D2M loss attributed to DINOv2 lacking RS pretraining; S2A: "erroneous elimination of small buildings"; low-to-high resolution generalisation and cross-climate named as open. — [CrossEarth v3](https://arxiv.org/html/2410.22629v3)
- LoveDA: RS UDA "has been limited by the insufficient shared categories and the inconsistent class distributions"; "more tailored UDA methods are worth exploring". — [LoveDA](https://arxiv.org/abs/2110.08733)
- DGLE: no limitations section; diffusion inference 85 ms vs 29 ms per image. — [DGLE](https://arxiv.org/html/2509.18502v1)
- SAM-based UDA (Lyu et al.): SAM-B frozen, used for features and class-agnostic masks guided by a trained SegFormer-b5 "prompted segmentor"; struggles with clutter; SAM compute cost not discussed; LoveDA not evaluated. — [arXiv 2411.05878](https://arxiv.org/html/2411.05878)
- Liu et al. 2026: UDA "assumes no target domain labels—an extreme setting that limits performance". — [Remote Sens. 18:480](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)

### Inferences
- Recurring, unstated limitations across the set: undisclosed selection; single runs; no oracle or few-label row; inconsistent class sets and splits; baseline tables that omit strong prior results. These are the same failure types the project's audit paper prices (calibration-label price, scene-level intervals).
- SAM-based RS adaptation read here is closed-set UDA with SAM as a frozen feature/mask source; no open-vocabulary SAM 3 adaptation across RS domains was found in this pass.

### Gaps
- Source-free / test-time adaptation papers from 2024 on LoveDA+Potsdam were not found in one search (DGLE and the prototype SFDA paper are 2025; Niloy et al. 2401.02113 not read).
- ASCoR (arXiv 2611.03382, RS DG, Nov 2026) and DDF / decomposition-based UDA (2024) were seen as search results only.
