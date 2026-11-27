# Unreported choices outweigh the gains papers claim

**Across the five sub-fields read (supervised architectures, foundation models, open-vocabulary and training-free methods, domain adaptation and generalisation, label-efficient methods), the shared problem is not a missing model. It is that the papers do not report the choices that decide their numbers.** Four gaps appear in all five sub-fields or nearly all of them, with full-text or code evidence. First, results come from a single run or a single label draw, with no interval at the right statistical unit, while the claimed margins are usually 0.2 to 2.5 mIoU. Second, protocols differ so much that tables compare different quantities: test split, catch-all class, test-time augmentation, input crop, decoder, vocabulary. Third, labels enter through doors no paper counts: checkpoints picked on the test set, per-dataset thresholds, validation sets twenty times the stated budget. Fourth, simple baselines at the same labels are missing, and budgets are counted in units that cannot be compared. Two further gaps are narrower but matter for this project. Evaluation is spatially in-distribution, and the class definitions (the legend) are never measured as an error source. The literature already prescribes remedies for some of this: spatial cross-validation, probability sampling, seeds and bootstrap in benchmarks, model-selection rules. What it lacks is **a single unit that prices every hidden choice against the method steps papers publish**, and **a controlled test of whether class definitions, rather than recognition, limit open-vocabulary segmentation**. The project already has both instruments (the price list in labelled tiles and the queued legend-swap test). The actionable fix is to apply the price list to the protocol choices the literature leaves unreported, run the legend-swap test as pre-registered, and publish both as one evaluation card. This is mostly CPU work on cached scores; the legend-swap needs about 30 to 40 GPU-minutes.

**A caveat on the sample.** The notes read about 50 papers, not a census. Many come from arXiv, MDPI Remote Sensing, Neurocomputing or ISPRS Open rather than the nine venues named in the question. The notes could not confirm venues for several of them (RS3Mamba, CM-UNet, LOGCAN++, Samba, PyramidMamba; CrossEarth's TPAMI listing). "Majority" below means the majority of papers read, per sub-field.

## Six gaps, ranked by how many sub-fields share them

The table ranks the gaps by reach across the five sub-fields, then by the strength of the evidence. "Full text" means the notes read the paper body or its released code. "Abstract" means only an abstract, catalog record or search snippet.

| rank | gap | supervised | foundation | open-vocab | DA/DG | label-efficient | strongest evidence (read depth) |
|---|---|---|---|---|---|---|---|
| 1 | single runs, no interval at the right unit | all 9 read | PANGAEA yes; GEO-Bench and Copernicus-Bench report seeds | all 8 read | all read (FLAIR #1 is the exception) | all but Heo & Park | text and tables (full text) |
| 2 | protocols differ under one benchmark name; copied baselines | yes | yes | yes | yes | yes (units) | GeoSeg code, configs, tables (full text + code) |
| 3 | uncounted label use in selection and tuning | val = test by default | mostly avoided; validation used as test once | per-dataset thresholds | silent; sweeps reported as results | validation sets larger than the budget | released configs (code); stated procedures (full text) |
| 4 | no equal-label simple baseline; budgets in units that cannot be compared | n/a | UNet often wins; budgets as percentages | "training-free" hides labels | no few-label target arm | no same-label supervised or calibration baseline | PANGAEA, Liu et al., MUCA (full text) |
| 5 | in-distribution or spatially leaky splits | yes | yes (cross-region rarely tested) | yes (project measurement) | domains defined, LoveDA val reused | yes (random patch re-splits) | Kattenborn et al. (full text); PANGAEA FBP (full text) |
| 6 | class definitions (legend) unmeasured as an error source | clutter conventions | n/a | vocabulary rewrites | class remapping | n/a | absence across searches; project records (no external measurement) |

A seventh pattern holds in every sub-field: no paper lists any of these as a limitation. Limitations sections, where they exist, discuss compute, architecture or failure cases. Cost reporting is also inconsistent: FLOPs at 256² against 512², time measured without TTA, LLM prompt cost unreported. It is a narrower, three-sub-field gap and is left to the project's existing cost-table rule.

## Uncertainty and comparability fail in every sub-field

**Single runs with sub-point margins are the norm everywhere.** Every supervised architecture paper read reports single numbers, with no seeds, intervals or tests, while claiming margins of 0.4 to 1.8 mIoU on Vaihingen, Potsdam and LoveDA. The text often misstates its own tables. RS3Mamba claims a building-IoU gain of "+0.44%" against +1.05 in Table I, and lists two different mIoUs for itself ([RS3Mamba](https://arxiv.org/html/2404.02457)). CM-UNet claims to beat competitors "by 2.78% to 16.08%" on Vaihingen, but its margin over the best tabled competitor is 1.38 ([CM-UNet](https://arxiv.org/html/2405.10530)).

The same holds in domain generalisation. CrossEarth's wins over Rein include +0.2 (R2U) and +0.1 (P(i)2Res), single runs ([CrossEarth](https://arxiv.org/html/2410.22629v3)). It holds in all eight open-vocabulary papers read, from SegEarth-OV3 to ProC-SAM3 ([SegEarth-OV3](https://arxiv.org/html/2512.08730); [ProC-SAM3](https://arxiv.org/pdf/2606.21863)). In label-efficient work, only one paper averages over independent support draws. Heo & Park report LoveDA 5-shot as **42.9 ± 3.7** ([Heo & Park](https://arxiv.org/html/2607.25563)). That draw spread is larger than ViRefSAM's claimed LoveDA-2i gains of 1.48 and 1.07 ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).

Foundation-model benchmarks are the partial exception. GEO-Bench recommends at least 10 seeds and reports IQM with bootstrap ([GEO-Bench](https://arxiv.org/abs/2306.03831)), and Copernicus-Bench reports 3 runs ([Copernicus-FM](https://arxiv.org/abs/2503.11849)). Yet PANGAEA's central label-efficiency claim rests on single runs of one stratified draw per fraction. UNet's top-2 count falls from 6 to 4 to 2, and CROMA reaches 6 at 10% labels. This is despite the paper's own statement that run-to-run noise is "in the same order of magnitude as the gains achievable by learning rate tuning" ([PANGAEA](https://arxiv.org/abs/2412.04204)). **No paper read reports variance across draws of the labelled subset as distinct from training-seed variance, and none uses a scene- or block-level interval.**

**One benchmark name hides several protocols.**
- *Supervised.* "Vaihingen mIoU" means a 17-, 14- or 4-tile test set (UNetFormer and Samba; LOGCAN++; RS3Mamba and CM-UNet), eroded or full labels, clutter in or out, and TTA on or off ([UNetFormer](https://arxiv.org/abs/2109.08937); [LOGCAN++](https://arxiv.org/html/2406.16502); [CM-UNet](https://arxiv.org/html/2405.10530)). The dominant GeoSeg code computes mIoU and F1 without clutter but OA with it, so two metrics in one row cover different class sets ([GeoSeg train_supervision.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/train_supervision.py)).
- *Foundation models.* Frozen encoders with UPerNet (PANGAEA) and full fine-tuning with a 16-trial search (GEO-Bench-2) are not the same experiment. GEO-Bench-2 reports that this one choice **changes the ranking of more than 20% of model pairs** ([GEO-Bench-2](https://arxiv.org/abs/2511.15658)). TerraMind drops two datasets it "could not reproduce" ([TerraMind](https://arxiv.org/abs/2504.11171)). SkySense mixes copied and rerun competitor numbers ([SkySense](https://arxiv.org/abs/2312.10115)).
- *Open-vocabulary.* Inputs are 448 long side, 448×448 without kept aspect ratio, 1008×1008, or 256² crops. Two independent reproductions of SegEarth-OV3 on LoveDA disagree by about 6 points: ProC-SAM3 gets 41.6, while ConceptBank and this project get 47.4 / 47.38 ([ProC-SAM3](https://arxiv.org/pdf/2606.21863); [ConceptBank](https://arxiv.org/html/2602.06333)). That gap is larger than most claimed improvements.
- *Domain adaptation.* Potsdam↔Vaihingen is scored with and without clutter, and LoveDA on the test server or on the 677-image validation split. SiamSeg's baseline table appears to omit ST-DASegNet's stronger earlier results, so its margin shrinks from about 10 points to about 1.2–1.4. This last reading comes from a fetch summary ([SiamSeg](https://arxiv.org/html/2410.13471v2); [ST-DASegNet](https://ar5iv.labs.arxiv.org/html/2301.05526)).

**The catch-all class is the most common silent variable.** Clutter, LoveDA background, FLAIR's "other" and OpenEarthMap classes remapped to background are dropped, kept or remapped across papers. None of the open-vocabulary papers read reports mIoU both with and without it ([GSNet](https://arxiv.org/html/2412.19492v1); [FLAIR #1](https://arxiv.org/html/2211.12979v5); [CrossEarth](https://arxiv.org/html/2410.22629v3)).

## Labels enter through doors no paper counts

The third and fourth gaps are one problem seen from two sides: target labels are used, but not counted.

**In supervised work, the code base selects checkpoints on the test set.** The test-set selection is visible in code, not in the papers. GeoSeg's Vaihingen config builds its validation dataset with no path argument. The dataset class defaults to `data_root='data/vaihingen/test'`. The single saved checkpoint is chosen by `monitor='val_F1'`, `save_top_k=1` ([GeoSeg config](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/config/vaihingen/unetformer.py); [vaihingen_dataset.py](https://raw.githubusercontent.com/WangLibo1995/GeoSeg/main/geoseg/datasets/vaihingen_dataset.py)). Samba states outright that its test tiles are "the same set of images for validation too" ([Samba](https://arxiv.org/abs/2404.01705)). That GeoSeg-derived papers inherit this default is an inference from the code, not a statement in them.

**In domain adaptation, none of the seven papers read says how checkpoints or hyperparameters were chosen.** DGLE reports sweeps whose best value is its headline 52.85 on Vaihingen→Potsdam ([DGLE](https://arxiv.org/html/2509.18502v1)). Liu et al. stop training at the best score on the same set they report ([Liu et al. 2026](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)). LoveDA's UDA protocol itself supplies a labelled target validation set ([LoveDA](https://arxiv.org/abs/2110.08733)). The general UDA study by Ericsson et al. prices this choice: oracle selection averaged **69.87%** against 65.55% for source-accuracy selection and 66.26% for the best realistic validator ([Ericsson et al.](https://ar5iv.labs.arxiv.org/html/2309.03879)). The 3–4 point gap is classification, not RS segmentation, but it matches the margins RS UDA papers claim.

**In open-vocabulary work, "training-free" means "no gradient", not "no target labels".** Every code-released RS method inspected sets its background threshold per dataset. SegEarth-OV3's released configs give LoveDA 0.5, Potsdam 0.1, Vaihingen 0.1 and UAVid 0.3. SegEarth-OV's give values from 0.0 to 0.8, and ConInfer's give LoveDA 0.8 ([SegEarth-OV-3 configs](https://github.com/earth-insights/SegEarth-OV-3/tree/87e5cc1/configs); [SegEarth-OV configs](https://github.com/likyoo/SegEarth-OV/tree/3e22a96/configs); [ConInfer configs](https://github.com/Dog-Yang/ConInfer/tree/ebaddcc/configs_ConInfer)). Only SegEarth-OV3 mentions this in the text: thresholds "slightly adjusted for each dataset to achieve roughly optimal performance", with no split or values given ([SegEarth-OV3](https://arxiv.org/html/2512.08730)). Class names are also rewritten per dataset, for example LoveDA `barren,bareland,soil` ([cls_loveda.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_loveda.txt)). ProC-SAM3's own ablation shows that the prompt construction alone moves mIoU by 12 points (51.4 / 44.1 / 56.1), measured on the benchmarks it reports ([ProC-SAM3](https://arxiv.org/pdf/2606.21863)).

**In label-efficient work, the hidden labels are larger than the stated budget.** At a 1% label ratio, MUCA's and RS-MTDF's 6:2:2 splits imply a labelled validation set about 20 times the labelled training set, and neither says how it was used ([MUCA](https://arxiv.org/html/2501.10736v3); [RS-MTDF](https://arxiv.org/html/2506.08772v2)). Blushtein-Livnon et al. size their validation set to match the training set and choose prompts on 50 further annotated pairs ([Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)). PointSAM and the edge-guided active-learning paper report their hyperparameter sweeps on their test sets ([PointSAM](https://arxiv.org/html/2409.13401v1); [Edge-guided AL](https://arxiv.org/html/2405.18078v1)).

**The other side of the gap is missing equal-label baselines and budgets that cannot be compared.** Budgets are counted as shots per class, percent of images, "percent of data" with no unit, objects, or points per instance. None of the papers read measures annotation time. ViRefSAM compares points, scribbles, boxes and masks at equal count and still calls scribbles "a favorable trade-off" in cost ([ViRefSAM](https://arxiv.org/html/2507.02294v1)). Two strong competitors are missing almost everywhere: a supervised network on the same few labels (only MUCA reports one) and post-hoc calibration of the same foundation model. No paper read includes the second.

Where the comparison is made, it is damaging:
- *Liu et al.* With **10 labelled target patches**, a simple semi-supervised baseline beats the best published UDA method by 5.19 points (Potsdam→Vaihingen) and 18.65 points (Vaihingen→Potsdam). With those 10 labels, the source domain adds only 0.12 ([Liu et al. 2026](https://mdpi-res.com/d_attachment/remotesensing/remotesensing-18-00480/article_deploy/remotesensing-18-00480.pdf)). One caveat: Liu et al. selected on their reported set.
- *PANGAEA.* A UNet trained from scratch beats most foundation models at full labels ([PANGAEA](https://arxiv.org/abs/2412.04204)). Two independent audits agree, but the notes saw only their abstracts ([Xu et al.](https://arxiv.org/abs/2411.02796); [Pant 2026](https://arxiv.org/abs/2611.00054)).
- *Heo & Park.* Few-shot adaptation of SegEarth-OV3 on LoveDA scores **below zero-shot** at 5 shots, 42.9 against 47.4 ([Heo & Park](https://arxiv.org/html/2607.25563)).

## Leaky splits and unmeasured class definitions limit what any score means

**Most benchmark scores are interpolation scores.**
- *Supervised:* Vaihingen and Potsdam test tiles alternate with training tiles from the same flight ([UNetFormer](https://arxiv.org/abs/2109.08937)). No architecture paper read tests transfer to another city.
- *Foundation models:* PANGAEA's one cross-region test (Five Billion Pixels) cuts CROMA from 51.83 to 18.38 mIoU. The paper also gives 21.10 elsewhere, an internal inconsistency. The authors attribute the gap to spatial autocorrelation ([PANGAEA](https://arxiv.org/abs/2412.04204)).
- *Label-efficient:* MUCA and RS-MTDF re-split LoveDA and Potsdam at random. FSS benchmarks guard against class leakage, not spatial leakage.

The best direct evidence is Kattenborn et al., read in full. On UAV tree-species segmentation, random tile hold-outs overstated F1 by **14.6%, 17.7% and 27.9%** against site-blocked hold-outs with 40, 25 and 10 training orthoimages ([Kattenborn et al. 2022](https://publikationen.bibliothek.kit.edu/1000156879/150437966)). The optimism grows as training data shrinks, which points straight at few-label regimes. Their statement that over 90% of reviewed CNN studies used random splits comes from a 2021 review the notes did not read.

The project's own records give a local instance:
- **36% of LoveDA evaluation tiles touch a labelled tile.**
- Scene-level design effects are 3.23–8.24.
- **7 of 26 tile-significant steps lose significance at the scene unit.**
- With labels from one LoveDA region, fused − tuned is −1.80 at 25 tiles.

Sources: [revision CPU scorecard](/home/priyanshu/fable-ovss/results/revision_cpu/SCORECARD.md); [label-curve scorecard](/home/priyanshu/fable-ovss/results/label_curve/SCORECARD.md).

**Class definitions are where benchmarks disagree most, and no one measures the cost in open-vocabulary evaluation.** The disagreements are visible across sub-fields:
- Potsdam is prompted as `road,parking lot` / `low vegetation` / `clutter,background` by SegEarth-OV and as `road` / `grass` / `clutter` by SegEarth-OV3. Cross-paper tables therefore mix model changes with legend changes ([SegEarth-OV cls_potsdam.txt](https://github.com/likyoo/SegEarth-OV/blob/3e22a96/configs/cls_potsdam.txt); [SegEarth-OV-3 cls_potsdam.txt](https://github.com/earth-insights/SegEarth-OV-3/blob/87e5cc1/configs/cls_potsdam.txt)).
- CrossEarth maps OpenEarthMap's rangeland and developed space onto LoveDA background ([CrossEarth](https://arxiv.org/html/2410.22629v3)).
- RSKT-Seg cannot separate low vegetation from trees ([RSKT-Seg](https://arxiv.org/html/2509.12040v2)).
- ConceptBank names "annotation inconsistency" and "subjective labelling rules" as limits that calibration cannot resolve ([ConceptBank](https://arxiv.org/html/2602.06333)).

Land-cover mapping has long treated legend translation as a problem: FAO LCCS attribute-based translation, consensus legends ([IJGIS 2022](https://informahealthcare.com/doi/full/10.1080/13658816.2022.2120996), snippet only). But the benchmark-critique notes found **no paper that measures legend mismatch as an error source in open-vocabulary RS segmentation**. This is a gap by absence across limited searches, not a proven void. The project's records are, on the notes' own reading, stronger quantitative evidence than anything found:
- LoveDA `barren` synonyms are worth +4.94.
- The same naming rule gives UAVid +3.53 and Potsdam −2.71.
- ConceptBank's own table gives SAM 3 with plain class names 35.6 on LoveDA, against SegEarth-OV3's 47.4 with hand-rewritten names and a hand-set threshold.

Sources: [direction note](/home/priyanshu/fable-ovss/docs/DIRECTION_SPECIFICATION.md); [ConceptBank](https://arxiv.org/html/2602.06333).

## What is already prescribed, and what would be new

Much of the remedy is known, and a paper that claims it will be rejected. The following are prescribed in the literature:
- Spatial or block cross-validation and multiple independent acquisitions (Kattenborn et al.).
- Probability sampling with design-based estimators, error matrices, area estimates and intervals for map accuracy (Olofsson et al. 2014 and Wadoux et al. 2021, both read at abstract level: [Olofsson](https://ui.adsabs.harvard.edu/abs/2014RSEnv.148...42O); [Wadoux](https://research.wur.nl/en/publications/spatial-cross-validation-is-not-the-right-way-to-evaluate-map-acc/)).
- Rolf's probability-sampled evaluation sets, sub-region reporting and areas of applicability ([Rolf 2023](https://ar5iv.labs.arxiv.org/html/2303.18087)).
- GEO-Bench's ≥10 seeds, IQM bootstrap, official label subsets and a 16-trial search budget.
- PANGAEA's promised fixed stratified subsamples.
- Corley et al.'s call to compare against simple baselines (snippet only).
- Ericsson et al.'s disjoint target validation set, and DomainBed's rule that selection is part of the algorithm.
- Silva-Rodríguez et al.'s and NACLIP's objection to tuning on validation data in "few-shot" or "training-free" pipelines ([NACLIP](https://www.openaccess.thecvf.com/content/WACV2025/papers/Hajimiri_Pay_Attention_to_Your_Neighbours_Training-Free_Open-Vocabulary_Semantic_Segmentation_WACV_2025_paper.pdf)).
- Liu et al.'s few-label target arm against UDA.
- OVSS metric critiques that give credit for synonyms.

Maxwell et al.'s review of 100 CNN RS papers already reports that confusion matrices and population-based designs are rare. The notes read only its abstract ([Maxwell et al. 2021](https://www.mdpi.com/2072-4292/13/13/2450)).

Four things would be new, on the evidence of the notes. Each rests on absence across limited searches, so each needs a final check before it is claimed.
1. **One unit for hidden choices and published steps.** Express each unreported protocol choice in the same unit as the method steps papers publish (labelled tiles, with scene intervals), so readers can see when the choice is worth more than the method. No source in the notes prices a protocol choice in labels.
2. **Cluster-level intervals for comparing methods on RS benchmarks.** The spatial-CV literature is about train/test leakage of trained models, not inference over scenes when methods are compared.
3. **Variance across labelled-subset draws in segmentation, reported apart from seed variance.** Heo & Park is the only RS paper read that comes close.
4. **A controlled measurement of specification against recognition on the same pixels.** No study was found that prices a written class definition against labelled tiles. Šarić et al. (ICCVW 2025), the closest "what limits OVSS" analysis, has been seen only as a summary and must be read in full first.

Measuring the actual label-error rate in LoveDA, Potsdam or Vaihingen is also open. No measured audit was found, and the reported ISPRS label errors rest on an unverified search summary. It is not proposed here because it needs new annotation.

## The fix: price the protocol, then test the specification

The fix has three parts, ordered by cost. All fit before a 1 January 2027 content freeze, and only part two needs the GPU.

**Part one: a protocol price list (CPU, recorded caches).** Take the practices the notes document as widespread and measure each one's effect on the project's own benchmarks, in the unit the price list already uses: mIoU with a scene-bootstrap interval, plus the number of labelled tiles that buys the same change. Most rows are already measured and only need to be set side by side.

| practice | status in the project |
|---|---|
| per-dataset threshold selection | measured by equal calibration |
| hand vocabulary rewrites | measured (+3.53 / +4.94 / −2.71) |
| a single label draw instead of several | measured: three draws, and ten in G1 |
| random tile split instead of region split | measured: R1 and G3 |
| catch-all included or excluded | measured: both metrics are always reported |
| the batch a transductive method sees | measured: ConInfer at batch 50 vs 8, 39.79 vs 36.99 on LoveDA |
| best-epoch-on-test selection for a student | the one new row; needs its own pre-registration |

The best-epoch-on-test row is new for supervised students on these tiles. It would show what the GeoSeg default is worth here. It needs saved per-epoch evaluations, so it must be pre-registered before it is run.

The headline is one table: each protocol choice next to the published method steps it competes with. This answers gaps 1 to 4 with the project's own numbers rather than with a reading of other papers. It also respects the repo rule that a closed result is not reopened. Nothing here is a new method on score maps.

**Part two: run the legend-swap test as pre-registered.** The test addresses gap 6, the one no paper measures ([prereg](/home/priyanshu/fable-ovss/prereg/predict_legend_swap.md)). Design:
- Merge classes on LoveDA, Potsdam and Vaihingen, such as vegetation = forest + agricultural and built-up area = building + road. The pixels stay fixed and only the convention changes.
- Compare SAM 3's map for the merged name (A_name) with the exact union of the members' maps (A_def), and with levers fitted on 5, 25 and 200 tiles of the new legend.
- S1: the definition beats the name by at least +3.0 on at least 4 of 6 cells.
- S2: the definition still wins after 200 labelled tiles.
- Refutation line: a gap of at most +1.0 on 4 of 6 cells withdraws the specification thesis for merges.

Either outcome is publishable as a measurement. Passing shows that open-vocabulary evaluation transmits specification through names, thresholds and labels. Refutation shows that SAM 3 reads these conventions from names, which narrows the problem to recognition. The pre-registration lists its own limits: one draw, one pipeline, merges only. A stage 2, using published class definitions and fine-tuning on the new legend, follows only if S1 and S2 pass.

**Part three: a one-page evaluation card, applied to the project's paper and to the audited methods.** It has one row per gap:
- runs and draws, with the interval unit;
- protocol (split, crop, catch-all, TTA, vocabulary file);
- every labelled pixel used for any selection, counted in tiles;
- equal-label baselines, including a supervised student and calibration;
- the split's spatial relation (fraction of evaluation tiles touching a labelled tile);
- legend source.

Filling it for SegEarth-OV3, ConInfer and the project's own paper uses facts already in the notes. It turns the critique into something a reviewer can check. It states plainly what the project cannot fix. The benchmarks are convenience samples, so no score here is an Olofsson-style map-accuracy estimate. Budgets are counted in tiles, not annotation time.

**Claims to verify before citing.** The notes flag these as fetch-tool readings or as unverified:
- GSNet's 3.54% margin may compare across settings.
- ConInfer's Vaihingen 29.73 vs 31.37 and xBD 41.82 vs 41.34 inconsistencies.
- RSKT-Seg counting its training set in the eight-dataset mean, and its 59.89M vs 29.89M parameter count.
- SegEarth-OV not describing a threshold in its text.
- ConInfer's temperature not being given.
- AerOSeg's background handling.
- SiamSeg omitting ST-DASegNet from its table.
- The ISPRS label-error claim attributed to Marmanis et al.
- Ploton et al.'s exact R².
- CrossEarth's TPAMI venue.
- The >90% random-split prevalence cited by Kattenborn.

The Olofsson, Wadoux, Maxwell, Meyer & Pebesma, Xu et al., Pant and Corley sources were read at abstract or snippet level only.

## Conclusion

The literature's weakest point is not its models but its accounting. Labels, words, thresholds, splits and checkpoints all carry information about the target benchmark into the reported number, and each sub-field counts a different subset of them, usually none. This changes what a contribution in this area can be. Another method step of 1 to 2 mIoU is smaller than the uncounted choices around it. A measurement that puts those choices and the steps in one unit, at the scene level, is what the field does not have.

For this project the implication is concrete. The price list, the scene intervals and the multiple draws already form the instrument the literature lacks. Pointing it at protocol choices costs CPU time, not new models. The legend-swap test then decides whether the deepest of these hidden inputs, the class definition, is the real limit on open-vocabulary segmentation, and the pre-registered refutation line keeps that question honest.
