# Label-efficient remote-sensing semantic segmentation (2023-2026): recurring gaps and methodological issues

Scope note (read first). Twelve papers were read through arXiv HTML full texts (via a summarising fetch tool, so
details are as extracted, not re-verified line by line). Two pages were cut off before the end: Bi et al.
2310.12452 at 100k of 154k characters, and ViRefSAM 2507.02294 at 100k of 121k. Their later sections (failure
cases, possibly limitations) were not seen.
- The FoMA paper itself (Gao et al., CVPRW 2024) was NOT read. It is known only from the challenge report and a
  search snippet.
- PENet, DBFNet, CSCANet, Gao et al. TGRS 2024 (QAT/MPR), AgMTR, Jia et al. 2405.13686, ESA 2408.13491,
  DCAU-AL 2604.08965 and Ma et al. 2501.19227 are known only from search snippets (titles or abstracts). They are
  marked [snippet only] where they appear.
- Tsai et al. 2604.05433 (FSS-SAM3) was read. **It is NOT a remote-sensing paper**: it evaluates only PASCAL-5i
  and COCO-20i. It enters RS work only as a baseline inside Heo & Park.
- No number below was typed from memory. Every number comes from the fetched text of the cited source.

Papers read (full text, via fetch):
- Blushtein-Livnon et al., SAM3 for RS binary targets (arXiv 2512.15564).
- Heo & Park, textual inversion on frozen SegEarth-OV3 (arXiv 2607.25563).
- Tsai, Lin, Wang, "Few-Shot Semantic Segmentation Meets SAM3" (arXiv 2604.05433).
- Broni-Bediako et al., OEM GFSS challenge report (arXiv 2409.11227).
- SegLand (arXiv 2404.12721), the winner of the challenge's test phase.
- RS-MTDF (arXiv 2506.08772), semi-supervised.
- MUCA (arXiv 2501.10736), semi-supervised.
- Bi et al., "Not just learning from others but relying on yourself", few-shot on iSAID (arXiv 2310.12452, TGRS per arXiv).
- ViRefSAM (arXiv 2507.02294), few-shot on iSAID-5i and LoveDA-2i.
- Edge-guided and class-balanced active learning for aerial images (arXiv 2405.18078).
- PointSAM (arXiv 2409.13401), point-supervised SAM for RS.

---

## How is the label budget counted, is annotation time measured, are label types compared at equal human cost?

### Takeaway
Every paper read counts its budget in a unit that cannot be compared across papers: shots per class, objects,
percent of images, percent of "data", or points per instance. None of the papers read measures annotation time.
Where label types are compared (points, scribbles, boxes, masks), they are compared at equal *count*, not equal
human effort. Claims that a cheaper label type gives "a favorable trade-off" are made without measuring cost.

### Cited Findings
**Few-shot and SAM-based papers**
- Heo & Park count the budget as annotated support masks per category (1, 5 or 10 shots). Support patches are
  sampled where the category covers ≥ 50 pixels and ≥ 1% of the patch area
  ([Heo & Park 2607.25563](https://arxiv.org/html/2607.25563)).
- Blushtein-Livnon et al. say fine-tuning uses "100, 200, and 300 objects", but describe the training data as
  "image tiles paired with ground-truth binary masks". The unit (objects or tiles) is ambiguous. Annotation time is
  not reported ([Blushtein-Livnon et al. 2512.15564](https://arxiv.org/html/2512.15564)).
- FSS-SAM3 (Tsai et al.) states no total label budget, only K-shot supports. The main results also use the
  ground-truth class name as a textual prior, which is extra label information
  ([Tsai et al. 2604.05433](https://arxiv.org/html/2604.05433)).
- OEM GFSS challenge:
  - the task is 5-shot, with 4 novel and 7 base classes. SegLand's paper states phase 1 had "20 tiles of the
    support set (four novel classes × 5 shots)" ([SegLand 2404.12721](https://arxiv.org/html/2404.12721v1));
  - the report itself does not say how many support images each novel class gets
    ([OEM GFSS report 2409.11227](https://arxiv.org/html/2409.11227v1));
  - base training uses 258 fully labelled train images (split 258 / 50 / 100 train/val/test), so "5-shot" hides a
    fully labelled base set ([OEM GFSS report](https://arxiv.org/html/2409.11227v1)).

**Semi-supervised papers**
- RS-MTDF and MUCA give the budget as a percentage of training images (1%, 5%, 10%), not the 1/8 and 1/4
  splits common in natural-image work. They report no annotation time
  ([RS-MTDF 2506.08772](https://arxiv.org/html/2506.08772v2); [MUCA 2501.10736](https://arxiv.org/html/2501.10736v3)).

**Active learning**
- The edge-guided AL paper gives budgets as "5%, 10%, 15%, and 20% of the entire data" without defining the unit
  (pixels, regions or images). It selects 500 regions of 80×80 px per iteration and states "Not measured"-style
  claims: it says it can "greatly reduce the number of manual labels" with no time or cost figures
  ([Edge-guided AL 2405.18078](https://arxiv.org/html/2405.18078v1)).

**Point and other label types**
- PointSAM counts points per instance (1, 2 or 3). The negative points are generated from the ground truth, not
  annotated. It does not measure annotation time. It only asserts that "point annotations are much cheaper than
  masks and boxes", citing a Google Cloud pricing page
  ([PointSAM 2409.13401](https://arxiv.org/html/2409.13401v1)).
- ViRefSAM compares annotation types at equal shot count on iSAID-5i (mean mIoU): point 44.24, scribble 50.11,
  box 48.97, mask 53.06. It concludes that scribbles "offer a favorable trade-off between annotation cost and
  segmentation performance" without measuring cost ([ViRefSAM 2507.02294](https://arxiv.org/html/2507.02294v1)).
- Outside RS, ESA argues that region-based AL (RIPU's "2.2% or 5% of an image") ignores click-based annotation
  cost, and counts cost in clicks. Not RS-specific. [snippet only]
  ([ESA 2408.13491](https://arxiv.org/pdf/2408.13491)).

### Inferences
- A label-efficiency comparison across these papers is impossible as written: the units are "1 support mask per
  class", "1% of 512×512 patches", "5% of entire data" and "1 point per instance". They differ by orders of
  magnitude in pixels and in human effort.
- "Few-shot" in GFSS (OEM) and in episodic FSS (iSAID-5i) sits on top of a large, fully labelled base-class
  training set. The total human labelling is not few-shot.
- No paper read prices label types in human time. A paper that compares label types at measured, equal annotator
  time would be filling a real gap. This is an inference from the 12 papers read, not an exhaustive survey.

### Gaps
- No RS segmentation paper that measures annotation time was found in this search. One may exist; the search was
  limited to about 15 queries.
- FoMA's label accounting could not be checked (paper not read).

---

## Are label subsets drawn once or several times? Is variance reported? Are the labelled tiles released?

### Takeaway
Only one RS paper read (Heo & Park) averages over independent support draws and reports a standard deviation. It
shows that variance across draws is large (about ±1 to ±3.7 mIoU on LoveDA, and about 10 points on one iSAID
class). Every other paper reports single numbers with no seeds, no variance and no released split.

### Cited Findings
- **Heo & Park:** three seeds, each an independent support draw; mean ± std.
  - LoveDA: 33.4 ± 1.0 (1-shot), 42.9 ± 3.7 (5-shot), 48.3 ± 0.8 (10-shot).
  - Per-class standard deviation is near ten points on soccer field (iSAID).
  - Source: [Heo & Park](https://arxiv.org/html/2607.25563).
- **FSS-SAM3:** 1,000 test episodes per fold; no standard deviations, confidence intervals or seed details.
  The numbers in the text disagree with the tables: e.g. PASCAL 1-shot "81.6" in the text vs 81.2 in Table 1;
  COCO 1-shot 66.1 / 75.4 in the text vs 66.6 / 75.8 in Table 2 ([Tsai et al.](https://arxiv.org/html/2604.05433)).
- **Bi et al. (iSAID):**
  - 1,000 random support-query pairs per fold;
  - says it uses "a consistent... number of random seeds" but never states the number; tables report single
    values with no variance;
  - internal inconsistencies: the 5-shot mean is "51.34%" in the abstract and Table II but "51.35%" in Sec. V-B1;
    λ is "0.5" in Sec. IV-B and "0.8" in Sec. V-A2.
  - Source: [Bi et al. 2310.12452](https://arxiv.org/html/2310.12452v1).
- **ViRefSAM:** 1,000 random pairs per fold for iSAID-5i and LoveDA-2i; no seeds, repeated runs, standard
  deviations or confidence intervals ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).
- **OEM GFSS report:** does not say whether the support sets are fixed, released or resampled
  ([OEM report](https://arxiv.org/html/2409.11227v1)). The data are on Zenodo
  ([Zenodo](https://zenodo.org/records/10828417/latest)); whether the support files are included was not checked.
- **SegLand:** all results are single runs, with no error bars and no repeated support samples
  ([SegLand](https://arxiv.org/html/2404.12721v1)).
- **RS-MTDF:** labelled-subset selection is not stated (random or fixed, released or not). No seeds or variance
  ([RS-MTDF](https://arxiv.org/html/2506.08772v2)).
- **MUCA:** does not say how labelled subsets were chosen, which seeds were used, or whether results average over
  runs ([MUCA](https://arxiv.org/html/2501.10736v3)).
- **Edge-guided AL:** single mIoU/F1 values, no seeds or repeats
  ([Edge-guided AL](https://arxiv.org/html/2405.18078v1)).
- **PointSAM:** single values; the points are randomly sampled from GT masks, but no variance is reported
  ([PointSAM](https://arxiv.org/html/2409.13401v1)).
- **Blushtein-Livnon et al.:** no seeds, repeated draws or intervals
  ([Blushtein-Livnon](https://arxiv.org/html/2512.15564)).

### Inferences
- Heo & Park's ±3.7 at LoveDA 5-shot is larger than many of the margins claimed between methods:
  - ViRefSAM's LoveDA-2i gains over competitors are "1.48%" (1-shot) and "1.07%" (5-shot);
  - RS-MTDF over UniMatchv2 on LoveDA at 1% is 51.21 vs 50.49.
- Those single-draw margins cannot be distinguished from support-draw noise on the evidence given.
- The norm is one draw, unreported selection and no released split. As far as these papers show, results are
  neither reproducible at the tile level nor accompanied by any measure of uncertainty.

### Gaps
- Whether the OEM challenge support tiles are publicly released as fixed files (Zenodo contents not inspected).
- Whether any RS semi-supervised paper released its 1/8 or 1/4 split files (the papers read do not use those
  ratios; the classic split files from earlier works were not checked).

---

## Are labelled and test tiles spatially separated (or adjacent tiles of the same scene)?

### Takeaway
None of the papers read states that labelled and test tiles come from separate scenes or regions. Several
re-split a dataset at patch level, or crop many patches from the same large images. This makes spatial
adjacency between labelled and test tiles likely, though no paper reports it.

### Cited Findings
- MUCA and RS-MTDF both re-split LoveDA and Potsdam 6:2:2 into their own train/val/test and crop to 512×512
  patches. Neither states whether the split is made at image or patch level, or how it relates to the official
  LoveDA val/test sets ([MUCA](https://arxiv.org/html/2501.10736v3);
  [RS-MTDF](https://arxiv.org/html/2506.08772v2)).
- Bi et al. randomly crop iSAID's 2,806 high-resolution images to 256×256 "to further enlarge the number of
  annotated samples". Support-query scene overlap is not stated. Their leakage control is class-based: training
  images containing test-class targets are removed, following BAM ([Bi et al.](https://arxiv.org/html/2310.12452v1)).
- ViRefSAM randomly crops LoveDA-2i to 473×473. Support-query scene overlap is not stated
  ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).
- Blushtein-Livnon et al.: tiles were "randomly sampled from annotated imagery across different scenes and
  acquisition conditions", then split into train, validation and test. Geographic separation is not stated
  ([Blushtein-Livnon](https://arxiv.org/html/2512.15564)).
- OEM GFSS: images were sampled across 73 of 97 OpenEarthMap regions. Whether support and query share regions is
  not stated ([OEM report](https://arxiv.org/html/2409.11227v1)).
- Edge-guided AL: Potsdam and Vaihingen test sets are separate image IDs, which is the official tile-level split.
  Whether DeepGlobe's 800×800 crops from one source image can span splits is not stated
  ([Edge-guided AL](https://arxiv.org/html/2405.18078v1)).

### Inferences
- The leakage that FSS benchmarks guard against is class leakage, not spatial leakage. Spatial autocorrelation
  between support (or labelled) tiles and query (or test) tiles is unaddressed in every paper read.
- Random patch-level re-splits of LoveDA and Potsdam (6:2:2) probably place neighbouring patches of one image in
  both labelled and test sets. This is an inference: the papers do not say which.

### Gaps
- No paper read measures how much performance falls when labelled and test tiles come from disjoint regions.

---

## Does the method beat supervised training on the same few labels, or simple calibration of a foundation model? Are such baselines included?

### Takeaway
A supervised model trained on the same few labels is usually missing:
- the few-shot and SAM papers compare only to other few-shot methods, zero-shot, or a full-data "upper bound";
- only the semi-supervised MUCA reports a same-labels supervised baseline;
- only Blushtein-Livnon et al. train a conventional network at matched scales.

No paper read includes a calibration baseline (thresholds or per-class bias on a frozen foundation model) at
equal labels. On LoveDA, a few-shot SAM-based method does not beat its own zero-shot model at 5 shots.

### Cited Findings
**Few-shot and SAM-based papers**
- **Heo & Park:**
  - baselines: zero-shot, a name ensemble, SegRAG, FSS-SAM3, and a fully supervised SegFormer-b0 reference with
    values taken from SegEarth-OV3 (full data, not the same few labels);
  - no same-labels supervised baseline and no calibration baseline. The background threshold is fixed per
    dataset at SegEarth-OV3's values;
  - LoveDA: zero-shot 47.4 vs 42.9 ± 3.7 at 5 shots; FSS-SAM3 gets 45.7 at 5 shots;
  - they state that on LoveDA and UDD5 at five shots the method does not exceed zero-shot;
  - eight-dataset average: zero-shot 54.0, 60.4 at 5 shots, 62.0 at 10 shots;
  - source: [Heo & Park](https://arxiv.org/html/2607.25563).
- **Blushtein-Livnon et al.:**
  - baselines: zero-shot SAM3, and a ResUNet (ResNet-50 U-Net) trained at FT100–FT300; the table implies
    matched scales, but this is not explicitly confirmed;
  - the largest gain is "between ZS and FT100 for all targets" (F1 +≈10.7% to +≈28.3%); FT200 vs FT300 is
    negligible or negative;
  - text-only zero-shot F1 is 0.00 on dead trees;
  - source: [Blushtein-Livnon](https://arxiv.org/html/2512.15564).
- **ViRefSAM:** compares to FSS methods and SAM variants. Zero-shot SAM alone and a supervised model trained on
  the same shots are not evaluated ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).
- **Bi et al.:** no fine-tuning baseline on iSAID; fine-tuning appears only in the PASCAL-5i table
  ([Bi et al.](https://arxiv.org/html/2310.12452v1)).
- **OEM GFSS:**
  - the only organiser baseline is DIaM (transductive, with distillation). It scores 17.45 weighted / 9.21 novel
    on test, against the winner SegLand's 54.51 / 53.34;
  - no "fine-tune on supports only" baseline is described ([OEM report](https://arxiv.org/html/2409.11227v1));
  - a SegGPT entry reports raising "a simple fine-tuned SegGPT from 15.96 to 35.08" weighted mIoU on validation
    [snippet only] ([Learnable prompt 2404.10307](https://arxiv.org/html/2404.10307v1)).
- **Validation and test leaders differ on the challenge:**
  - FoMA leads validation (42.36) but is third on test (44.05);
  - SegLand is third on validation (35.17) and first on test (54.51);
  - source: [OEM report](https://arxiv.org/html/2409.11227v1).
- **SegLand's pipeline** is an ensemble of four base learners (HRNet48, ResNeXt101, EfficientNet-b7, UNetFormer),
  a Swin-T/UperNetPlus network, and "intersection and morphological operations". "NovelCutMix" pastes novel-class
  patches *from the validation set* into base training images ([SegLand](https://arxiv.org/html/2404.12721v1)).

**Semi-supervised papers**
- MUCA reports the supervised-only baseline (mIoU):
  - LoveDA: 1% OnlySup 36.01 vs MUCA 49.78; 5% 44.20 vs 50.97; 10% 47.05 vs 51.97;
  - Potsdam: 1% 62.21 vs 71.33; 10% 73.92 vs 75.65;
  - source: [MUCA](https://arxiv.org/html/2501.10736v3).
- RS-MTDF reports no same-labels supervised baseline, only FullySup at 100% (LoveDA 55.71). At 5% it reaches
  54.89, and at 10% 54.76, so 10% < 5% ([RS-MTDF](https://arxiv.org/html/2506.08772v2)).

**Point supervision**
- PointSAM includes zero-shot "Direct test" and a full-mask "Supervised" upper bound. With SAM and 1 point, IoU:
  - NWPU: Direct 58.06, PointSAM 66.66, Supervised 78.73;
  - WHU: Direct 61.03, PointSAM 72.63, Supervised 77.15;
  - source: [PointSAM](https://arxiv.org/html/2409.13401v1).

### Inferences
- The cheapest strong competitor to any few-label method in this area is (a) a supervised network on the same
  tiles, or (b) a calibrated foundation model on the same tiles. Neither is a standard baseline in the papers
  read.
- MUCA's own numbers show that the semi-supervised gain shrinks quickly as labels grow (LoveDA +13.77 at 1%,
  +4.92 at 10%), and RS-MTDF is non-monotone between 5% and 10%.
- On LoveDA, the few-shot adaptation of a strong open-vocabulary model can be *worse* than doing nothing. Heo &
  Park show this at 5 shots, and state it.
- The OEM challenge winner's use of validation-set novel-class patches for augmentation means more labelled
  novel-class pixels than "5-shot" implies. This is an inference from SegLand's description; the challenge rules
  were not read.

### Gaps
- FoMA's internal baselines are unknown (paper not read).
- No RS paper read compares a few-label adaptation method against post-hoc calibration (threshold or logit
  adjustment) of the same foundation model on the same labels.

---

## What happens to classes not labelled (unseen classes) after adaptation?

### Takeaway
Unlabelled classes after adaptation are rarely measured:
- in episodic FSS, "unseen" means held-out test classes, and the base classes are suppressed;
- in GFSS, base-class forgetting is a named challenge;
- in SAM/OVSS adaptation papers, the classes not enrolled are simply left on their names, and the effect on them
  is not reported.

### Cited Findings
- **Heo & Park:**
  - unseen-class generalisation is not discussed as a separate question;
  - on iSAID, only the five categories with zero-shot IoU < 10 (on a held-out selection split) are enrolled; the
    rest keep their class names;
  - iSAID 16-way mIoU goes 27.4 → 42.7 at 5 shots; the enrolled-category mean goes 3.9 → 39.4;
  - source: [Heo & Park](https://arxiv.org/html/2607.25563).
- The OEM report names class imbalance and base-class forgetting as challenges. Base training relabels
  novel-class pixels as background, which the report calls ambiguous
  ([OEM report](https://arxiv.org/html/2409.11227v1)).
- Bi et al. treat all known classes as interference at test time and suppress them (KMS module)
  ([Bi et al.](https://arxiv.org/html/2310.12452v1)).
- Blushtein-Livnon et al. use binary target-vs-background masks only, so other classes are not modelled
  ([Blushtein-Livnon](https://arxiv.org/html/2512.15564)).
- Blushtein-Livnon et al. also report that mismatched training and inference prompt configurations degrade
  performance ([Blushtein-Livnon](https://arxiv.org/html/2512.15564)).

### Inferences
- The question "after adapting a foundation model on a few labelled classes, do the unlabelled classes keep their
  zero-shot quality?" is not measured in any SAM-based RS paper read. GFSS is the only setting that scores both
  base and novel classes, and it fixes which classes are labelled by design.

### Gaps
- No paper read reports per-class change for never-labelled classes after fine-tuning SAM/SAM 3 on RS data.

---

## Hyperparameter selection: on a labelled validation set larger than the few-shot budget? (a hidden label cost)

### Takeaway
Hidden labelled data is common:
- several papers tune or select on the reported test set itself, or on a labelled validation set larger than the
  stated budget;
- the challenge setting provides a labelled validation phase with leaderboard feedback;
- most papers do not state their selection set at all.

### Cited Findings
- **Blushtein-Livnon et al.:**
  - text prompts are chosen from 10 candidates using 50 annotated image–mask pairs;
  - the fine-tuning validation set is "sized to match the training set", so the labels actually used are roughly
    twice the stated FT budget plus 50 pairs;
  - the authors call prompt selection "largely heuristic";
  - source: [Blushtein-Livnon](https://arxiv.org/html/2512.15564).
- **Heo & Park:**
  - hyperparameters (τ 0.1, λp = λn = 0.5, lr 1e-2, 300 steps) are fixed across datasets;
  - the evaluation split is said not to be used for category selection or support sampling;
  - the split used for the token-count ablation on iSAID is not stated;
  - the iSAID enrolment uses a held-out selection split, which is itself labelled data;
  - source: [Heo & Park](https://arxiv.org/html/2607.25563).
- **FSS-SAM3:** layout choices (0.6/0.4 ratio, inverse-L 5-shot layout) come from ablations on the same
  PASCAL/COCO benchmarks; no separate validation split is described ([Tsai et al.](https://arxiv.org/html/2604.05433)).
- **ViRefSAM:** ablations, e.g. choosing Nq = 64 as "the best", appear to run on the same iSAID-5i folds. A
  validation split is mentioned only for COCO-20i ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).
- **PointSAM:** an IoU-threshold sweep (0–0.9) is reported on HRSID-inshore, which is also its test set. No
  labelled validation split for hyperparameters is described ([PointSAM](https://arxiv.org/html/2409.13401v1)).
- **Edge-guided AL:**
  - hyperparameter sweeps (anchor count, edge detector, region size) are reported as test mIoU;
  - baselines use their "best parameters" to "ensure fairness";
  - a 20% validation split is stated only for DeepGlobe;
  - source: [Edge-guided AL](https://arxiv.org/html/2405.18078v1).
- **SegLand:**
  - the decoder is chosen on a local test split (20% of the 258 base training images);
  - base learners were "validated on the contest website" (leaderboard feedback);
  - backbones were compared without reported numbers;
  - novel-class patches come from the validation set;
  - source: [SegLand](https://arxiv.org/html/2404.12721v1).
- **MUCA and RS-MTDF:**
  - both define a 20% validation split (6:2:2); at a 1% label ratio, that split is about 20× larger than the
    labelled training set;
  - MUCA "saves the best checkpoint" without saying on which split;
  - RS-MTDF does not describe model selection;
  - sources: [MUCA](https://arxiv.org/html/2501.10736v3); [RS-MTDF](https://arxiv.org/html/2506.08772v2).
- **Bi et al.:** no validation split or selection procedure is described
  ([Bi et al.](https://arxiv.org/html/2310.12452v1)).

### Inferences
- In the semi-supervised papers, a 6:2:2 split with 1% labels implies a fully labelled validation set far larger
  than the labelled training set. If it is used for checkpoint selection, which the papers do not state, the true
  label cost is understated by more than an order of magnitude.
- The "hidden label cost" is the norm, not the exception, in the papers read.

### Gaps
- Whether MUCA and RS-MTDF actually use the labelled validation split for checkpoint selection (not stated).
- The OEM challenge rules on validation-label use were not read.

---

## Limitations stated by the papers

### Takeaway
Most papers have no limitations section, or state only compute or scope limits. The limitations they do state
point to a few failures:
- the failure is visual, not nominal (Heo & Park);
- negative prompts collapse predictions (FSS-SAM3);
- LoveDA and land-cover classes generalise poorly (ViRefSAM, Bi et al., MUCA).

### Cited Findings
- **Heo & Park:**
  - the learned address does not help where the failure is visual (baseball diamond, soccer field);
  - it is fixed per dataset and cannot follow appearance shifts;
  - it is sensitive to the particular masks;
  - it does not exceed zero-shot on LoveDA or UDD5 at 5 shots;
  - source: [Heo & Park](https://arxiv.org/html/2607.25563).
- **Tsai et al.:**
  - negative prompts degrade performance and can collapse predictions (COCO 1-shot 66.6 with positives only →
    44.7 with ≤ 5 negatives);
  - SAM 3's image and text encoders are not aligned for retrieval;
  - a pseudo-video memory approach failed;
  - source: [Tsai et al.](https://arxiv.org/html/2604.05433).
- **Blushtein-Livnon et al.:**
  - four targets only, so findings are "indicative";
  - prompt selection is heuristic;
  - SAM 3 was pretrained without overhead imagery (as they state);
  - the cross-source comparison covers two targets;
  - source: [Blushtein-Livnon](https://arxiv.org/html/2512.15564).
- **ViRefSAM:** has no limitations section. It attributes lower LoveDA scores to domain shift and land-cover
  categories. It claims the architecture is unchanged, yet it inserts and fine-tunes adapters in every encoder
  block ([ViRefSAM](https://arxiv.org/html/2507.02294v1)).
- **MUCA:**
  - the long tail is not addressed;
  - no semi-supervised model, MUCA included, exceeds 52% mIoU on LoveDA;
  - it is weak in mixed land-cover areas;
  - multispectral data is not evaluated;
  - source: [MUCA](https://arxiv.org/html/2501.10736v3).
- **RS-MTDF:** states only memory and compute cost from the extra teachers. It notes weaker Potsdam background
  IoU. The paper names DINOv2-small as the student encoder but DINOv2-Base as the teacher, without explanation
  ([RS-MTDF](https://arxiv.org/html/2506.08772v2)).
- **PointSAM:**
  - its dual-branch structure is slow;
  - negative-prompt calibration fails for sparsely distributed objects;
  - it shows a "nearly 20%" gap to HBB-supervised detection in the oriented-box experiment;
  - source: [PointSAM](https://arxiv.org/html/2409.13401v1).
- **SegLand:** no limitations section. Low novel IoUs (River 10.87, Agric land type 2 8.22 in phase 1) are not
  discussed ([SegLand](https://arxiv.org/html/2404.12721v1)).
- **OEM report:** notes under-representation of Oceania and North America, and baseline confusions (sea/lake/pond
  vs rangeland) ([OEM report](https://arxiv.org/html/2409.11227v1)).
- **Edge-guided AL:** no limitations section; it does not discuss the risk of tuning on test results
  ([Edge-guided AL](https://arxiv.org/html/2405.18078v1)).

### Inferences
- None of the papers read lists the following as a limitation: single-draw results, unmeasured annotation cost,
  spatial leakage, or a hidden validation-label cost. These are the recurring methodological gaps.

### Gaps
- Some limitations may sit in the unread tail of Bi et al. and ViRefSAM (pages truncated).
- Not read beyond snippets:
  - PENet and DBFNet (point-supervised, Potsdam/Vaihingen);
  - Rivier et al. 2309.05490 (query points + superpixels, ICIP 2024);
  - Gao et al. TGRS 2024 (DOI 10.1109/TGRS.2024.3511622);
  - CSCANet (Mathematics 2024);
  - AgMTR 2409.17453; Jia et al. 2405.13686; DCAU-AL 2604.08965 (OpenEarthMap AL); Ma et al. 2501.19227;
  - the FoMA paper (CVPRW 2024, DOI 10.1109/CVPRW63382.2024.00283).
- Scribble-supervised and image-tag-supervised RS segmentation were not covered (no paper read).
