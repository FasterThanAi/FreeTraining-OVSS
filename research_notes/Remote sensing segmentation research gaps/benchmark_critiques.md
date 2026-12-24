# Critiques of remote-sensing segmentation benchmarks, datasets and evaluation (2019-2026)

Read status legend: **[full text]** = I read the relevant passages of the paper itself; **[abstract/catalog]** = only the
abstract, a catalog record or a search-engine summary was seen; numbers from those are marked and should be checked
before they go into a paper. Several publisher pages (MDPI, Nature, PMC, Nottingham repository) refused automated
fetches in this session (403 / browser check / expired certificate), which limited full-text reads.

## 1. What evidence shows reported RS segmentation accuracy is inflated or not comparable?

### Takeaway
The strongest direct evidence for CNN segmentation is Kattenborn et al. (2022): random tile hold-outs overstated F1 by
14.6-27.9% relative to site-blocked hold-outs, more with less training data, and the authors state that most CNN
remote-sensing studies use random splits. Ploton et al. (2020) show the same effect, more extreme, for ML mapping in
ecology. Real label errors in ISPRS benchmarks are reported only qualitatively; quantitative label-noise studies use
simulated noise.

### Cited Findings
- **Kattenborn, Schiefer, Frey, Feilhauer, Mahecha, Dormann (2022), "Spatially autocorrelated training and validation
  samples inflate performance assessment of convolutional neural networks", ISPRS Open J. Photogramm. Remote Sens. 5,
  100018 [full text].** Tree-species segmentation from UAV orthoimages (n = 47 orthoimages); random cross-validation
  (80% of tiles of the sampled images for training) vs block cross-validation where each site is a block. "Model
  performance (F1-score) estimated from non-independent test data ... significantly exceeded the model performance
  derived from independent test data based on the block cross-validation (t = 22.734, P < 0.01)." The optimism
  "amounted to 14.6%, 17.7% and 27.9% when using 40, 25, and 10 UAV-orthoimages for model training, respectively."
  Abstract: random hold-outs "overestimated the model performance by up to 28%. Smaller training sample size increased
  this optimism." — [KIT repository PDF](https://publikationen.bibliothek.kit.edu/1000156879/150437966); [DOAJ record](https://doaj.org/article/23b9fa0bb95147349b20e4cdb872469e)
- Same paper, on prevalence: "most studies that used CNNs for geoscience-oriented remote sensing applications used
  random cross-validation and, thus, did not ensure spatial independence between training and validation data (e.g.
  more than 90% of the studies reviewed in Kattenborn et al., 2021). It can be assumed that a large share of these
  studies (unintentionally) report overly optimistic model performance." (The >90% figure comes from Kattenborn et al.
  2021, "Review on CNN in vegetation remote sensing", ISPRS J. — not read by me.) — [KIT PDF](https://publikationen.bibliothek.kit.edu/1000156879/150437966)
- Same paper draws the key distinction: assessing "the accuracy of prediction maps derived from model interpolations
  within the parameter and spatial range of the training data" differs from assessing generalisation; "A map product
  may be evaluated with a probability sample drawn from the respective population, for instance with simple random
  cross-validation ... In contrast, if a method is to be evaluated in terms of its predictive performance and
  generalization to new, unseen observations - and this is the scope of most remote sensing applications" spatially
  independent validation is needed (citing Wadoux et al. 2021; Stehman et al. 2021). — [KIT PDF](https://publikationen.bibliothek.kit.edu/1000156879/150437966)
- **Ploton et al. (2020), "Spatial validation reveals poor predictive performance of large-scale ecological mapping
  models", Nature Communications 11:4540 [abstract/catalog only].** Forest above-ground biomass mapping in central
  Africa from an inventory of ~11.8 million trees; per the abstract, non-spatial (random K-fold) validation suggested
  the model explained more than half of biomass variation, while spatial validation indicated almost no predictive
  power. Exact R² values not verified (Nature and PMC pages blocked). — [DOAJ](https://doaj.org/article/628f13be6ee34becb88ef385ebe283e3); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7486894/)
- **Counter-position — Wadoux, Heuvelink, de Bruin, Brus (2021), "Spatial cross-validation is not the right way to
  evaluate map accuracy", Ecological Modelling 457 [abstract only].** Argues spatial CV has no theoretical basis for
  map accuracy; standard CV is deficient only with clustered data, and in their case study was less biased than spatial
  CV; unbiased map accuracy needs probability sampling and design-based inference. — [WUR record](https://research.wur.nl/en/publications/spatial-cross-validation-is-not-the-right-way-to-evaluate-map-acc/)
- A 2026 land-use segmentation paper (Kathmandu Valley) reports both random and spatial protocols as bounds, citing the
  Wadoux critique — [arXiv 2611.10847](https://arxiv.org/pdf/2611.10847) [search snippet only].
- **Label errors, ISPRS Vaihingen/Potsdam:** Marmanis et al. (DLR, arXiv 1612.01337, "Classification with an edge")
  reportedly note inaccuracies in the Vaihingen and Potsdam ground truth (missing or badly delineated objects) and warn
  that annotation errors matter when method gains shrink to ~2% — [arXiv 1612.01337](https://arxiv.org/pdf/1612.01337)
  [**search-engine summary only; the abstract page does not contain this; not verified in the PDF**].
- Maiti, Oude Elberink, Vosselman (2022), ISPRS Annals V-2-2022-275, simulated label noise on very-high-resolution
  aerial images + height data: label shifts hurt most; random noise more tolerable; reportedly ≥3% accuracy drop at 5%
  wrong label pixels — [ISPRS Annals](https://isprs-annals.copernicus.org/articles/V-2-2022/275/2022/) [search summary only].
- Kröber, Hoxha, Roscher (2026), ISPRS Annals XI-2-2026 / arXiv 2603.16835: compare three noisy-label detection methods
  on RS benchmarks with injected noise at 10-70% — [arXiv](https://arxiv.org/abs/2603.16835) [search summary only].

### Inferences
- For our benchmarks: LoveDA's random tile split is exactly the Kattenborn setting (adjacent tiles of the same scene in
  train and test). Our own measurement (repo `results/revision_cpu/SCORECARD.md`, R1: 36% of evaluation tiles touch a
  labelled tile; scene-level design effects 3.23-8.24 in the audit paper) is a local, quantitative instance of the
  literature's claim, applied to calibration labels rather than training data.
- Kattenborn's optimism grows as training data shrinks (10 images: 27.9%); this predicts that few-label regimes
  (5-25 tiles) are the most exposed to spatial leakage — relevant to the equal-label paper's small budgets.
- No source found measures actual (not simulated) label-error rates in LoveDA, Potsdam, Vaihingen, UAVid, DeepGlobe or
  iSAID. This is an open gap and a possible contribution (cf. Northcutt et al. 2021 for ImageNet-style test sets — not
  read here).

### Gaps
- Ploton et al.'s exact R² numbers and literature-survey counts: page blocked; not verified.
- Meyer & Pebesma (2022, Nature Communications, "Machine learning-based global maps of ecological variables and the
  challenge of assessing them"): could not confirm content from the search; only a secondary citation in a 2025 GMD
  paper says it opened the discussion on communicating limits of spatial predictions — [GMD 2025](https://gmd.copernicus.org/articles/18/10185/2025/).
- No measured label-error audit of LoveDA/DeepGlobe/iSAID was found in this session.
- Benchmark saturation / few-scene test sets (Potsdam 38 tiles, Vaihingen 33 tiles, UAVid few sequences) and their
  statistical consequences: no critique paper found within the call budget.

## 2. What do accuracy-assessment standards (Olofsson, Stehman) require that ML papers usually omit?

### Takeaway
Olofsson et al. (2014) require a probability sampling design, a documented response (reference-labelling) design,
design-consistent estimators, the error matrix in estimated area proportions, user's/producer's/overall accuracy,
area estimates per class, and confidence intervals. The one systematic review of CNN RS papers (Maxwell, Warner &
Guillén 2021, 100 papers from 2020) found these are largely absent: CV metrics instead of RS terminology, complete
confusion matrices rarely reported, and sampling designs that do not support population estimates.

### Cited Findings
- **Olofsson, Foody, Herold, Stehman, Woodcock, Wulder (2014), "Good practices for estimating area and assessing
  accuracy of land change", RSE 148:42-57 [abstract/catalog only].** Recommendations: probability sampling design;
  response design; analysis consistent with the sampling design; report the error matrix with overall, user's and
  producer's accuracy; class area estimates; confidence intervals for accuracy and area; evaluate error in the reference
  classification; document deviations from good practice. — [ADS](https://ui.adsabs.harvard.edu/abs/2014RSEnv.148...42O); [Nottingham eprint](https://eprints.nottingham.ac.uk/44846)
- **Maxwell, Warner, Guillén (2021), "Accuracy Assessment in CNN-Based Deep Learning Remote Sensing Studies — Part 1:
  Literature Review", Remote Sensing 13(13):2450 [abstract only; MDPI full text blocked].** 100 randomly selected 2020
  papers. RS DL studies "commonly use metrics and terminology from the computer vision and DL literature" rather than RS
  terms; complete confusion matrices are rarely reported; "sampling designs and analysis protocols generally did not
  provide a population-based estimate". Positive: many studies do test generalisation on new data/regions. They call
  for best-practice guidance. — [MDPI](https://www.mdpi.com/2072-4292/13/13/2450); [DOAJ](https://doaj.org/article/749660c4eb03475eb5dad2f9ccde740f)
- **Part 2** (Remote Sensing 13(13):2591): recommends assessments consistent with RS standards, that support estimation
  of a population confusion matrix, and that allow assessment of generalisation — [MDPI](https://www2.mdpi.com/2072-4292/13/13/2591) [abstract only].
- **Rolf (2023), "Evaluation challenges for geospatial ML", arXiv 2303.18087 [full text, via ar5iv summary].** Map
  accuracy is a population parameter over the target area; design-independent probability samples allow design-based
  estimates regardless of model; most geospatial ML studies do not have such samples and their evaluation data cluster
  near research sites. Spatial CV reduces leakage but can under-report in interpolation settings. Recommendations: invest
  in probability-sampled evaluation data, report uncertainty across space and "areas of applicability", report
  sub-region accuracy, and state what cannot be evaluated. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2303.18087)
- Meyer & Pebesma (2021), Methods Ecol. Evol. 12(9):1620-1633: "area of applicability" via a dissimilarity index in
  predictor space; argue cross-validation alone is insufficient to communicate prediction-map performance — [arXiv 2005.07939](https://arxiv.org/abs/2005.07939) [abstract only].

### Inferences
- Items ML segmentation benchmarks omit, relative to Olofsson: (a) a probability sample of the mapped population — the
  test split is a convenience set of tiles, so mIoU is a property of that set, not of a map; (b) area-weighted
  (stratified) estimators and class-area estimates; (c) confidence intervals at the correct sampling unit (scene/block,
  not pixel or tile); (d) assessment of reference-label error; (e) full confusion matrices with user's/producer's
  accuracy.
- Our audit paper's scene-unit intervals and DEFF are direct responses to (c); "report both metrics, per-class tables"
  partly to (e). Nothing in the repo addresses (a)/(b) — those are honest limitations to state.

### Gaps
- Exact percentages from Maxwell et al. Part 1 (e.g., share reporting confusion matrices) could not be read (403).
- Stehman (e.g. Stehman & Foody 2019, "Key issues in rigorous accuracy assessment of land cover products", RSE) and
  Foody's papers on reporting/CI were not reached within the call budget.
- Code-release / reproducibility statistics for RS DL papers: no source found in this session.

## 3. How do class definitions (legends) differ across benchmarks, and is this discussed as a problem for transfer and open-vocabulary evaluation?

### Takeaway
Legend harmonisation is a long-standing land-cover mapping problem (LCCS-based semantic translation, consensus maps,
class merging), but I found no paper that treats inconsistent benchmark legends as a measured problem for
open-vocabulary segmentation evaluation. Dataset builders routinely merge classes ad hoc.

### Cited Findings
- Multi-nomenclature translation is described as important "for fusion, harmonization, comparison and updating of LULC
  maps", using the FAO LCCS framework to score semantic similarity between classes via shared attributes — [IJGIS 2022](https://informahealthcare.com/doi/full/10.1080/13658816.2022.2120996) [search snippet only].
- MOLCA (Remote Sensing 2023, 15:3774) builds a consensus benchmark from several high-resolution land-cover products
  with a nine-class legend chosen to match most global products — [MDPI](https://www.mdpi.com/2072-4292/15/15/3774) [search snippet only].
- BELDE (2026) collapses ESA WorldCover's 11 classes to 7 (wetland and moss/lichen → grassland; mangroves → tree cover;
  snow/ice → barren) because some are rare or indistinguishable in RGB — [arXiv 2606.20909](https://arxiv.org/pdf/2606.20909) [search snippet only].
- HieraRS/TransLU: transfer of LCLU models across tasks with heterogeneous label hierarchies — [arXiv 2507.08741](https://arxiv.org/pdf/2507.08741v3) [search snippet only].

### Inferences
- The project's own evidence (vocabulary is the largest lever; LoveDA `barren` synonyms +4.94; UAVid `tree` vs
  `vegetation`; the specialist panel losing because specialists' class definitions differ from the benchmark's; legend-
  swap test proposed in `prereg/predict_legend_swap.md`) is stronger, more quantitative evidence of legend mismatch in
  OVSS than anything found in the literature here. This looks like a real gap the paper can occupy, provided a fuller
  search (e.g. OVSS RS benchmarks such as SegEarth-OV's evaluation, GeoRSCLIP, OpenEarthMap's labelling rules) confirms it.
- Open-vocabulary evaluation silently assumes the class name specifies the annotator's definition; legend-harmonisation
  literature says names do not (LCCS uses attributes, not names).

### Gaps
- Dataset papers' own labelling rules (LoveDA, ISPRS, UAVid, OpenEarthMap, DeepGlobe, iSAID) were not read this session.
- CORINE-vs-other legend comparisons: not reached.
- No paper found that explicitly measures legend mismatch as an error source in open-vocabulary RS segmentation.

## 4. Proposed remedies in the literature

### Takeaway
Remedies split into two camps that answer different questions: spatial/block cross-validation and multiple
independent acquisitions for model generalisation (Kattenborn, Ploton, Meyer & Pebesma), and probability sampling with
design-based estimators for map accuracy (Olofsson, Wadoux, Stehman). Rolf (2023) and Kattenborn (2022) both say the
choice depends on the claim being made.

### Cited Findings
- Kattenborn et al. 2022: use spatial (block) cross-validation, e.g. each site a block, and multiple independent
  acquisitions; also cite buffering and the blockCV package (Valavi et al. 2018) — [KIT PDF](https://publikationen.bibliothek.kit.edu/1000156879/150437966)
- Wadoux et al. 2021: probability sampling + design-based inference for map accuracy — [WUR](https://research.wur.nl/en/publications/spatial-cross-validation-is-not-the-right-way-to-evaluate-map-acc/)
- Olofsson et al. 2014: the sampling/response/analysis good-practice protocol with CIs — [ADS](https://ui.adsabs.harvard.edu/abs/2014RSEnv.148...42O)
- Rolf 2023: probability-sampled evaluation sets, model-card-style reporting, spatial uncertainty, areas of
  applicability, sub-region reporting — [ar5iv](https://ar5iv.labs.arxiv.org/html/2303.18087)
- Meyer & Pebesma 2021: area of applicability with a dissimilarity index — [arXiv 2005.07939](https://arxiv.org/abs/2005.07939)
- Maxwell et al. 2021 Part 2: RS-consistent, population-estimate-capable assessment — [MDPI](https://www2.mdpi.com/2072-4292/13/13/2591)
- Label-noise detection/filtering (Kröber et al. 2026) — [arXiv 2603.16835](https://arxiv.org/abs/2603.16835)

### Inferences
- For an audit of few-label OVSS: report generalisation claims under block/region splits (our G3 LoveDA-region result
  is such a test) and state that test-split mIoU is not a design-based map-accuracy estimate.

### Gaps
- Benchmark suites for RS (e.g. GEO-Bench, NeurIPS D&B 2023; PANGAEA 2024) and their protocol critiques were not read.
- mIoU metric critiques (sensitivity to rare/background classes, ISPRS clutter exclusion conventions) — no source read
  in this session.
- Reproducibility / code-release statistics for RS DL — not found.
