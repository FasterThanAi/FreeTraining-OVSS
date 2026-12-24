# What our five benchmarks publish as class definitions (sources read 28–29 Nov 2026)

This is the source gate G-src of `prereg/predict_definition_queries.md` §2. Quotes are verbatim and short; full
sources are listed.

## Result

| dataset | classes with a written definition beyond the name | source |
|---|---|---|
| UAVid | **8 of 8**, with exclusions | Lyu et al., ISPRS J. 2020, arXiv 1810.10438v2, Sec. 2.4 |
| Potsdam, Vaihingen | **1 of 6**: only clutter/background (the catch-all) | ISPRS "Semantic Labeling" page (2D contest, both datasets) |
| LoveDA | **0 of 7** ("barren" is not described at all) | Wang et al., arXiv 2110.08733 v6 (HTML), GitHub README |
| DLRSD | **0 of 17** | Shao et al., Remote Sens. 2018, 10, 964 (PDF text), dataset page |

- Under the pre-registered rule (a dataset joins if its source lists included or excluded nouns for ≥ 2 classes),
  **only UAVid qualifies.**
- So the definition-query test is a single-dataset pilot. No general claim is possible.
- **Descriptive finding (no GPU needed):** four of the five benchmarks most used for remote-sensing
  open-vocabulary segmentation publish no definition of any class that is scored as a land-cover class. Their
  "zero-label" results are specified by class names and the words methods rewrite by hand.

## UAVid (Sec. 2.4 "Class Definition and Statistical Analysis")

- building: "living houses, garages, skyscrapers, security booths, and buildings under construction." "Freestanding
  walls and fences are not included."
- road: "road or bridge surface that cars can run on legally." "Parking lots are not included."
- tree: "tall trees that have canopies and main trunks."
- low vegetation: "grass, bushes and shrubs."
- static car / moving car: "… including static [moving] buses, trucks, automobiles, and tractors." "Bicycles and
  motorcycles are not included."
- human: "pedestrians, bikers, and all other humans occupied by different activities."
- clutter: "all objects not belonging to any of the classes above."

Term file: `configs/definition_terms.json`.

## ISPRS Potsdam and Vaihingen

- Page: https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/semantic-labeling.aspx ("Last Change
  11-Nov-2024"). The old `/education/benchmarks/...` URLs return 404.
- "Six categories/classes have been defined": impervious surfaces, building, low vegetation, tree, car,
  clutter/background, with names and RGB codes only.
- Clutter/background: "includes water bodies (present in two images with part of a river)" "and other objects that
  look very different from everything else (e.g., containers, tennis courts, swimming pools)" "and that are usually
  not of interest in semantic object classification in urban scenes".
- The per-dataset pages (Potsdam, Vaihingen) add no class text. The Vaihingen class list there is an image.
- Rottensteiner et al. 2012 (ISPRS Annals I-3, 293–298; PDF text read) covers the urban object detection and 3D
  reconstruction task, not the 2D legend. Its reference is "roof outline polygons" for buildings and "circles
  approximating the crown outlines of all trees higher than 1.5 m" for trees. These are object-detection
  references, not the 2D label definitions.
- Not read: Gerke 2014 (technical report) and Rottensteiner et al. 2014 (ISPRS J.).

## LoveDA

- No class is defined. Appendix A.1: the types "were developed according to the 'Data Regulations and Collection
  Requirements for the General Survey of Geographical Conditions'", an external Chinese national standard.
- The paper's reference list does not cite that standard. No readable copy was found, so its title, code and
  definitions are unverified.
- The paper's only class descriptions are appearance notes, e.g. §3.3 "small-scale ponds and ditches are common in
  the rural scenes" (water), and §4.1 "The forest is easy to misclassify into agriculture".
- README: label ids only ("background – 1, building – 2, road – 3, water – 4, barren – 5, forest – 6,
  agriculture – 7").

## DLRSD

- Paper (published title "A Benchmark Dataset for Performance Evaluation of Multi-Label Remote Sensing Image
  Retrieval", Remote Sens. 2018, 10, 964; PDF text read), §3.1: images were segmented in eCognition 9.0 "into a
  number of semantically meaningful regions, and then each region was assigned one of 17 pre-defined class labels".
  It names the 17 classes and defines none.
- Dataset page (https://sites.google.com/view/zhouwx/dataset): the labels "are first constructed and defined in the
  multi-label RSIR archive" (Chaudhuri et al., IEEE TGRS 56(2), 2018).
- Not read: that paper (IEEE, paywalled). Whether it defines the classes, or only lists them, is unknown.
