# Why three novelty rounds found no "never done" method, and the direction that follows (27 Nov 2026)

The user asked: "why can't you find a work no one did; think about that direction and do some work that changes the
whole semantic segmentation thinking." This file is the honest answer and a proposal. It is not a pre-registration.

## 1. Why the search kept failing (our own fault, not bad luck)

1. **We searched in method space around a popular model.** SAM 3 came out in Nov 2025. Every knob on it has been
   turned by someone within months: prompts (Heo & Park, M2C), synonyms (CoCo-SAM3), label-weighted words
   (ConceptBank), fine-tuning (Blushtein-Livnon, SAM3-LoRA), tags (TAG), exemplars (three few-shot papers), concept maps
   (PCM). With one 16 GB GPU we lose any race in that space.
2. **Our candidates were arithmetic on SAM 3's score maps, and our own records say the score maps have little room.**
   - Stage 0 C1: a probe adds +0.51 / +1.03.
   - VOCAB_CALIBRATION: +0.25.
   - Label-free thresholds: closed; source-trained combiners: worse on 5 of 5.
   - So each new score-map idea was predicted to fail by us and likely to be published by others.
3. **"Never done" cannot be verified**, only "not found in N searches". A claim that survives review is a *question*
   nobody has asked, answered with a measurement that needs our apparatus. A new knob does not survive.

## 2. What our records already say, read together

Each line is a closed, recorded result (CLAUDE.md §5–6):

| record | what it shows |
|---|---|
| idea 1 diagnosis | dataset × class identity explains ~75% of the variance of the local-precision curve, the backbone ~2% |
| label-free calibration (5 estimators), Stage 0 C2, combiner X5, cross-dataset student, RSKT-Seg | what is learned on one dataset's labels does not carry to another |
| G3, and FT with labels from one region (R1 ⛔) | it does not even carry between regions of **one** dataset, for thresholds, for the network and for fine-tuning |
| vocabulary | the largest lever, and no rule picks it (the same rule gives UAVid +3.53, Potsdam −2.71) |
| price list | a typical published step is worth a handful of labelled tiles; hand choices (one word, a threshold) are worth more than most methods |
| zero-label self-training | about +1, far below 200 tiles; the information is not in the unlabelled images |
| ConceptBank's own table | its SAM 3 with class names only: LoveDA 35.6; SegEarth-OV3 (hand-rewritten names and per-dataset threshold): 47.4. About 12 points are typed in by people who looked at the benchmark |

**Reading.** The model already *sees* most things. What is missing at test time is the **specification**: where this
benchmark's annotators put each class boundary (is a greenhouse agricultural? is a parking lot road? is a lawn
"low vegetation"?). That information:
- is local (it fails between regions);
- is not in the images (self-training);
- is not in the class name (vocabulary has no rule);
- is what labelled tiles, hand-rewritten names and hand-set thresholds all transmit.

"Open-vocabulary" methods report zero labels while receiving specification through hand choices.

This is a **reframing claim, not a method**: *open-vocabulary segmentation is limited by specification, not by
recognition.* If it holds, it changes how the field should compare methods: at equal **specification** (labels, words
and thresholds all counted), not at "zero labels".

## 3. The decisive experiment it needs (not run; needs a pre-registration and the user's go-ahead)

The claim stays a reading of many closed results until one controlled test separates specification from recognition
**on the same pixels**.

**Legend-swap test.**
1. **Same images, same visual content, a changed convention.** Re-label ground truth by deterministic,
   plausible-convention merges that a different agency could have used:
   - LoveDA: vegetation = forest ∪ agricultural; built-up = building ∪ road;
   - Potsdam: vegetation = grass ∪ tree; paved = road ∪ car.
   Nothing visual changes; only the specification does.
2. **Three ways to tell the model the new convention**, each priced in labelled tiles on that legend:
   - (a) the merged **name only** ("vegetation"): one new SAM 3 query, minutes of GPU;
   - (b) a **one-line definition** ("forest or agricultural"): max over the existing word channels, CPU;
   - (c) **k labelled tiles** of the new legend (levers; FT where affordable).
3. **Measures:**
   - the specification gap, (b) − (a), per perturbation;
   - the price of a definition: the k at which (c) reaches (b);
   - the share of the original legend's 25-tile gain that a written definition recovers. For this, the datasets'
     published class definitions (LoveDA paper, ISPRS guideline) must be read first.
     **Read 28 Nov:** LoveDA defines no class beyond its name (paper v6 and README); the ISPRS pages return 404; only
     UAVid (Sec. 2.4) publishes definitions with exclusions. See `prereg/predict_definition_queries.md` §2.
4. **Predictions the thesis makes (falsifiable):**
   - the name-only arm loses most on merges whose name does not determine membership;
   - a one-line definition recovers most of it;
   - a definition costs no more than a handful of tiles, and that price varies less across perturbations than the
     visual difficulty of the classes does.
   - If (a) ≈ (b) everywhere, the thesis is wrong: the model reads conventions from names, and specification is not the
     bottleneck.

**Prior work checked (27 Nov, two searches; summaries only):**
- TACS (taxonomy-adaptive domain adaptation, trained on a source with a few target labels for changed classes);
- Šarić et al., ICCVW 2025, "What Holds Back Open-Vocabulary Segmentation?" (oracle components on natural-image
  panoptic segmentation: region classification and mask proposals);
- label-error estimation (arXiv 2307.05080);
- ConceptBank and GR-CoT (class definitions from documents or LLMs, as a method, not priced).

No study was found that prices a written specification against labelled tiles on the same pixels. Šarić et al. must
be read in full before any claim, since it is the closest "what limits OVSS" analysis.

**Cost:**
- GPU: about 4–8 new word queries per dataset over all tiles, about 10–20 min each, after the current queue;
- CPU: the rest, using the recorded caches, levers and scorers. It reuses the existing apparatus (word cache,
  `prompt_stageb.py` arms, scene intervals).

**Closed results that bear on it:**
- VOCAB_CALIBRATION, where label-chosen synonyms are worth little on LoveDA, is consistent with the thesis: synonyms
  are not definitions.
- Joint query: a list of names is not read as "any of these". This predicts arm (a) fails for merges, which is part of
  the thesis, not against it.

Neither predicts the experiment's failure.

## 4. What would come out, if it holds

1. A protocol: report OVSS at **equal specification**, counting every hand-set word, threshold and label. Our price
   list is the instrument.
2. A measured exchange rate: one written definition = k labelled tiles.
3. A recommendation that benchmarks ship their annotation definitions as part of the vocabulary.

This turns the audit and equal-label papers into one argument: labels, words and thresholds are all specification,
priced in one unit.
