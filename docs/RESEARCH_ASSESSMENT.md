# Research assessment (10 Nov 2026)

Written by the new research session after reading `docs/HANDOFF.md`, `CLAUDE.md`, `docs/PROJECT_HISTORY.md`,
`docs/PRIOR_ART_PROMPTS.md`, `paper_audit/main.tex`, the results files named below, and a literature search of
10 Nov 2026. No experiment was run for this file. Stage C was still running while it was written.

**Terms used below.**
- *Land-cover mIoU*: the mean IoU over the real classes, with the catch-all class (LoveDA `background`, Potsdam
  `clutter`) left out. *Full mIoU* includes it. Every number says which one it is.
- *A / B / C*: SAM 3 (SegEarth-OV3) at the published threshold / with one threshold per class / with one threshold and
  one scale per class. B and C are fitted on labelled tiles; no weights are trained.
- *Student*: a SegFormer-B2 trained from ImageNet weights on the same labelled tiles. *Fusion*: the student's
  log-probabilities added to SAM 3's log-scores with one weight α per dataset.

## 0. Verdict in one screen

1. **The project's real contribution is an analysis, not a method.** It has two parts that nobody else has measured:
   the price list (what a published method step is worth in labelled tiles) and the equal-label comparison (what the
   same few labels buy as thresholds, scales, learned prompts, a student, or fusion).
2. **Every method-shaped piece is prior art**: per-class thresholds, the per-class scale, learned SAM 3 prompts,
   student fusion, context across windows. A reviewer at a strong venue will repeat review point R1 for any paper
   that presents one of them as the contribution.
3. **200 labelled tiles is not few.** At 200 tiles a SegFormer-B2 student beats calibrated SAM 3 on all five datasets.
   Claims about a foundation model's value have to be made at 5 to 25 tiles, or in a cheaper label unit.
4. **Integrating models is possible and partly measured.** Two forms were tested and added little or failed; the form
   your guide asked about (per-class weights, external specialist models) is untested. It deserves one ceiling test.
5. **I do not see, today, a method with real novelty that our measurements justify.** I see two method candidates
   that each deserve one cheap ceiling test, and one analysis paper that is already most of the way there.
   My recommendation is in section 5.

## 1. What we have shown, and where each claim lives

| # | claim | key numbers | source |
|---|---|---|---|
| 1 | Our SegEarth-OV3 runs reproduce the published baseline. | LoveDA 47.38 vs 47.4, Potsdam 57.83 vs 57.8, Vaihingen 60.76 vs 60.8 (full mIoU). UAVid is +2.16 above, unexplained. | `BASELINE_NUMBERS.md` |
| 2 | One threshold per class and one scale per class, fitted on about 200 labelled tiles, raise SAM 3 on five datasets, verified by the unmodified evaluator. | Threshold: LoveDA +1.18, Potsdam +0.75, UAVid +1.34, DLRSD +2.37. Scale: +1.16 / +4.92 / +5.89 (+3.22 once a bad prompt word is fixed) / +5.84 (mIoU as recorded). | `PROGRESS_SINCE_LEVERS.md`, `HOW_THE_FIT_WORKS.md` |
| 3 | The best threshold sits where local precision equals IoU/(1+IoU). This holds on 6 of 7 score caches and explains why label-free rules fail: they use aggregate precision, which misses the target by 5.2 to 29.8 times. | Four label-free estimators of the curve reach 0.111 to 0.529; ±0.05 is needed. | `THRESHOLD_LAW_RESULTS.md`, `PROGRESS_SINCE_LEVERS.md` §⑨ |
| 4 | The labels cannot be removed. Five routes fail, each with a measured reason. | Own scores (above). Transfer from another region: beats copying on 0 of 8 pairs. Agreement of three pipelines: errors correlated, φ +0.16 to +0.42. Learned from other benchmarks: curve error 0.18 to 0.22. Per-pixel probe on score maps: +0.51 / +1.03 / −0.13 / +1.92 / +0.05 over hindsight thresholds. | `LABEL_SHIFT_RESULTS.md`, `AGREEMENT_RESULTS.md`, `results/amortcal/SCORECARD.md`, `results/stage0/SCORECARD.md` |
| 5 | **The price list.** Most published method steps are matched by giving the older method a few labelled tiles of per-class thresholds. | 17 of 22 positive steps are reached within 200 tiles; median 5 tiles among those reached, 12 over all 22. The change of backbone to SAM 3 is not reached on any dataset. | `CALIB_DRAWS_RESULTS.md`, `B50_TRAINSPLIT_RESULTS.md`, `LABEL_VALUE_RESULTS.md` |
| 6 | Three label-free choices that papers do not report are each worth more than 200 tiles. | Real neighbourhood: Potsdam +5.04, Vaihingen +3.51. One prompt word on UAVid: +4.30 (land-cover). | `PRICE_LIST_RESULTS.md` |
| 7 | With equal calibration, the order of the CLIP methods survives and no 2026 challenger keeps a resolved land-cover lead. | Kendall +0.81 to +1.00 on five datasets. ProC-SAM3 −0.42 / −0.27. ConInfer at its published batch keeps +1.60 on Potsdam, interval [−0.28, +3.47]. | `prereg/predict_realistic_eval.md` (outcome), `AUDIT_PROCSAM3_RESULTS.md`, `AUDIT_CONINFER_RESULTS.md`, `B50_TRAINSPLIT_RESULTS.md` |
| 8 | The real orthophoto around a tile helps SAM 3 without labels, but not everywhere, and it carries a hazard. | Potsdam +4.25, Vaihingen +2.82 (full, evaluator). LoveDA: +0.67 not significant on land-cover, −2.26 full. A grass-rich surround paints +8.43 points of false grass. | `CONTEXT_PADDING_RESULTS.md`, `SPILLOVER_RESULTS.md` |
| 9 | A transductive method's score depends on batch size and order. | ConInfer batch 50 vs 8: +2.80 / +3.19. The sorted order beats all 23 random orders (LoveDA +1.60). | `B50_TRAINSPLIT_RESULTS.md`, `results/batchperm/SCORECARD.md` |
| 10 | Tiles are not independent. | Design effect 3.23 to 8.24. 7 of 26 tile-significant steps lose significance when scenes are the unit. | `RESOLVABILITY_RESULTS.md`, `CALIB_DRAWS_RESULTS.md` |
| 11 | On real 4 m imagery SAM 3 trails a CLIP pipeline even after equal calibration. | GID: −5.82 [−9.21, −2.43] land-cover. `farmland` −14.5, unmoved by calibration. | `GID_RESULTS.md` |
| 12 | The scale is not class-prior correction. | Scale minus fitted logit adjustment: +0.21 to +6.65. | `results/logit_adjust/SCORECARD.md` |
| 13 | **The same 200 labels are worth more as training data.** A student beats calibrated SAM 3; fusion beats both; the foundation model is worth most when labels are fewest. | Student alone vs C: Potsdam +7.12, Vaihingen +5.94, LoveDA +10.78. Fusion: +9.18 / +7.80 / +11.59 (land-cover). The student overtakes at 50 to 100 tiles (Potsdam, Vaihingen), 100 to 200 (LoveDA), 25 to 50 (DLRSD). | `STUDENT_RESULTS.md` |
| 14 | Learned prompts on frozen SAM 3 beat both fitted parameter sets at 25 tiles on 3 of 5 datasets and do not harm classes that were never labelled. | L_B − P_C at 25 tiles: LoveDA +1.25, Potsdam −1.51, Vaihingen +1.94, UAVid +0.51 (interval spans 0), DLRSD +1.47 (land-cover). | `results/promptb/SCORECARD.md` |
| 15 | Attention to neighbouring tiles inside the encoder gives about +1.2 to +1.5, but another image's tiles do as well. | k − a: LoveDA +1.15, Potsdam +1.52, Vaihingen +1.29 (land-cover). K3 failed on 0 of 3. | `results/xtile/SCORECARD.md` |
| 16 | Stage C (prompts against a student at equal labels) is running. Only its ceiling check is known. | Room for learned prompts inside fusion, draw 0, 25 tiles, hindsight α: LoveDA −0.80, Potsdam +1.57, Vaihingen +0.84, UAVid +1.64, DLRSD +0.94. | `~/logs/promptc.log` (not yet committed; not a result until the scorecard is generated) |

Two regularities run through all sixteen rows. I rely on them in section 4.
- **Changing the decision on SAM 3's own scores is exhausted.** The scale sits within 0.006 of the best possible
  ratio on the pairs that matter (`ERROR_CEILINGS_RESULTS.md` §3), and a per-pixel probe finds almost nothing more
  (row 4). What still pays is **new evidence**: a student, learned prompts, the real neighbourhood.
- **Nothing fitted in one place works in another.** Thresholds, words, prompts and students all fail to transfer
  across domains (rows 4 and 14; `STUDENT_RESULTS.md`, cross-dataset student: 28.26 against SAM 3's 47.68 on LoveDA).

## 2. Novelty: what is new, what is prior art, what a reviewer would say

**How the literature was checked.** "Read" means the full text was read (by an earlier session, or fetched and read
on 10 Nov). "Partly read" means a fetch tool returned part of the text verbatim and summarised the rest. "Abstract
only" and "not read" mean what they say. **Nothing marked "not read" or "abstract only" may be cited in a paper until
it has been read.**

| our piece | new? | closest prior work (how well I know it) | what a strong-venue reviewer would say |
|---|---|---|---|
| One threshold per class | No | Lipton et al. 2014 (cited in the paper). | "Textbook." This is review point R1 and it stands. |
| One scale per class | No | Vector scaling (Guo et al. 2017), cost-sensitive argmax. A theory lead: Narasimhan et al., ICML 2015, on classifiers that are optimal for ratio-type metrics (abstract only; **not read**). If it says what I expect, it explains *why* a weighted argmax is the right form for mIoU, which is half of review point R4. | "A heuristic with inconsistent gains." We still cannot predict when it pays (the opportunity rule failed). |
| The threshold condition | Partly | It is Lipton's result in IoU form. What is ours: showing it holds on uncalibrated open-vocabulary scores, and using it to explain twelve failed label-free rules. | "A neat diagnostic; a small piece of theory." A supporting section, not a headline. |
| **The price list** (a step's value in labelled tiles) | **Yes, as a measurement** | Pricing in data has precedents: Hernandez et al. 2021 (cited); Le Scao and Rush, NAACL 2021, "How many data points is a prompt worth?" (**not read**, not in `refs.bib`, must be read and cited). Vödisch et al. 2025, "A good foundation is worth many labels" (partly read): no price and no break-even budget despite the title. | "Memorable and useful. But the price depends on the benchmark, uses one lever, and holds only for labels from the evaluated distribution." All three limits are already stated in the paper. The idea of the unit is not new; applying it to published method steps is. |
| The audit of six unreported choices | **Yes, as a package** | The genre is established (Oliver 2018, Musgrave 2020, DomainBed, TTAB, StatA: all cited). Hajimiri et al., WACV 2025, already argue a training-free method should have no validation set to tune on (search snippet only; **not read**). OVEarth-Bench, arXiv 2607.27278 (partly read): a zero-shot benchmark of 49 models; it does not study thresholds, label budgets, the statistical unit or tile context. | "Careful and honest. Is it more than a remote-sensing reproducibility study?" It fits an evaluation track or a strong journal better than a methods track. |
| Context from the real orthophoto | Partly | Overlap-tile (Ronneberger 2015), Lim et al. 2026, GLA-CLIP, OV-Stitcher (recorded in `CLAUDE.md` §3). Ours: context from outside the benchmark image, and the measured spillover hazard. | "Known mechanism; two datasets of one sensor family." The hazard measurement is the new part. |
| Cross-tile attention | No | GLA-CLIP, OV-Stitcher. Since unrelated tiles help as much as true neighbours, the gain may be the "register token" effect known for vision transformers (Darcet et al., ICLR 2024; from memory, **not read**). | "Prior art, and your own control says it is not context." |
| Learned SAM 3 prompts | No | M2C and Heo and Park (read; `docs/PRIOR_ART_PROMPTS.md`). ConceptBank, arXiv 2602.06333 (partly read; already in `RESEARCH_DIRECTION_AUDIT.md`): builds target-specific SAM 3 text embeddings from the labelled training split with no gradient steps; reports LoveDA 49.4, Potsdam 60.5, Vaihingen 63.0 against vanilla SAM 3. ELFSS-AR, arXiv 2607.29278 (partly read; **new to this repo**): frozen SAM 3, 1 or 5 support masks per class, Potsdam 52.35 / 59.34, Vaihingen 55.44 / 61.33; its table has no SegEarth-OV3 row. | "Published three times in 2026." |
| Student fusion | No | FoMA, CVPRW 2024 (recorded in `STUDENT_RESULTS.md`). | "Known that a supervised network wins with enough labels." |
| **The equal-label comparison** (thresholds, scales, prompts, student, fusion on the same tiles; label curve; scene intervals; never-labelled classes; break-even budget) | **Yes** | None of the five label-using SAM 3 papers above fits thresholds or trains a network on the same labels (Heo and Park and M2C: read; ConceptBank, ELFSS-AR, ConceptSeg: partly read). A search for "break-even label budget, foundation model vs supervised, remote sensing" found no such study. | "This is the question I would have asked each of those papers." It is the strongest thing we have, and it is an analysis. |

**One observation from this search that supports the analysis line.** ConceptBank's remote-sensing numbers (49.4 /
60.5 / 63.0, full mIoU, using the labelled training split) are in the same range as SegEarth-OV3 with our two
textbook parameter sets fitted on 200 tiles (48.73 / 62.30 / 62.36, full mIoU, `STUDENT_RESULTS.md`, evaluator-verified
table). The tiles and protocols differ, so this is **not a comparison**. It is the reason an equal-label audit of
these methods would be informative.

## 3. The guide's two questions

### 3.1 "Is 200 labelled images few?"

**No.** Four reasons, each from our own records.

1. **By the field's convention.** Few-shot segmentation means 1 to 10 labelled masks per class: Heo and Park use 1, 5
   and 10; M2C 1, 5 and 10; ELFSS-AR 1 and 5.
2. **By our own break-even.** A student trained on the same tiles overtakes calibrated SAM 3 at 50 to 100 tiles on
   Potsdam and Vaihingen, 100 to 200 on LoveDA and 25 to 50 on DLRSD. At 200 tiles it is ahead by +5.94 to +10.78
   land-cover (`STUDENT_RESULTS.md`). So 200 is past the point where an open-vocabulary model is the best use of the
   labels. I propose this as our working definition: **a budget is "few" while the frozen foundation model is still
   worth more than a network trained on the same labels.** On our datasets that is about 25 tiles or fewer.
3. **In proportion to the benchmarks.** 200 tiles equal 12% of LoveDA's 1,669 validation tiles, 10% of Potsdam's
   2,016 evaluation tiles and half of Vaihingen's 398.
4. **What happens at truly few labels.** With 5 tiles, refitting the thresholds makes SAM 3 *worse* than its published
   setting on LoveDA (−2.33), Potsdam (−1.42) and DLRSD (−5.83). Learned prompts at the published threshold help on
   Potsdam (+4.68), Vaihingen (+3.43) and UAVid (+8.02), not on LoveDA (−0.68, interval spans 0) or DLRSD (+0.78,
   spans 0) (`results/promptb/SCORECARD.md`, land-cover).

**What follows for the paper.** Call 200 tiles "a modest labelled set", never "few". Put the 5- and 25-tile results
first. Also, a tile is a poor unit of labelling effort: on LoveDA the student's curve follows the number of *scenes*,
not tiles, and tiles of one scene are strongly correlated (design effect 3.23 to 8.24). Section 4, direction B, asks
whether the budget can be counted in clicks.

### 3.2 "Can you integrate models (Building SAM, Road SAM, Field SAM)?"

**Yes, mechanically. Whether it pays is partly measured and partly open.**

What is already measured:

| form of integration | result | source |
|---|---|---|
| SAM 3 + a student trained on the target tiles, one weight per dataset | Works: the best arm everywhere, never below calibrated SAM 3. | `STUDENT_RESULTS.md` |
| Per-pixel weighting by each model's confidence | Adds +0.03 to +0.22. | `prereg/predict_adaptive_fusion.md`, outcome |
| Choosing the model per tile | Failed (below plain fusion on all four datasets), although a per-tile oracle is worth +2.36 on Potsdam and +5.76 on DLRSD. | same |
| Per-class weights between SAM 3's own two heads | Null (+0.04 / +0.22): one head wins almost every pixel. | `HEAD_FUSION_RESULTS.md` |
| A network trained on other datasets, zero target labels | Failed: even the best weight chosen with hindsight is 0. | `STUDENT_RESULTS.md`, cross-dataset section |

What is **not** measured, and is the guide's actual question:

- **One weight per class** between SAM 3 and the student. There is evidence of room: with one weight, UAVid `road`
  gains +8.98 while `human` loses −3.03; on DLRSD the student alone (68.53) beats fusion (68.01).
- **External specialist models** for single classes. Our error analysis says where they could matter
  (`ERROR_CEILINGS_RESULTS.md`): after calibration the largest remaining confusions are between vegetation classes
  (grass and tree: 6.1% of real pixels on Potsdam, 5.5% on Vaihingen) and around `agricultural` on LoveDA; pairs that
  involve buildings or roads are 2.3% or less. On GID, `farmland` is where SAM 3 loses (−14.5). So a field specialist
  has the most room, and building or road specialists probably little.

Prior work: integration as an idea is not new. Das and Saha (poster at an ICML 2026 affinity event) describe a
language-model parser and an orchestrator that route between specialised segmentation models and an open-vocabulary
agent (abstract only; the full text sits behind a browser check on OpenReview that I could not pass, so **please send
me the PDF**). ReSeg-CLIP ensembles remote-sensing CLIP variants (cited in `paper_audit/main.tex`); UGDMoE routes experts inside a
decoder (read in full, `CLAUDE.md` §6). What I did not find is a *measured rule* for when a specialist should
override an open-vocabulary model at zero or few labels.

My answer to the guide: it is worth one ceiling test (direction A below), run before anything is built.

## 4. Three candidate directions

For each: the closed results that predict failure (the rule in `CLAUDE.md` §1), the ceiling experiment to run first,
the GPU cost, and the result that would make it publishable. Costs are my estimates; each would be measured with a dry
run before the full run.

### Direction A: per-class integration of specialist models (the guide's suggestion; a method candidate)

**Idea.** Keep SAM 3 for the open vocabulary. For the few classes where a public specialist exists (fields, buildings,
roads), let the specialist decide that class under a fixed rule with no fitted parameter.

**Closed results that predict failure (five; the pre-registration must answer each):**
1. The cross-dataset student: evidence trained elsewhere added nothing on LoveDA, even with hindsight.
2. Per-class head fusion was null, and per-tile switching failed although its ceiling was real.
3. On DLRSD the calibration tiles could not tell that the student alone was better (they chose fusion in 6 of 6 runs).
4. Scores from different models are not comparable without labels: every label-free calibration route is closed.
5. The error analysis leaves little room for building and road specialists.

**What is different this time.** Specialists are large supervised models trained on far more data than our 5,127-tile
cross-dataset student, and each brings new evidence for one class. The test targets the classes where SAM 3 measurably
fails (`farmland` on GID, `agricultural` on LoveDA), and the rule has nothing to fit.

**Ceiling first.**
- A0 (CPU, under 1 hour, recorded score caches): for each candidate class, replace SAM 3's decision for that class by
  the ground truth and read the land-cover gain. This is the most a perfect specialist could add.
- A1 (GPU, about 6 hours plus a day of setup in separate environments, never `segov3`): run two or three public
  specialists as released on our evaluation tiles. Compare each one's IoU for its class with SAM 3's, both at their
  best threshold with hindsight, then compose with hindsight.
- **Stop** unless the hindsight composition gains at least +2.0 land-cover on at least 2 datasets with a scene interval
  above 0.

**Cost.** A0: none. A1: about 6 GPU hours. A full study with a label curve: about 20 to 30 GPU hours.

**Publishable if** a zero-target-label rule gains at least +2 land-cover on at least 3 datasets with scene intervals
above 0, still adds on top of student fusion at 25 tiles, and does not harm the other classes.
**Reviewer risk:** "engineering". The paper would need the rule for *when* a specialist beats the generalist.
**My expectation, stated so it can be wrong:** A0 shows real room only for `agricultural`/`farmland`; A1 passes on at
most GID and LoveDA.

### Direction B: count the label budget in clicks, not tiles (answers "is 200 few?"; a method candidate)

**Idea.** Our own numbers say dense tiles waste labels: pixels within a tile and tiles within a scene are strongly
correlated. Spend the budget instead as single labelled points spread over many scenes, drawn by a known sampling
design (uniform, or stratified by the predicted class with the matching weights, as map-accuracy assessment in remote
sensing already does). Fit the thresholds and scales, then train prompts and a student, from those points.

**Closed results that predict failure (two):**
1. Click calibration failed its kill line: 300 clicks per class reached 80% of the dense fit on only 2 of 6 caches
   (`CLICK_CALIBRATION_RESULTS.md`).
2. With 5 or 25 dense tiles, refitted thresholds fall below the published setting on several datasets.

**What is different this time.** The click experiment failed for a measured reason that is not the clicks: it replaced
the class's true pixel count by an approximation (K = N(0)), which costs 0.72 to 2.80 mIoU held out. Where that
approximation was harmless, 300 clicks reached 96% and 102% of the dense fit. A design-weighted sample estimates the
whole confusion table directly, so the approximation is not needed. That file itself names the ceiling to run first.

**Ceiling first (B0: CPU only, about 2 to 3 hours, recorded caches, can run now while Stage C holds the GPU).**
- The ceiling named in the click file: clicks for the precision curve with the exact K.
- A direct weighted fit of both parameter sets from m labelled points, m = 100, 300, 1,000, 3,000, 10,000, over 10
  draws, against the dense fit on 25 and on 200 tiles.
- **Stop** unless 1,000 points or fewer reach 90% of the 200-tile gain on at least 4 of the 5 SAM 3 caches.

**Then (B1, GPU, about 10 to 15 hours, after Stage C).** Learned prompts and a student trained from the same points,
against their 25-dense-tile versions from Stages B and C.

**Publishable if** about 1,000 clicks match 200 dense tiles for calibration and match 25 dense tiles for prompts on at
least 4 of 5 datasets. The price list could then be stated in clicks. The time per click must be measured or taken from
a paper we have read (Bearman et al., ECCV 2016, is the usual source; **not read**).
**Reviewer risk:** "sub-sampling labels is not a method"; sparse supervision and design-based sampling are both
classical. Standalone novelty is low to moderate. Its value is that it answers review point R2 and the guide's first
question with numbers.
**My expectation:** B0 passes for thresholds and is uncertain for the scale, where rare classes need points.

### Direction C: the equal-label paper, "where should a small label budget go?" (analysis; the strongest line)

**Idea.** Finish what Stages B and C started and make it the paper's second half, beside the price list: for 5, 25
and 200 labelled tiles, on the same tiles, compare every published way of spending labels on a frozen SAM 3. Add the
absorption audit the repo already owes: Heo and Park's released code on our tiles and draws ("Stage D"), and ELFSS-AR
if its code is released. ConceptBank needs torch 2.9 and cannot run in `segov3` (`RESEARCH_DIRECTION_AUDIT.md`); it
would need its own environment or stays out.

**Closed results that predict failure.** None predict that the measurement fails. The risks are practical: released
code that does not reproduce its paper (ProC-SAM3 needed five repairs) and a verdict that is mixed.

**Gate first.** Reproduce Heo and Park's Table 1 at 5 shots on LoveDA (42.9) and Potsdam (64.6) with their code and
seeds. If that fails, stop and report it.

**Cost.** About one GPU day for Heo and Park at three shot counts, three seeds and four datasets, plus students on the
same shots. This estimate is rough.

**Publishable if** the gates pass, whichever way the verdict falls. Either "no published label-using adaptation of SAM 3
beats a small student fused with SAM 3 at equal labels" or "learned prompts survive at 5 to 10 shots, where a student
cannot be trained" is a clear, new statement.
**Reviewer risk:** "no new method"; scope limited to remote sensing.

## 5. Recommendation

1. **Make the analysis the paper** (direction C on top of the audit). It is the only line whose novelty I can defend
   against the literature I read, and Stages B and C have already paid for most of it.
2. **Do not start building a method yet.** Give directions A and B one ceiling test each. Both first steps are
   CPU-only and can run while Stage C holds the GPU. Build only what passes. If both fail, that is two more closed
   routes with measured reasons, and the paper stays an analysis.
3. **Order of work.**
   - Now (CPU): B0, then A0.
   - When Stage C prints `ALL_DONE`: read its generated scorecard before anything else, because C1 and C2 decide how
     learned prompts are worded in the paper.
   - Then the GPU goes to whichever of A1, B1 or Stage D the ceilings and Stage C justify. RSKT-Seg pricing stays
     queued behind them unless you prefer otherwise.
4. **The first pre-registration I would write: `prereg/predict_point_budget.md` (direction B, step B0).** Outline:
   - *Question:* can a design-based sample of labelled points replace 200 dense tiles for the two fitted parameter
     sets?
   - *Closed results and what is different:* as in section 4.
   - *Gates:* the dense arm reproduces the recorded threshold and scale gains of each cache; a weighted fit on the
     full sample equals the dense fit exactly.
   - *Arms:* dense 25 and 200 tiles; uniform points; points stratified by predicted class with design weights; the
     click estimator with the exact K.
   - *Predictions and bars:* as in section 4, fixed before the run, with the branch for each outcome.
   - *Self-test:* on synthetic caches, CPU, Python 3.11.
   - *Cost:* no GPU. It reads the recorded caches in `~/outputs` and writes nothing there.

**Three things I need from you.**
- Your choice among: (i) the plan above; (ii) direction A first, because the guide asked for it; (iii) analysis only,
  no method tests.
- The PDF of Das and Saha's orchestration paper, if you can open OpenReview in a browser.
- Disk: 16 GB is free now and `~/outputs/promptc` holds 14 GB of student checkpoints. Nothing is deleted without your
  approval; direction A's specialist weights would need a few GB.

## 6. What I could not verify

- Stage C is unfinished; row 16 quotes its log, not a scorecard.
- Das and Saha: abstract only. ConceptSeg, ConceptBank, ELFSS-AR, OVEarth-Bench and Vödisch et al.: partly read
  through a fetch tool (some tables came back as summaries, not verbatim text). OpenEarth-OVS44: abstract only.
- Narasimhan et al. 2015, Le Scao and Rush 2021, Bearman et al. 2016, Hajimiri et al. 2025, Darcet et al. 2024: known
  from abstracts, search snippets or memory. They are leads, not citations.
- I found no paper that prices method steps in labelled tiles, and no equal-label study of the kind in section 2. A
  search that finds nothing is weaker evidence than a paper read; the claim should be worded "we are not aware of".

## Sources for the literature search (10 Nov 2026)

- https://arxiv.org/abs/2607.25563 (Heo and Park)
- https://arxiv.org/abs/2606.26711 (M2C)
- https://arxiv.org/abs/2602.06333 (ConceptBank)
- https://arxiv.org/abs/2607.29278 (ELFSS-AR)
- https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2026.1922826/full (ConceptSeg)
- https://arxiv.org/abs/2607.27278 (OVEarth-Bench)
- https://arxiv.org/abs/2610.29642 (OpenEarth-OVS44)
- https://arxiv.org/abs/2405.19035 (Vödisch et al., label-efficient panoptic segmentation)
- https://icml.cc/virtual/2026/78284 (Das and Saha, orchestration)
- https://arxiv.org/abs/2607.19069 (Delineate Anything v2, a field-delineation model; abstract only)
- https://arxiv.org/abs/2403.16051 (SAM-Road; abstract only)
- https://aclanthology.org/2021.naacl-main.208 (Le Scao and Rush)
- https://proceedings.mlr.press/v37/narasimhanb15.html (Narasimhan et al.)
- https://arxiv.org/abs/1506.02106 (Bearman et al.)

---

## Addendum, 11 Nov 2026: Das and Saha read in full; what it changes for direction A

**Read in full (PDF supplied by the user, 5 pages):** R. K. Das and S. Saha, "Bridging Fixed and Open-Vocabulary
Segmentation in Remote Sensing via AI Orchestration", ICML 2026 GlobalSouthML Workshop.

What the paper does:
- A language model (LLaMA 2, in-context) parses a prompt to a class. If the class is one of three known ones
  (landslide, building, water) the image goes to a ResNet U-Net trained for that class; otherwise to OWLv2; an
  irrelevant prompt returns nothing. Routing is by class name only.
- Evidence: one table. Each U-Net is tested on samples of its own training dataset (Bijie Landslide 70, WHU Building
  120, GLH-Water 300 samples): IoU 0.797 / 0.858 / 0.901, against OWLv2 0.101 / 0.236 / 0.496. Parser and routing are
  described qualitatively.

What it does not do:
- no multi-class map (one binary mask per prompt), no standard open-vocabulary benchmark;
- no strong open-vocabulary baseline (OWLv2 is a detector; no SAM 3, no SegEarth-OV3);
- no test of a specialist outside its training dataset;
- no test of its premise that a specialist wins for every known class, and no rule other than the class name;
- no labels-used accounting.

Consequences:
- **"Integrate specialists with an open-vocabulary model, routed by class" is published. It cannot be our
  contribution sentence.**
- The paper's premise is untested where it matters. Step A0 (`results/specialist/SCORECARD.md`) shows that inside a
  multi-class map a specialist loses unless its IoU on our tiles exceeds SAM 3's own (building: 0.64–0.92 across our
  five datasets), and that an imperfect specialist lowers the other classes. Whether released specialists clear
  that bar out of their training domain is the open, testable question (step A1).
- O2 ⛔ corrects this document: on LoveDA `forest`, not `agricultural`, has the most room.

Specialist availability (search 11 Nov; model cards read, papers NOT yet read, so nothing here is citable yet):
- tree cover: Restor TCD SegFormer models (OAM-TCD, arXiv 2407.11743; 10 cm/px aerial, binary tree / no tree). They
  load with `transformers`, which conda env `rs` already has, so no installation. The model cards give no accuracy
  numbers in text and warn that other resolutions "may not be reliable".
- field: the Fields of The World models found take Sentinel-2 or PlanetScope input (search snippets only). They do
  not apply to our 0.3 m RGB tiles. No field specialist is available for A1 as things stand.
- building, road, water: no released model with an out-of-domain evaluation identified yet.
- New lead, unread: arXiv 2607.09583 (SAM 3 zero-shot and one-shot evaluation in remote sensing).
