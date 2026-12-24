# Build on the classes nobody labelled

**The 2025–2026 open-vocabulary segmentation papers for remote sensing share four gaps that a new method could still fix and publish, and the most promising one for this project is the open vocabulary after few-label adaptation: no remote-sensing paper that adapts SAM 3 (or SAM, SAM 2, or a DINO or CLIP model) on a few labels measures or protects the classes that were never labelled.** The other three are as follows. Class meaning enters every pipeline as a list of names, never as the legend's written definitions. Few-label adaptation can fall below the zero-shot model with nothing to guard against it. And no method decodes a hierarchical legend consistently. Two more gaps are shared by almost every paper but are poor targets for this project, because its own closed results predict that the obvious fixes fail. One is the catch-all class decided by a hand-set threshold per dataset. The other is the lack of any transfer across region, sensor or ground sampling distance (GSD). Four other directions are already crowded: prompt selection, competition between confusable classes, cost of large vocabularies, and SAR, multispectral and change inputs. The evidence base is ten SAM 3 methods, fifteen CLIP and MLLM methods and benchmarks, and twelve few-label adaptation papers. Almost every paper read in full has the never-labelled gap, and none fixes it in remote sensing. The project already holds the measurements a method paper on it needs, on all five benchmarks. Fine-tuned SAM 3 is its best use of 25 labelled tiles, and the same fine-tune costs the never-labelled classes 4.8 to 18.4 mIoU on four of five datasets. Its two remedies fixed in advance (free negatives and a soft anchor to the published scores) each close only part of that loss. Those two partial failures are themselves closed results that predict another loss-function remedy will fail. A method claim therefore needs a new source of information, not a new loss. The candidate is the legend's written definition of each never-labelled class, which the pending run `prereg/predict_spec_ft.md` (F1–F6) tests on UAVid. Until that run is scored, the honest paper is a measurement plus a recommendation, with a method only if F5 passes.

## Ten SAM 3 methods differ mostly in which words they query

The SAM 3 line of remote-sensing open-vocabulary segmentation is now about ten methods deep. All of them keep SAM 3 frozen, resize to 1008 px, and decide the catch-all class with a threshold or output rule set per dataset. SegEarth-OV3 says its thresholds are "slightly adjusted for each dataset to achieve roughly optimal performance" ([SegEarth-OV3](https://arxiv.org/abs/2512.08730)). PhraseSAM says it "tune[s] the background floor for each dataset" ([PhraseSAM](https://arxiv.org/abs/2611.36989)). ROSE-SAM3 keeps "dataset-specific decision thresholds" ([ROSE-SAM3](https://arxiv.org/abs/2611.28112)). CPR-SAM3's own documentation calls its per-benchmark output families "benchmark-specific settings, not a validated universal routing policy" ([CPR-SAM3](https://github.com/Libai247/CPR-SAM3)).

The methods' own ablations show where their gains come from. **Most of each gain comes from choosing the words that are queried, not from the decoder.** ROSE-SAM3's prompt search gives +2.6 of its +2.8 mean gain, and its instance–semantic fusion only +0.1 to +0.3 ([ROSE-SAM3](https://arxiv.org/abs/2611.28112)). ProC-SAM3's prompt construction alone moves the UDD5 / OpenEarthMap / LoveDA mean from 51.4 (class names) to 56.1 (constraint-guided). Open-ended MLLM prompts *lose* 7.3 points against plain class names ([ProC-SAM3](https://arxiv.org/abs/2606.21863)). In ProC-SAM3's released code, the "hybrid_strict" mode projects the MLLM's refined pool back onto the hand-written constraint file, so the final prompts are the hand-written `cls_*_exp.txt` lists ([qwen_agent.py](https://raw.githubusercontent.com/YanghuiSong/ProC-SAM3/main/core/qwen_agent.py)). The one method with a single global configuration is ActiveSAM, which calibrates on COCO and never tests remote sensing itself. In other papers' reproductions it scores 40.6 on Potsdam against SegEarth-OV3's 57.8 ([ProC-SAM3](https://arxiv.org/abs/2606.21863); [ActiveSAM](https://arxiv.org/abs/2606.16996)).

The CLIP and MLLM families share the same base assumption: a class is its name in a short template. RS-specific CLIPs are *worse* than general CLIP when used as the classifier. In SegEarth-OV, RemoteCLIP averages 23.9 against 30.6 for CLIP ([SegEarth-OV](https://arxiv.org/html/2410.01768)), and SCORE finds general CLIP better as the open-vocabulary classifier on every test set ([SCORE](https://arxiv.org/html/2507.12857)). On the few-label side, only one paper adapts a SAM 3 pipeline for multi-class land cover. That is Heo & Park's textual inversion on frozen SegEarth-OV3, and on LoveDA it falls *below* zero-shot at 1 and 5 shots (47.4 → 33.4 and 42.9 ± 3.7) ([Heo & Park](https://arxiv.org/html/2607.25563)). The other few-label papers use binary episodes, single objects or instance detection ([ViRefSAM](https://arxiv.org/html/2507.02294v1); [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564); [Dabaja & Celik](https://arxiv.org/html/2607.09583)).

The evaluation-accounting gaps documented earlier still apply under all of this, and they are not repeated here. Results come from single runs. Protocols drift under one benchmark name: ProC-SAM3 reproduces SegEarth-OV3 at 41.6 on LoveDA, against 47.4 elsewhere. And target labels enter uncounted through thresholds and vocabulary files ([earlier report](/home/priyanshu/fable-ovss/reports/Remote%20sensing%20segmentation%20research%20gaps.md)). This report covers only gaps that a method, rather than better reporting, could close.

## Seven shared gaps, ranked by what a new method could still claim

The ranking weighs four things:
- how many papers share the gap;
- whether any paper already fixes it;
- whether the project's closed results predict that the natural fix fails;
- whether the gap can be evaluated on LoveDA, Potsdam, Vaihingen, UAVid and DLRSD with one 16 GB GPU.

"Papers read" counts the ten SAM 3 methods, the fifteen CLIP/MLLM methods and benchmarks, and the twelve few-label papers in the notes. GLoP-SAM3 (TGRS 2026) could not be accessed.

| rank | gap | shared by | already fixed? | proposed fix | novelty risk | closed project results that predict failure |
|---|---|---|---|---|---|---|
| 1 | never-labelled classes after few-label adaptation: unmeasured, unprotected | every adaptation paper read in full; none measures it; Heo & Park leave 11 of 16 iSAID classes unenrolled and do not report them | in RS, no. In detection or natural images: DitHub, ZiRa, kNN-CLIP; class-incremental (MiB, PLOP) | fine-tune the labelled words with free negatives; specify each never-labelled class by its written definition; hold it to the published score | low as a measurement, medium-high as a mechanism | anchor A2 ⛔ and negatives N4 ⛔ predict that another loss term will not beat free negatives |
| 2 | class meaning given as names; legend definitions and exclusion-defined residual classes unused | 8 of 10 SAM 3 methods fully, 2 partly; most CLIP/MLLM methods | partly: PhraseSAM (definitions given to an LLM, not ablated), GR-CoT (MLLM-written "category standards"), ProC-SAM3 (hand constraint files) | turn written definitions into the member nouns SAM 3 can answer; test them against MLLM rewriting and against k labelled tiles | medium-high since PhraseSAM (27 Nov 2026) | NOT clauses M5 ⛔ and the joint query ⛔ predict that exclusion clauses and sentence-form definitions fail; "no rule picks the vocabulary" |
| 3 | adaptation falls below zero-shot with no guard | Heo & Park, FSS-SAM3, SegRAG, Blushtein-Livnon (both papers) | no | per-class, cross-fitted choice between the adapted and published model | medium (DitHub routing; fusion weight selection) | small-budget calibration hurts; α-fit fragility; region R1 ⛔ and G3 ⛔. The gate is least reliable exactly where it is needed |
| 4 | hierarchical legends (coarse parent, fine children) | 10 of 10 SAM 3 methods; exposed by OpenEarth-OVS44 | no open-vocabulary method; HieraRS is closed-set | fine-to-coarse union, plus a coarse gate on the children | medium (natural-image work unsearched) | the joint query predicts that a parent queried as a list fails; none of the five benchmarks is hierarchical |
| 5 | catch-all class and presence set by a hand threshold per dataset | 9 of 10 SAM 3 methods; GSNet, ConInfer, TSMNet, GR-CoT | partly: ActiveSAM (natural images; weak on RS), PhraseSAM background phrases | a residual class derived from the legend | medium | threshold law, Idea 1 ⛔, Stage 0 C1 ⛔, presence power null, joint query Q1 ⛔, combiner X9 ⛔: a label-free fix is closed |
| 6 | no region, sensor or GSD transfer | all SAM 3 methods; OpenEarth-OVS44, GSNet, Heo & Park | only one test: the PV paper, one class | adaptation that tracks the target's appearance | medium | G3 ⛔, region R1 ⛔ / R2, combiner X1 ⛔, Stage 0 C2 ⛔, Stage B X ⛔, GSD ladder (no general rule) |
| 7 | competition between confusable classes | 5 SAM 3 methods have it | yes, partly: CoCo-SAM3, PhraseSAM, ActiveSAM, DCR-SAM | — | high (crowded) | levers 3–5 null; co-occurrence prior dead; lever 2 is Menon et al.'s logit adjustment |

Sources for the table: [SegEarth-OV3](https://arxiv.org/abs/2512.08730), [ProC-SAM3](https://arxiv.org/abs/2606.21863), [PhraseSAM](https://arxiv.org/abs/2611.36989), [ActiveSAM](https://arxiv.org/abs/2606.16996), [CoCo-SAM3](https://arxiv.org/abs/2604.19648), [Heo & Park](https://arxiv.org/html/2607.25563), [OpenEarth-OVS44](https://arxiv.org/pdf/2610.29642), [GR-CoT](https://arxiv.org/html/2602.08206), [DitHub](https://arxiv.org/abs/2503.09271), [ZiRa](https://arxiv.org/abs/2403.01680). The project's own results are linked in the sections below.

### The open vocabulary after adaptation is the widest unmeasured gap

Few-label adaptation papers in remote sensing do one of two things. Some change shared weights and never test other words. The others keep the weights frozen and never report the classes they left alone. Blushtein-Livnon et al. unfreeze SAM 3's **text encoder and mask decoder**, the parts that carry every other word, and evaluate only the one target they fine-tuned. Their only sign of a cost is "reduced generalization" at 300 samples ([Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)). Their PV follow-up says it "focused on a single target category" ([PV paper](https://arxiv.org/html/2608.10801)). Heo & Park enrol only 5 of 16 iSAID classes and report only the 16-way mIoU (27.4 → 42.7). The non-enrolled classes can still lose through the argmax, and that loss is not measured ([Heo & Park](https://arxiv.org/html/2607.25563)). ViTA-SAM does not state its base classes or measure retention ([ViTA-SAM](https://arxiv.org/html/2610.25641)). RemoteSAM claims "unseen categories" without checking them against its 270K-sample training set ([RemoteSAM](https://arxiv.org/html/2505.18022)). Forgetting of the open vocabulary is measured only outside remote sensing. kNN-CLIP reports that continual training degrades open-vocabulary performance "by a large margin" ([kNN-CLIP](https://arxiv.org/pdf/2404.09447)). ZiRa and DitHub protect zero-shot ability in detection ([ZiRa](https://arxiv.org/abs/2403.01680); [DitHub](https://arxiv.org/abs/2503.09271)).

The project has measured the cost directly, and it is large. **SAM 3 fine-tuned on 25 tiles loses on classes never labelled: LoveDA −10.48, Vaihingen −18.41, UAVid −4.89, DLRSD −4.81 mIoU against the published model** (F6 ✅). This is the same fine-tune that beats the fused published model and student on all five datasets (F1 ⛔, F3 ✅) ([fine-tune scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD.md)). Most of the loss is competition: labelled classes take never-labelled pixels. On Vaihingen their share rises from 3.6% to 22.9% ([NOVELTY_ROUND2](/home/priyanshu/fable-ovss/docs/NOVELTY_ROUND2.md)). The room is real. A peeking oracle beats the best label-free remedy by **+4.74 to +13.54 on the harmonic mean H of labelled- and never-labelled-class mIoU**, with all intervals above zero (Z1 ✅). The known remedies each fall short:
- scope recovers less than half of the loss (Z2);
- WiSE-FT keeps only 0.40–0.53 of the labelled gain on LoveDA, UAVid and DLRSD (Z5) ([scope scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_scope.md));
- free negatives halve the loss on three of four datasets but leave a cost on UAVid and DLRSD (N1 ✅, N4 ⛔) ([negatives scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_neg.md));
- the soft anchor beats the post-hoc remedies but not the free negatives (A1 ✅, A2 ⛔: LoveDA −1.40, Vaihingen −0.20 n.s., UAVid +11.40, DLRSD +10.09) ([anchor scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_anchor.md)).

### Class meaning enters only as names, and the failures sit where the legend defines the class

The per-class failures that papers publish are concentrated in classes that the legend defines by a rule, not by how they look:
- PhraseSAM's final table has Potsdam clutter at 22.4, LoveDA background at 45.7 and barren at 34.3, and OpenEarthMap bareland at 0.3 ([PhraseSAM](https://arxiv.org/abs/2611.36989)).
- RSKT-Seg scores Vaihingen low vegetation at 7.54 and calls the confusion of low vegetation with trees "a significant shortcoming" ([RSKT-Seg](https://arxiv.org/html/2509.12040v2)).
- ConInfer's only loss comes from roof tiles labelled as background ([ConInfer](https://arxiv.org/html/2603.29271)).
- OpenEarth-OVS44 shows that SegEarth-OV scores **Road 91.4 IoU as one coarse class but 6.4 mIoU over six road subclasses**. The authors call "a photo of {class name}" "overly simplistic" ([OpenEarth-OVS44](https://arxiv.org/pdf/2610.29642)).

ConceptBank states the limit itself: when class definitions are ambiguous or differ across datasets, "even a calibrated concept bank cannot fully resolve inherently subjective labeling rules" ([ConceptBank](https://arxiv.org/abs/2602.06333)).

Three papers come close to using definitions, and none isolates their effect:
- **PhraseSAM gives an LLM "the full class list, with a definition and an initial query for each class"** and builds a background phrase set from it. It does not ablate the definitions. Whether they are the benchmark's written ones could not be determined ([PhraseSAM](https://arxiv.org/abs/2611.36989)).
- GR-CoT's MLLM-written "category standards" add +1.11 on what is apparently GID5. There is no synonym or human-definition baseline ([GR-CoT](https://arxiv.org/html/2602.08206)).
- TSMNet's human-written scene descriptions add +0.54 / +0.75 ([TSMNet](https://arxiv.org/pdf/2604.24125)).

No paper separates three things: the information in a written definition, an MLLM's rewriting of it, and labelled tiles of the same class. The project's measurements are, as far as found, the only ones. UAVid's published definitions as queries give **+4.92 [+2.82, +5.83] land-cover mIoU** over published SegEarth-OV3. They still add +3.25 after calibration on 25 labelled frames. The "NOT" clauses add nothing (−0.03, M5 ⛔) ([definition queries](/home/priyanshu/fable-ovss/results/definition_queries/SCORECARD.md)). The legend swap merges classes on LoveDA, Potsdam and Vaihingen. There, a definition given as the union of the member classes beats the merged name on 5 of 6 cells (Potsdam built-up area +22.63), and still adds after 200 labelled tiles on 5 of 6 ([legend swap](/home/priyanshu/fable-ovss/results/legend_swap/SCORECARD.md)).

### Adaptation without a guard, and legends without a hierarchy

**Gap 3.** Few-label adaptation regularly ends below the zero-shot model, and no paper has a rule that falls back to it:
- Heo & Park's eight-dataset mean at 1 shot (53.1) is below zero-shot (54.0) ([Heo & Park](https://arxiv.org/html/2607.25563)).
- In the same table, exemplar baselines are below text zero-shot on land cover: FSS-SAM3 on OpenEarthMap 34.7–37.7 vs 44.1, and SegRAG on LoveDA 38.6–41.1 vs 47.4.
- Blushtein-Livnon et al.'s FT300 is flat or below FT200 on several targets ([Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)).
- The PV paper's text pipeline declines after about 400 samples ([PV paper](https://arxiv.org/html/2608.10801)).

The project shows the same at the smallest budget. Over the whole LoveDA map, SAM 3 fine-tuned on 5 tiles is 4.75 below the published model ([propagation phase 1](/home/priyanshu/fable-ovss/results/memory_prop/SCORECARD_phase1.md)). With labels from one LoveDA region it is 5.19 below at 25 tiles ([region scorecard](/home/priyanshu/fable-ovss/results/sam3ft/SCORECARD_region.md)).

**Gap 4.** Hierarchy is exposed but not addressed. OpenEarth-OVS44 shows that coarse taxonomies "can mask the inability" to separate subclasses. OVEarth-Bench says it "does not assess localization at different levels of the taxonomy" ([OpenEarth-OVS44](https://arxiv.org/pdf/2610.29642); [OVEarth-Bench](https://arxiv.org/html/2607.27278)). The only hierarchical remote-sensing work found is closed-set (HieraRS) or puts the hierarchy inside a decoder (HG-RSOVSSeg) ([HieraRS](https://arxiv.org/pdf/2507.08741); [HG-RSOVSSeg](https://www.mdpi.com/2072-4292/18/2/213)).

## The project's closed record predicts that most fixes fail

The project's rule is that an experiment is not run when two or more closed results predict its failure, unless something different is named. That rule removes most of the table before any GPU time is spent.

**Gaps 5 and 6 are the broadest in the field and the most clearly closed here.** For the catch-all threshold, six closed results stand against a label-free fix:
- the threshold law: 12 label-free rules failed, and the best estimator reached 0.111 against the ±0.05 needed;
- Idea 1 ⛔: a learned zero-label calibrator was no better than the identity;
- Stage 0 C1 ⛔: score-map probes cannot find perfect abstention's 54–85 mIoU ceiling ([Stage 0](/home/priyanshu/fable-ovss/results/stage0/SCORECARD.md); [Idea 1](/home/priyanshu/fable-ovss/results/amortcal/SCORECARD.md));
- the presence-power lever is null;
- the joint query fires on 0.0% of LoveDA pixels ([joint query](/home/priyanshu/fable-ovss/results/joint_query/SCORECARD.md));
- a source-trained combiner is miscalibrated on every target ([combiner](/home/priyanshu/fable-ovss/results/combiner/SCORECARD.md)).

ActiveSAM's global configuration, the one external attempt, loses 17 points on Potsdam in others' runs ([ProC-SAM3](https://arxiv.org/abs/2606.21863)). With labels, the fix is lever 1, which is the IoU form of Lipton et al. and not new.

For region and sensor transfer, at least five closed results agree:
- G3: labels from one LoveDA region beat nothing, not even zero labels;
- R1 ⛔ and R2: the fine-tune with region labels −5.19 at 25 tiles;
- combiner X1 ⛔: 0 of 5;
- Stage 0 C2 ⛔;
- Stage B's one-way prompt transfer.

The external evidence agrees. OpenEarth-OVS44's trained models lose 12–13 points on *seen* classes in its Japan track ([OpenEarth-OVS44](https://arxiv.org/pdf/2610.29642)).

**Exemplar and memory fixes for land cover are also predicted to fail.** The external record is negative:
- FSS-SAM3 and SegRAG fall below text zero-shot on land cover ([Heo & Park](https://arxiv.org/html/2607.25563));
- Tsai et al. report that SAM 3's pseudo-video memory "failed to produce meaningful results" and that negative exemplars collapse predictions (66.6 → 44.7) ([Tsai et al.](https://arxiv.org/html/2604.05433)).

The project's propagation runs then closed the in-area version as a use of labels. Labels propagated through SAM 3's tracker decay beyond one tile, and on top of the fine-tune they add nothing (M1 ⛔: Potsdam −1.52, Vaihingen −2.08, LoveDA +0.73 n.s.) ([propagation phase 1](/home/priyanshu/fable-ovss/results/memory_prop/SCORECARD_phase1.md)).

**Prompt selection and confusable-class competition are crowded, and the project's record weighs against them.** Five SAM 3 methods already select or fuse descriptions (ProC-SAM3, ROSE-SAM3, PhraseSAM, ConceptBank, CoCo-SAM3). Three already add competition-aware decoding: CoCo-SAM3's cross-class normalisation, PhraseSAM's directed correction and ActiveSAM's exclusive decoding ([CoCo-SAM3](https://arxiv.org/abs/2604.19648); [PhraseSAM](https://arxiv.org/abs/2611.36989); [ActiveSAM](https://arxiv.org/abs/2606.16996)). The project's vocabulary result is that "no rule picks it": the same naming rule gives UAVid +3.53 and Potsdam −2.71. Learned prompts were closed as a method when SAM 3 fine-tuned on the same 25 tiles beat them on all five datasets (F4 ✅). Two other directions are already taken:
- vocabulary cost was solved twice on natural images (EOVSAM up to 338×, DCR-SAM 33×) ([EOVSAM](https://arxiv.org/abs/2608.02284); [DCR-SAM](https://neurips.cc/virtual/2026/poster/149034));
- SAR, hyperspectral and change detection each have dedicated 2026 SAM 3 or VLM methods ([MM-OVSeg](https://arxiv.org/html/2603.17528v1); [SpectralRoute](https://arxiv.org/abs/2611.29919); [MemOVCD](https://arxiv.org/abs/2604.26774)).

The project has no SAR or multispectral data in any case.

**Gap 3's guard is predicted to fail where it matters.** The guard is needed at 5 tiles and outside the labelled region. Those are the settings where the project measured calibration from labelled tiles to be least reliable:
- refitting thresholds on 5 tiles hurt on LoveDA, Potsdam and DLRSD (Stage B, descriptive);
- the fusion weight's fit at 25 LoveDA tiles spans 49.6–53.0 ([label curve](/home/priyanshu/fable-ovss/results/label_curve/SCORECARD.md));
- no label-free statistic predicted which 25-tile subset is good (S6 ⛔);
- region labels mislead every arm (G3, R1).

A per-class gate cross-fitted on those same tiles inherits all four problems. At 25 in-region tiles the fine-tune already beats the published model on five of five datasets, so the guard would have little to do there.

**What survives are gaps 1 and 2, and each carries one warning.** For gap 1, A2 ⛔ and N4 ⛔ are two closed results that predict another loss-based remedy (distillation, a soft target, a re-weighted negative) will not clearly beat free negatives. The root-cause note found no code fault behind A2. Read descriptively, the anchor *without* scope beats free negatives on H on LoveDA (+1.04), UAVid (+2.35) and DLRSD (+7.56) and loses slightly on Vaihingen (−0.28) ([A2 cause](/home/priyanshu/fable-ovss/results/sam3ft/ANCHOR_A2_CAUSE.md)). But this is a post-hoc reading. A rule that chooses scope per dataset cannot be fitted on the labelled tiles, because the never-labelled classes are by definition absent from them. A label-free rule falls into the closed threshold territory.

For gap 2, two closed results predict failure for one specific form. NOT clauses add nothing (M5 ⛔), and SAM 3 does not read a list as "any of these" (joint query ⛔). Definitions therefore work when they are compiled into the member nouns SAM 3 can answer. They do not work as exclusion rules or as sentences. A residual class "defined by exclusion" is exactly the form these two results predict will fail.

## Build the paper on the classes nobody labelled

**Recommendation: build the paper on gap 1. Few-label adaptation of SAM 3 that keeps the classes nobody labelled, measured on all five benchmarks at equal labels. Use the legend's written definition as the candidate mechanism, with the pending specification run deciding whether there is a method.** Five reasons support this choice over gap 2.

First, gap 1 has **no remote-sensing competitor at all**. Every adaptation paper read either never tests other words or never reports them. Gap 2 now has PhraseSAM, posted 27 November 2026, which feeds definitions to an LLM, uses a background phrase set and reports a 60.5 eight-dataset mean ([PhraseSAM](https://arxiv.org/abs/2611.36989)).

Second, gap 1 sits **on top of the project's strongest positive result**. Fine-tuned SAM 3 is the best use of 25 tiles (FS − FT −0.93 to −2.07 on 5 of 5). Fine-tuning plus fused students adds +1.07 to +4.42 more. So the never-labelled cost is the price of the best method, not of a weak one.

Third, the measurements a method paper needs are already in hand on five datasets: the cost (F6), the oracle room (Z1), the five post-hoc remedies (scope, WiSE-FT, deferral, calibrated stacking, ensemble), and two training-time remedies with intervals and root-cause notes. A competitor would need weeks to produce them.

Fourth, it **fits the hardware**. Every phase ran on the RTX 2000 Ada. The fine-tune trains 40.5M parameters, and the anchor phase took about 17 GPU-hours.

Fifth, gap 2 cannot be evaluated broadly enough to carry a paper alone. **UAVid is the only one of the five benchmarks with written class definitions.** The legend-swap merges are synthetic legends on three more, and their "definition" is the union of the member classes' words. The project's writing rules require generality across sensors and datasets, and one dataset with 7 scenes cannot provide it.

**What the paper would claim depends on the pending run, `prereg/predict_spec_ft.md`.** Its predictions are fixed ([pre-registration](/home/priyanshu/fable-ovss/prereg/predict_spec_ft.md)):
- F1: does the definition still beat the name after fine-tuning on the six legend-swap cells?
- F2 / F3: the same question for UAVid's published definitions at 25 and 5 frames.
- F4: does fine-tuning absorb part of the specification?
- F5: in the UAVid unit where road and vegetation are never labelled, do definitions help those classes after fine-tuning?
- F6: is it safe for the labelled classes?

Its outcome is not known and is not assumed here. The paper's shape follows from it:
- **If F5 and F6 pass**, the method is "label some, specify the rest". Fine-tune the labelled words with free negatives, query each never-labelled class by its written definition, and protect those classes. A new pre-registration would then test it on the four datasets without written definitions. That needs written definitions for LoveDA, Potsdam, Vaihingen and DLRSD, sourced from the datasets' own papers where they exist, which has not been checked. Author-written definitions would reproduce exactly the hand-vocabulary problem reviewers criticise.
- **If F5 fails**, the paper is a measurement with a recommendation. The claim is that fine-tuning SAM 3 on few labels costs never-labelled classes 4.8–18.4 mIoU, and that free negatives recover half of it at no cost. That belongs in the equal-label paper as its open-vocabulary section, not as a method claim.
- **If F1 and F2 pass but F5 does not**, "write the definition, then fine-tune" enters the equal-label paper as a recommendation. Its prior art (FLYP-style prompt choice during fine-tuning) must be read first, as the pre-registration says.

**The novelty risk sits in the mechanism, and four readings are owed before any method sentence is written:**
- MiB, PLOP and LwF, together with the partial-label segmentation losses. The project flagged on 25 November that the anchor resembles them; they are unread, and free negatives may already be standard there ([NOVELTY_ROUND2](/home/priyanshu/fable-ovss/docs/NOVELTY_ROUND2.md)).
- The generalized few-shot remote-sensing benchmark on OpenEarthMap, which asks for novel classes "while maintaining performance on the training base classes". Its results are unread ([GFSS RS benchmark](https://arxiv.org/abs/2409.11227)).
- DCR-SAM's learnable background token that "absorbs non-target objects" in multi-class SAM 3. It is known only from a poster page ([DCR-SAM](https://neurips.cc/virtual/2026/poster/149034)).
- Natural-image OVSS with LLM-written class descriptions. This is the main risk for the definition mechanism, and it was not searched directly.

DitHub's query-routed modules and ZiRa's zero-interference branch are read prior art for "scope". The new element can only be the use of the legend's definitions for the classes nobody labelled, inside a multi-class land-cover argmax, measured at equal labels ([PRIOR_ART_SCOPE](/home/priyanshu/fable-ovss/docs/PRIOR_ART_SCOPE.md)).

**Limits of this synthesis.** The counts come from roughly forty papers found by targeted searches and citation chasing, not a census. GLoP-SAM3 (TGRS) and several journal-only papers could not be read. DCR-SAM, EOVSAM, MemOVCD and SpectralRoute are known from abstracts or posters. Several fetch-tool numbers flagged in the notes need checking against the PDFs before they are cited in a paper: GR-CoT's per-class average, and ConInfer's and RSKT-Seg's table mismatches. Absence of a fix is search-level evidence.

## Conclusion

The literature's methods have converged on one move, which is choosing better words for a frozen SAM 3, while its failures sit where words cannot reach: residual classes, rule-defined vegetation, subclasses under a coarse name, and classes nobody labelled. The project's record sharpens this. Every route that tries to recover target-specific knowledge without target information is closed by measurement. That covers thresholds, presence, transfer across regions, exemplars and memory. What remains open are the two channels that bring *new* information: a few labelled tiles, and the legend's written definitions. Gap 1 is where those two channels collide. The labels teach SAM 3 the labelled classes, and in doing so they take pixels from the classes that only the legend describes.

That makes the publishable question narrower and stronger than a new decoder. Can a written definition protect a class that no labelled tile shows, after the model has been fine-tuned on tiles that do not show it? The pending F5 result answers it on one dataset. Whatever its sign, the paper's value rests on measuring this trade at equal labels with scene intervals on five benchmarks, which no paper in the field has done. A positive F5 would turn that measurement into a method. A negative one would still leave the field's first quantified account of what few-label adaptation costs the open vocabulary.
