# Set algebra already decodes most legends

**Direction B is not novel as stated, and its proposed go bar is already passed by a rule with no parameters.** Every component has a named precedent. CASE/CPA trains SAM 3 with LoRA on specifications synthesised by set operations on existing masks (union, exclusion, isolation) ([CASE](https://arxiv.org/abs/2610.39396)). Bevandić et al. learn concept evidence and project it onto any trained taxonomy by summing over unions ([Bevandić IJCV](https://arxiv.org/html/2212.10340v3)). Ma et al. turn text descriptions of labels into mappings to shared concepts and search mappings for unseen datasets without updating weights ([Ma et al.](https://arxiv.org/html/2407.10534v3)). LMSeg conditions a decoder on a dataset's class list ([LMSeg](https://ar5iv.labs.arxiv.org/html/2302.13495)). SegGPT randomises the label space during training so that the context defines the task ([SegGPT](https://arxiv.org/pdf/2304.03284)). HSSN gives multi-label pixels that obey a class tree ([HSSN](https://arxiv.org/abs/2203.14335)). The project's own record weakens the method case further. Our legend-swap run already *is* ChatGPT's "oracle legend decoder" for merges: composing the members' frozen SAM 3 maps by max beats the merged name by +2.27 to +22.63 on 6 of 6 cells, with no training ([legend swap](/home/priyanshu/fable-ovss/results/legend_swap/SCORECARD.md)). So a learned decoder has to beat the composition rule, not the name. Fine-tuning on 25 tiles of the new legend erases the definition-versus-name gap (−0.41 to +0.38, every interval contains 0) and sits 3.6 to 13.5 points above the best zero-label specification ([spec-FT](/home/priyanshu/fable-ovss/results/spec_ft/SCORECARD.md)). Three closed results say that learned correctors on SAM 3's outputs do not transfer across datasets. **What survives is narrow.** One part is a measurement: a same-image, multi-convention remote-sensing benchmark that prices name, definition, composition, k labelled tiles and fine-tuning against each other on identical pixels. The other part is conditional: a learned decoder for the one class of legend changes that set algebra over the source classes cannot express, which is re-scoping a class boundary. The first is defensible today. The second is defensible only if a peeking ceiling over the composition rule is large, and our closed results predict that it is not.

## Composition is the baseline ChatGPT's test forgot

ChatGPT's cheap test compares an oracle legend decoder against "direct class-name decoding", with a go bar of ≥3 mIoU. Our legend-swap pre-registration defines the definition arm as the **max over the members' published maps**, an exact, zero-parameter composition that its gate G-def checks as an identity of the argmax ([pre-registration](/home/priyanshu/fable-ovss/prereg/predict_legend_swap.md)). That arm already clears the bar on 5 of 6 cells.

| dataset | merge | name | composition (max of members) | gap [95%] | gap at 200 tiles [95%] |
|---|---|---|---|---|---|
| LoveDA | vegetation = forest + agricultural | 49.36 | 53.61 | **+4.25** [+3.00, +5.44] | +2.18 [+1.07, +3.32] |
| LoveDA | built-up = building + road | 40.97 | 48.04 | **+7.08** [+5.98, +8.28] | +4.13 [+3.47, +5.02] |
| Potsdam | vegetation = grass + tree | 76.31 | 78.58 | +2.27 [+0.91, +3.74] | +2.88 [+1.24, +5.36] |
| Potsdam | built-up = building + road | 39.76 | 62.39 | **+22.63** [+19.67, +25.73] | +3.10 [+1.23, +5.08] |
| Vaihingen | vegetation = grass + tree | 75.46 | 78.91 | **+3.44** [+2.31, +4.72] | +0.38 [−0.56, +1.18] |
| Vaihingen | built-up = building + road | 50.56 | 70.50 | **+19.93** [+18.50, +21.15] | +1.77 [+1.00, +2.52] |

The table is land-cover mIoU on the merged legend, draw 0, 300 evaluation tiles, paired scene intervals, taken from the generated scorecard ([legend swap](/home/priyanshu/fable-ovss/results/legend_swap/SCORECARD.md)). The spec-FT run repeats the zero-label gaps over three draws: +3.97, +7.19, +2.43, +22.13, +3.32 and +20.05 ([spec-FT](/home/priyanshu/fable-ovss/results/spec_ft/SCORECARD.md)). The small differences come from draw averaging, not from a different arm.

**Merges and hides are set algebra over the source classes.** Bevandić's projection is exactly this. A dataset class's posterior is the sum of its concepts' posteriors, and concepts foreign to the requested taxonomy go to void, which is the "unspecified" state ([Bevandić IJCV](https://arxiv.org/html/2212.10340v3)). On SAM 3's per-word maps the same algebra is max (or sum) for a merge, "route to catch-all" for a hide, and "drop the member from the union" for an exclusion between legend classes. None of these needs a learned decoder. The proposal's own inclusion/exclusion legend, applied to classes that already have masks and words, is therefore a lookup.

**A learned decoder can add value only where the algebra is not exact.** There are three such places, and each has a closed result against it:

1. **Calibration under changed argmax competition.** When two classes merge, the competition between the remaining classes changes. Thresholds and scales could need refitting. But the levers fitted on 200 tiles of the merged legend leave the composition gap at +0.38 to +4.13, so recalibration does not close it.
2. **Boundary re-scoping that the source masks do not separate.** "Road excludes parking lots" is an example. Synthetic legends cannot teach it (next sections).
3. **Exclusion of a concept that is not a legend class, stated in text.** Our definition-query run tested this directly: the NOT clause added **−0.03 [−0.14, +0.08]** (M5 ⛔) ([definition queries](/home/priyanshu/fable-ovss/results/definition_queries/SCORECARD.md)). CASE reports, from a search summary we have not verified, that SAM 3 with text-only "[supercategory] except [excluded]" reaches **5.79 mIoU** ([CASE](https://arxiv.org/abs/2610.39396)). Both say frozen SAM 3 does not read exclusion in text. This leaves room for a trained reader, which is exactly the room CASE has already taken for single concepts.

## Fifteen precedents, ranked by how much of B they already own

The ranking orders the works by how much of Direction B's claimed contribution each one pre-empts. Read depth is marked: **full** (method section read), **method** (method read through a summarising fetch or in part), **abstract**, **snippet** (search-engine summary only).

| rank | work | what it does | what B adds | read depth |
|---|---|---|---|---|
| 1 | **CASE / CPA** (Tsai, Lin, Wang; arXiv 2610.39396, listed as ACCV 2026) | defines "Specified Visual Prompt Segmentation". Positive exemplars say what to include and negative ones what to exclude. LoRA on SAM 3 makes it obey them. The benchmark is built from COCO/PACO by set operations on masks (exclusion, isolation, union, attribute variants; SuperEx = supercategory minus the excluded category) ([CASE](https://arxiv.org/abs/2610.39396)) | a whole multi-class legend at once; an exclusive partition in which classes compete for each pixel; text definitions as well as exemplars; an "unspecified" state; real remote-sensing conventions on the same images | abstract + summarising HTML fetch (earlier round) |
| 2 | **Bevandić et al.** (WACV 2022; BMVC 2022; IJCV 2024, arXiv 2212.10340) | disjoint universal concepts; each dataset class is a union of them; NLL+ loss = −log Σ over the union; dataset posterior = sum of concept posteriors; foreign concepts → void; a formal learnability condition; automatic subset/superset discovery in BMVC 2022 ([IJCV](https://arxiv.org/html/2212.10340v3); [BMVC](https://arxiv.org/abs/2207.08445v2)) | the legend as an input rather than a fixed lookup; legends not seen in training; overlapping rather than disjoint concepts; open vocabulary. Bevandić's projection is the zero-parameter baseline B must beat | IJCV **full** method; WACV snippet only (403) |
| 3 | **Ma et al., NeurIPS 2024** (arXiv 2407.10534) | LLM-expanded label descriptions initialise dataset label nodes; a GNN plus optimal transport learns a 0/1 map to unified nodes, so one dataset class can be a union. Unseen datasets (KITTI, CamVid, VOC) are handled by *searching* label mappings without updating parameters ([Ma et al.](https://arxiv.org/html/2407.10534v3)) | a decoder that reads a relational legend at test time instead of a searched or learned mapping; synthetic legends; non-exclusive concepts | **full** method |
| 4 | **LMSeg** (ICLR 2023, arXiv 2302.13495) | CLIP text embeddings of each dataset's class names; a category-guided decoder steers queries to the current label set; no unseen-taxonomy experiment (left as future work) ([LMSeg](https://ar5iv.labs.arxiv.org/html/2302.13495)) | relations (include/exclude/unspecified) rather than a name list; a held-out-legend test | **full** method |
| 5 | **SegGPT** (ICCV 2023) | in-context colouring with a random colour mapping per sample, so the task must be read from the examples; prompt tuning of the context only ([SegGPT](https://arxiv.org/pdf/2304.03284)) | random *regrouping* (semantic merges and re-scopes), not only random identity; text legends; exclusive output with "unspecified". Whether SegGPT's context sampling ever merges classes is unchecked | snippet |
| 6 | **LandSegmenter** (arXiv 2511.08156; ISPRS JPRS 2026) and **HS-OVSeg** (arXiv 2611.32518) | LandSegmenter: SAM 2 + GeoRSCLIP text, trained on many land-use/land-cover products with "varied class systems", harmonised with a renaming trick; the user picks the class set by text; hierarchy left as future work ([LandSegmenter](https://arxiv.org/abs/2511.08156)). HS-OVSeg: SAM 3 + LoRA jointly on 20 remote-sensing datasets ([HS-OVSeg](https://arxiv.org/abs/2611.32518)) | treating the convention itself as an input rather than harmonising it away; a switch test on the same images. This is the main *engineering* threat: "LandSegmenter with definitions as prompts" must be answered | LandSegmenter **method** (HTML in part); HS-OVSeg **abstract** |
| 7 | **HSSN** (CVPR 2022) | hierarchical segmentation as pixel-wise multi-label classification with tree-consistency losses ([HSSN](https://arxiv.org/abs/2203.14335)) | a hierarchy that changes per legend; the same concept under different parents | abstract (loss summarised from snippets) |
| 8 | **Shi et al., marginal and exclusion loss** (MedIA 2021, arXiv 2007.03868); **Fidon et al., label-set losses** (MICCAI 2021) | merged "background" = unlabelled organs + true background, trained with summed probabilities; an exclusion loss for non-overlapping organs ([Shi](https://arxiv.org/pdf/2007.03868)). Fidon axiomatises label-set losses and merges datasets with *different annotation protocols* in the FeTA follow-up ([Fidon](https://arxiv.org/abs/2107.03846); [FeTA](https://arxiv.org/pdf/2111.02408v1.pdf)) | nothing on the loss side; B's "parent = union of children" and "unspecified ≠ negative" losses are these | abstract |
| 9 | **HieraRS / TransLU** (arXiv 2507.08741) | bidirectional hierarchy consistency for land-cover/land-use; TransLU transfers to *heterogeneous* tree hierarchies with category expansion, by training ([HieraRS](https://arxiv.org/abs/2507.08741)) | switching without refitting; a legend defined at inference | abstract |
| 10 | **Calibrate Once, Grow the Vocabulary** (Munim et al., arXiv 2611.20715) | shows that open-vocabulary segmenters' scores depend on the other requested names (a 10% conformal risk target becomes 15.4% when going from 150 to 845 names, CAT-Seg); fixes this without training by scoring against a fixed reference bank of names ([Calibrate Once](https://arxiv.org/abs/2611.20715)) | overlapping memberships, hierarchy, and conversion to a legend's partition. It owns "vocabulary-independent evidence" for names | abstract |
| 11 | **DoDNet; CLIP-driven Universal Model; SAT** | a task code (DoDNet) or a CLIP text embedding (Universal Model) selects which structure to output; the loss is computed only on labelled classes ([DoDNet](https://arxiv.org/abs/2011.10217); [Universal Model](https://arxiv.org/abs/2301.00785v5); [SAT](https://arxiv.org/abs/2312.17183v5)) | a relational legend producing one exclusive partition, instead of independent per-class masks from a closed catalogue | abstract / snippet |
| 12 | **Annotator- and style-conditioned models**: Nichyporuk et al. (MELBA 2022), Zepf et al. (arXiv 2303.15850), ProSona (arXiv 2511.08046) | one network conditioned on whose convention to follow, through dataset-specific normalisation, a style ID, or a text-steered style latent. Conditioning on the wrong group costs up to 5% Dice ([Nichyporuk](https://arxiv.org/abs/2210.17398v3); [Zepf](https://arxiv.org/abs/2303.15850); [ProSona](https://arxiv.org/abs/2511.08046)) | an explicit, compositional legend rather than an ID or latent learned from data, so an unseen convention can be stated; class grouping rather than boundary style | abstract / snippet |
| 13 | **RESI** (arXiv 2409.09893) | Mask2Former with CLIP classifiers and label-space-specific query embeddings, evaluated on label spaces mixed from the training sets ([RESI](https://arxiv.org/abs/2409.09893v1)) | conditioning on an explicit legend rather than a dataset identity seen in training. RESI is the baseline protocol a reviewer will expect | snippet |
| 14 | **TACS; DynAlign; Uijlings et al.** | TACS adapts to a coarse-to-fine or overlapping target taxonomy by training ([TACS](https://arxiv.org/abs/2109.04813v3)). DynAlign maps source to finer or renamed target categories with foundation-model priors ([DynAlign](https://arxiv.org/abs/2501.16410)). Uijlings et al. find that **label names alone are not enough** to recover label relations across datasets ([Missing Link](https://arxiv.org/abs/2206.04453)) | no per-target adaptation. Uijlings is B's best *motivation* citation | abstract |
| 15 | **SAM 3's own scope statement** (arXiv 2511.16719) | "All prompts must be consistent in their category definition, or the model's behavior is undefined"; ambiguity is handled by three expert annotations, oracle scoring, and rejecting ambiguous phrases ([SAM 3](https://arxiv.org/html/2511.16719v2)) | B is the direction this sentence leaves open: a definition as an *input*. This is framing, not evidence of novelty | **method** (first 100k characters; App. C.2 and E.3 unread) |

**Two neighbours sit just outside the ranked list.** Yin et al. replace class labels with embeddings of paragraph descriptions, specifically to merge datasets whose classes are defined differently ([Yin et al.](https://arxiv.org/abs/2202.02002)). ConceptBank expands SAM 3 prompts "only within the bounds of official label documentation" ([ConceptBank](https://arxiv.org/pdf/2602.06333)). Between them, "definitions beat names" has no novelty left, even though our pricing of it on fixed pixels does.

**One lead must be checked before any claim.** A search summary says VoxTell keeps conflicting medical conventions as distinct described concepts, such as "liver" with or without tumour ([VoxTell](https://arxiv.org/abs/2511.11450)). This is unverified. If it holds, it is the closest "definition text resolves a convention conflict" precedent.

**On the bibliography, the "Tsai et al." in `paper_equal/refs_equal.bib` is not CASE.** The entry `tsai2026fssam3` is "Few-Shot Semantic Segmentation Meets SAM3", arXiv **2604.05433**, by the same author trio (Tsai, Lin, Wang). CASE/CPA is arXiv **2610.39396**, and no `.bib` or `.tex` file in the repo cites it. It must be added to any paper that discusses specification, exclusion or legends.

## Claims a reviewer will strike, and the few that survive

**Not defensible.**

- "Vocabulary-independent concept evidence" as a contribution. SAM 3 already scores each concept query independently: each query's score is its own score multiplied by a per-concept presence score ([SAM 3](https://arxiv.org/html/2511.16719v2)). Calibrate Once fixes the dependence on the other requested names, training-free ([Calibrate Once](https://arxiv.org/abs/2611.20715)).
- "Parent = union of children" consistency, an "unspecified" state, or "unannotated is not negative". These are Bevandić's NLL+, Shi's marginal loss and Fidon's label-set losses.
- "A decoder conditioned on the requested label set". This is LMSeg, DoDNet and the Universal Model.
- "Training SAM 3 on specifications synthesised by set operations on masks". This is CASE.
- "One model that switches annotation conventions". Nichyporuk does it by dataset identity; Bevandić and Ma et al. do it by projection or mapping search over trained taxonomies.
- "Definitions beat names". This is Yin, AttrSeg, ConceptBank, and the SAM 3 paper's own advice to set "a clear definition of all the classes of interest".
- "Without erasing concept knowledge". With frozen SAM 3 and a decoder on top, this is trivially true and therefore not a result. With an adapted model, our F5 measurement points the other way (see the next section).

**Defensible today, as a measurement rather than a method.** No benchmark was found that relabels the same remote-sensing images under several conventions and asks one model to follow each; the nearest protocol is RESI's evaluation on mixed label spaces ([RESI](https://arxiv.org/abs/2409.09893v1)). The repo's legend-swap test appears to be the only same-image convention-change evaluation. A claim of the following form survives the prior art, because none of the works above prices one channel against the others on identical pixels: *"on the same pixels, the specification gap of frozen SAM 3 is +2.3 to +22.6 land-cover mIoU at zero labels; a zero-parameter composition closes it; 200 tiles of calibration do not (+0.4 to +4.1 remains); 25 tiles of fine-tuning do (gap −0.41 to +0.38)"*. The channels are names, compositions, k-tile calibration and fine-tuning, measured with scene intervals. It is an exchange rate, and it is ours.

**Defensible only if a gate passes, as a method.** The method claim would be a decoder that reads a *relational* legend (include, exclude, unspecified; LCML-like), outputs one exclusive multi-class map, is trained on synthetic regroupings of existing remote-sensing masks, and beats the composition rule on legend transformations it has not seen, on held-out datasets. Every one of those qualifiers is load-bearing. Drop "relational" and it is LMSeg. Drop "multi-class exclusive" and it is CASE. Drop "beats composition" and Bevandić's projection does the job. Drop "held-out datasets" and fine-tuning on 25 target tiles wins.

## Our own record predicts a learned legend decoder will not transfer

CLAUDE.md's rule says that if two or more closed results predict an experiment's failure, it is not run unless the pre-registration names what is different. Direction B has at least five such results, and two more that shrink its use case.

**Learned correctors on SAM 3 outputs fail across datasets.**

- **Combiner X1 ⛔, 0 of 5.** A class-agnostic SegFormer-B2 combiner, trained on four datasets and applied to the fifth, *lowered* published SegEarth-OV3 land-cover by **−5.72 / −2.13 / −4.08 / −0.27 / −1.56** (LoveDA / Potsdam / Vaihingen / UAVid / DLRSD). None of the in-domain gain transferred (X5: −3.11 to −11.31). It was miscalibrated on the target even at the hindsight threshold (X9).
- **Stage 0 C2 ⛔.** A leave-one-dataset-out probe on score maps lost **−2.18 on LoveDA and −3.22 on DLRSD**. C1 showed that even an in-domain probe with peeking adds only **+0.51 / +1.03 / −0.13 / +1.92 / +0.05** over the peeking per-class threshold.
- **Cross-dataset student ⛔.** Trained on four datasets mapped to LoveDA's legend, the student scored **28.26 vs SAM 3's 47.68**. The oracle fusion weight was 0 in 4 of 4 runs: other datasets added nothing.

A legend decoder trained on synthetic legends from source datasets and applied to a new dataset has the same shape as all three. The only plausible difference is that its input is a legend-algebra composition of per-word maps rather than raw image features. The combiner's "N" arm (no image) was not better on the target either: Potsdam −2.95 below published.

**Text exclusions and in-query composition fail on frozen SAM 3.** Definition-query M5 ⛔ (NOT clause −0.03) and the joint query ⛔ (a comma or "or" list is not read as "any of these") both show that frozen SAM 3 does not compose or exclude inside a query. Composition must happen outside the model, which is what the max rule does. A trained reader (CASE's LoRA) is the alternative, and it is taken.

**Legend relations did not route the training target.** Route step 1 (R1 ⛔, rho +0.045) failed for the reason in its root-cause note: the published model rarely puts never-labelled pixels on labelled classes (o ≤ 0.06 on 24 of 25 classes) ([R1 cause](/home/priyanshu/fable-ovss/results/route/R1_CAUSE.md)). The earlier "let the legend decide" candidate therefore stopped as a method.

**Fine-tuning absorbs the specification, which shrinks B's use case.** After 25 tiles of the new legend, the definition and the name are tied on 7 of 7 cells (F1 ⛔, F2 ⛔, F4 ✅). The best zero-label specification is **3.64 to 13.49 below FT(25)** ("spec at zero labels − FT name (25)"; the definition buys 33–71% of the fine-tune's gain) ([spec-FT](/home/priyanshu/fable-ovss/results/spec_ft/SCORECARD.md)). "Switch conventions without refitting" is therefore worth something only when *zero* target tiles exist, or when several conventions must coexist in one deployed model.

**Adapting erases concepts that the specification names but labels never reach.** In UAVid's never-labelled unit, definition words added for never-labelled classes cost **−10.07 never-labelled and −3.79 labelled** mIoU after fine-tuning (F5 ⛔, F6 ⛔). The untrained words drift under the shared decoder: tree IoU 63.2 → 49.9, with 41% of ground-truth tree pixels going to vegetation, against 25% before ([F5 cause](/home/priyanshu/fable-ovss/results/spec_ft/FAIL_CAUSE.md)). Yan's paper generalises the mechanism: classes collapse into near-name labelled neighbours ([Yan](https://arxiv.org/abs/2611.11926)). Any B variant that adapts SAM 3's weights must show it does not repeat F5. That is a burden, not a selling point.

**Bevandić's learnability condition caps what synthetic legends can teach.** A universal class cannot be learned if another class is a subset of every dataset class that contains it ([Bevandić IJCV](https://arxiv.org/html/2212.10340v3)). Synthetic legends built from existing masks can only coarsen or hide what those masks already separate. "Vegetation excludes trees" is learnable from Potsdam, Vaihingen (grass/tree) and UAVid (tree/vegetation), but not from LoveDA, which has no tree/non-tree split. Re-scoping a boundary that no source mask draws ("road excludes parking lot") cannot be synthesised at all. The case where a learned decoder has the most room, boundary re-scoping beyond set algebra, is exactly the case synthetic legends cannot supply supervision for.

## The decisive experiment is a composition-relative ceiling on recorded caches

The project's rule is to compute the peeking-oracle ceiling before building anything. Here it can be done almost entirely on CPU from recorded per-word caches, which makes this the cheapest decisive test available.

**Step 0 (CPU; GPU only for new names).** Fix a family of legend transformations *before* looking at any score:

- **Merges**: every pair or triple that a real legend uses (the six recorded cells, plus UAVid and DLRSD analogues).
- **Hides**: each class routed to an "unspecified" catch-all in turn.
- **Re-scopes**: only where finer masks exist (Potsdam/Vaihingen grass vs tree; UAVid tree vs vegetation; DLRSD's 17 classes).

For each transformed legend, score four arms on the evaluation tiles:

1. **N**: the merged class decoded by its name (GPU queries for new names; the six recorded ones exist).
2. **K**: the zero-parameter composition rule on frozen SAM 3 (max over members; hide → catch-all; exclusion → drop from the union), with published thresholds.
3. **K_C**: K plus scale and thresholds refitted on 200 tiles of the transformed legend.
4. **O**: a peeking legend decoder. This is the strongest decoder of the planned form (for example a per-legend logistic layer over the per-word maps plus the legend encoding), fitted on the evaluation tiles themselves.

Report land-cover and full mIoU, per-class tables, and paired scene intervals.

**Go/no-go for Step 0.**

- **Primary bar: O − K ≥ +2.0** land-cover, interval > 0, on at least 3 of 5 datasets *and* at least 2 of the 3 transformation types.
- **Safety bar:** O ≤ 0.5 below the original legend's record on unchanged legends.
- **Stop:** if O − K < +1.0 on 3 of 5 datasets, the decoder direction stops. Stage 0 C1 (+0.51 / +1.03 with peeking) and concept-bank's split-half result (Cs_h − P_C −2.07 on LoveDA) predict this outcome.

The bar is relative to K, not N. N − K is already −2.27 to −22.63 on the six recorded cells, so a bar against N measures the composition rule, not the decoder.

**Step 1 (only if Step 0 passes).** Train the decoder on synthetic legends of four datasets and test on the fifth, holding out both scenes and transformation types. ChatGPT's "held-out scenes and transformations" condition is necessary but not sufficient; the held-out *dataset* is what our record says fails.

- **Bars:**
  - learned − K ≥ +1.0 with interval > 0 on at least 3 of 5 held-out datasets;
  - no more than 0.5 loss on unchanged legends;
  - a descriptive comparison with FT(25) on the transformed legend, stating how many labelled tiles the decoder is worth.
- **Baselines a reviewer will demand:**
  - Bevandić-style projection (which K already is);
  - RESI-style dataset-identity query embeddings;
  - CASE-style LoRA with exemplars, where a single-concept reduction exists;
  - post-hoc logit adjustment, under writing rule 4 ([Menon et al.](https://arxiv.org/abs/2007.07314)).

**Cost estimate.** Step 0 costs about 1 GPU-hour for new name queries, plus CPU work on the existing caches (`scripts/legend_swap.py` already implements the merge arithmetic and G-def). Step 1 is a few GPU-hours for score-map inputs, more if image features are added. Image features are what the combiner X4 ⛔ found unhelpful on the target on 3 of 5.

**Under the project's rule, Step 1 may not be pre-registered** unless Step 0's ceiling passes and the pre-registration names what differs from the combiner, Stage 0 C2 and the cross-dataset student. The only candidate difference is "legend-algebra inputs instead of image features", and the combiner's no-image arm already weakens it.

## Must-cite list and reading gaps

**Must cite** in any paper that discusses legends, specification or convention switching:

- **SAM 3 and its exclusion readers:** SAM 3's scope sentence; CASE/CPA (missing from the repo's bibliographies).
- **Concepts, unions and partial labels:** Bevandić et al. (WACV 2022, BMVC 2022, IJCV 2024); Ma et al. NeurIPS 2024; Shi et al. marginal/exclusion loss; Fidon et al. label-set losses; HSSN.
- **Conditioned decoders and label-space randomisation:** LMSeg; SegGPT; DoDNet and the CLIP-driven Universal Model.
- **Taxonomy shift and label relations:** Uijlings et al. Missing Link; TACS; DynAlign; RESI.
- **Remote-sensing harmonisation and hierarchy:** LandSegmenter; HS-OVSeg; HieraRS.
- **Vocabulary dependence and collapse:** Calibrate Once; Yan (already in `refs_equal.bib`).
- **Descriptions as class conditioning:** Yin et al.; ConceptBank (already cited); AttrSeg.
- **Convention conditioning:** Nichyporuk et al.; Zepf et al.
- **Legend standards (only if an LCML-style input is proposed):** the ISO 19144-2 LCML legend-harmonisation literature ([IJGI review](https://doi.org/10.3390/ijgi14060235)).

**Read depth is thin.** Only Bevandić IJCV, Ma et al. and LMSeg had their method sections read in full. SAM 3 was read in part (Appendix C.2 ambiguity module and E.3 oracle metric unread). LandSegmenter was read in part; its appendix with the renamed prompts was blocked by a 403. CASE was read through an abstract plus a summarising fetch in an earlier round: whether its union task ever produces a multi-class map, and the architecture of CPA, are unverified, and the 5.79 "except" number is from a search summary.

**Abstract only:** HS-OVSeg, HieraRS, HSSN, Shi, Fidon, TACS, DynAlign, Calibrate Once, Uijlings, Yin, AttrSeg, ProSona and VoxTell (its convention-conflict policy is unverified).

**Snippet only:** SegGPT (whether its context sampling merges classes), RESI, DoDNet, SAT, Nichyporuk, UniSeg (label shifts), MSeg, HTSS ("semantic atoms") and KG-OVRSeg/TACOSS (ScienceDirect 403).

**Not searched:** "label-space augmentation" or "random superclass training" in classification and meta-learning; hierarchical generalised few-shot segmentation; EarthVision 2025/2026 programmes; TGRS/JSTARS issue by issue; MultiTalent's handling of conflicting label definitions.

Absence of a legend-conditioned exclusive-partition decoder in roughly 80 searches across four notes is absence of evidence, not proof. The most likely place for a pre-empting paper is the 2025–2026 multi-dataset remote-sensing work from the LandSegmenter/HS-OVSeg group, read in full.

## Conclusion

Direction B treats the legend as something a network must learn to read. Our record says most legends can be *computed* instead. Merges, hides and exclusions between existing classes are set algebra over SAM 3's per-word maps, and that algebra already captures the gap that ChatGPT's go bar was designed to detect. What is left for learning is boundary re-scoping beyond the source classes. That is precisely what synthetic legends cannot supervise (Bevandić's condition) and what frozen SAM 3 cannot read from text (M5, CASE). Fine-tuning on a handful of target tiles absorbs it anyway (F1–F4). The method version of B therefore sits in a narrow gap between two strong zero-cost baselines (composition and 25-tile fine-tuning), behind three closed transfer failures.

The contribution worth writing is the measurement those baselines imply: on fixed pixels, the convention costs frozen SAM 3 up to 22 points, a parameter-free composition recovers it, calibration cannot, and 25 labelled tiles make it irrelevant. That reframes "open-vocabulary" comparisons around how much specification each method receives, which is the thesis of `docs/DIRECTION_SPECIFICATION.md`. Extending the legend swap to hides, re-scopes, UAVid and DLRSD, with the composition-relative ceiling as Step 0, gives that thesis its benchmark. It also settles cheaply whether any learned decoder deserves a GPU.
