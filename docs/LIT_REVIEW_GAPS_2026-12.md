# Literature review and research gaps: training-free and few-label OVSS for remote sensing

**11 Dec 2026.** Input: the project summary of 11 Dec (branch `fable/research`) plus a web search of 2025–2026 work.

> ⛔ **Read this before citing anything below.** arXiv and the NeurIPS proceedings could not be opened from
> this session: the network blocks both hosts. Every external fact here comes from **search-result excerpts**,
> not full texts. Items marked **(unverified)** came from a summary of an aggregator page or a table whose
> columns were not visible. The project rule "every paper read before it is cited" still applies: each paper
> below goes on the reading list, not into `refs_equal.bib`, until someone has read it.

---

## 1. Comparison table — training-free OVSS for remote sensing, 2024–2026

mIoU in %. "8-avg" is the unweighted mean over the SegEarth-OV3 benchmark set: OpenEarthMap, LoveDA, iSAID,
Potsdam, Vaihingen, UAVid, UDD5, VDD.

| method | year / venue | backbone | what it changes | LoveDA | Potsdam | Vaihingen | 8-avg | source of the number |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV | CVPR 2025 | CLIP ViT-B/16 + SimFeatUp | upsampler, global-bias removal | 36.92 *(ours)* | 47.13 *(ours)* | — | — | our reproduction (`AUDIT_CONINFER_RESULTS.md`) |
| SegEarth-OV-2 (annotation-free, + SAR) | arXiv 2508.18067 | CLIP + AlignEarth distillation to SAR | SAR support | ? | ? | ? | ? | excerpt; no numbers seen |
| ConInfer | arXiv 2603.29271 | CLIP + DINOv3 GMM | context at inference | 39.33 (pub) / 36.99 (ours) | 47.32 *(ours)* | — | — | `CONINFER_RESULTS.md` |
| RSCLIP | TechRxiv, Jan 2026 | CLIP | neighbour-aware patches, multi-scale attention | ? | ? | — | ? | excerpt; numbers not seen |
| ReAttnCLIP | CVPR 2026 | CLIP | re-defined attention | +0.1 over prior | ? | ? | ? | excerpt: UDD5 +3.1, VDD +4.4 |
| CAFe-DINO ("DINO Soars") | arXiv 2605.03175 | DINOv3 + cost aggregation | DINOv3 instead of CLIP | ? | **66.8 (unverified)** | ? | ? | aggregator page |
| **SegEarth-OV3** | arXiv 2512.08730 | SAM 3 | one class per query, presence gate, τ | **47.4** (ours 47.38) | **57.8** (57.83) | **60.8** (60.76) | **53.4** | published, reproduced |
| ProC-SAM3 | arXiv 2606.21863 / GRSL 2026 | SAM 3 | 28-prompt pool, calibrated fusion | 46.1 (ours 46.06) | 58.8 (58.83) | ? | 56.1 | published + our reproduction |
| GLoP-SAM3 | ? (ROSE-SAM3 ref. [14]) | SAM 3 | ? | ? | ? | ? | 54.2 | ROSE-SAM3 table (columns not visible) |
| GFMR (geometric-transformation manifold restoration) | arXiv 2610.04300 | ? | feature-adaptive manifold restoration | ? | ? | ? | 55.6 *(as quoted by ROSE-SAM3)* | excerpt |
| ROSE-SAM3 | arXiv 2611.28112 | SAM 3 | response-oriented prompt selection | ? | ? | ? | **57.3** (vs 53.8 for its own SegEarth-OV3 rerun) | excerpt |
| AdaSeg | arXiv 2611.37175 | SAM 3 | **image-adaptive configuration** (per-image settings) | ? | ? | ? | **59.9** (+3.8 over ProC-SAM3) | excerpt |
| PhraseSAM | arXiv 2611.36989 | SAM 3 | phrase selection + class correction | ? | 56.7 *(after foreground expansion)* | ? | **60.5 (unverified)** | one search summarised it; a second search did not find it |

**What the table shows.**

1. The field moved from CLIP to SAM 3 in about 12 months. Every 2026 SAM 3 method changes **one of three
   things**: the words (ProC-SAM3, ROSE-SAM3, PhraseSAM), the operating point or configuration (AdaSeg), or the
   final decision (PhraseSAM's class correction). Those are the vocabulary lever, lever 1 and lever 2 measured
   in this project.
2. **The same baseline is reported at three different averages**: 53.4 (its own paper), 52.2 (ProC-SAM3's rerun),
   53.8 (ROSE-SAM3's rerun). The spread between reruns of one method (1.6 points) is the same size as several of
   the claimed gains.
3. None of these papers reports how its per-dataset thresholds were chosen with an equal supervision budget,
   and none reports catch-all-excluded mIoU. This project already measured that, on ProC-SAM3 and ConInfer, the
   published gains do not survive equal calibration on land cover.

---

## 2. Few-label / adaptation work a reviewer will ask about (not in `refs_equal.bib`)

| paper | what it is | why it matters to the equal-label paper |
|---|---|---|
| **"How Does SAM-3 Adapt? Capacity, Update Geometry, and Domain Transfer"** (arXiv 2611.27142) | five datasets, five PEFT families (LoRA, HiRA, KRAdapter, QuanTA, full FT), text and box prompts; **includes LoveDA Urban↔Rural transfer** | ⛔ **closest competitor for the LoRA-vs-FT finding.** Their conclusions: compact PEFT often matches full FT, more rank does not reliably help, full FT transfers best across Urban→Rural, LoRA drops least. From the excerpts: no few-shot budget and no measurement of classes absent from fine-tuning. **Must be cited and positioned against.** |
| Heo & Park, few-shot textual inversion (arXiv 2607.25563) | already cited | — |
| "A Few Cases Are All You Need: annotation-efficient LoRA fine-tuning of MedSAM3" (arXiv 2608.18731) | few-label LoRA for SAM 3 in medicine | the same question ("how many labels?") in another domain; shows the equal-label framing is not unique to RS |
| SAM3-LoRA for structural defects (arXiv 2609.00469) | multi-class LoRA on SAM 3 | the same multi-class, concept-promptable adaptation |
| ConOVS (NeurIPS 2025, Hwang et al.) and its predecessor arXiv 2410.11536 | fine-tuning an OVS model costs pre-training classes and zero-shot ability; repair = per-dataset expert decoders mixed by the probability the **input** belongs to each dataset (Gaussian per domain); the predecessor interpolates pre-trained and fine-tuned **decoder weights** | ⭐ **nearest prior art for open problem 1.** Their routing is per **image domain**; the collapse in this project is per **class within one domain**, which their gate cannot see |
| X-Agent (2025, arXiv 2509.01275, aggregator only) | agent tokens in CLIP attention keep unseen classes separable during fine-tuning | another anti-forgetting design for OVS; CLIP-only |
| OpenEarth-OVS44 (arXiv 2610.29642) | optical + SAR OVS benchmark, 44 classes; CAT-Seg 11.9 unseen / 31.7 seen | a **many-class** RS benchmark: a test bed for the presence-checker gap |
| TerraMesh-Masks (NeurIPS 2026, IBM / ETH) | 16M masks; expert-reviewed test set of 523 samples, **200+ classes** | the most extreme many-class legend; a presence gate's ceiling should be largest here |
| "Enabling training-free text-based RS segmentation" (arXiv 2602.17799) | CLIP selects SAM mask proposals; 19 benchmarks | a missing training-free baseline family (proposal + classifier) |
| Dabaja & Celik (arXiv 2607.09583) | already cited; recommends PEFT on SAM 3's text encoder and decoder | — |

---

## 3. Research gaps you can fix and publish

The project's rule applies to every gap: **compute the peeking ceiling first and list the closed results that
predict failure.** Each gap below names its ceiling, its closest prior art, and the closed rows it has to beat.

### Gap A ⭐⭐ — "Does the 2026 SAM 3 leaderboard survive equal supervision?"

**The gap.** Five SAM 3 methods (ProC-SAM3, GLoP-SAM3, GFMR, ROSE-SAM3, AdaSeg, and possibly PhraseSAM) claim
+2 to +7 points over SegEarth-OV3 on the same eight benchmarks. Each changes words, configuration or decision.
This project has already shown the following:

- both levers absorb ProC-SAM3's land-cover gain on LoveDA (−0.42) and Potsdam (−0.27);
- words and scales substitute (UAVid 63.55 vs 63.62; LoveDA 49.02 vs 49.03);
- fitting the vocabulary is the same as fitting the scale.

**Nobody has run the 2026 SAM 3 methods under one equal calibration budget.** The 12 Oct realistic evaluation
did this for the CLIP lineage, where the ranking survived. The SAM 3 lineage has not been done beyond one
method.

**Why this is publishable.** It is the natural second half of the realistic-evaluation paper: *"CLIP progress
survives equal calibration; SAM 3 progress (n methods) does not / does."* Either answer is a result. AdaSeg is
the sharpest test, because "image-adaptive configuration" is per-image lever 1, and the scene-adaptive
experiment here (DLRSD +1.77, Potsdam −2.03, UAVid noise) predicts it should not beat one calibrated vector.

**Cheapest first step.** Check which of the five released code. For each released method: reproduce G0, cache,
then run the existing `audit_compare.py` protocol. CPU after one GPU pass per method and dataset.

**Closed results that predict the outcome** (they predict absorption, which here *is* the finding, not a
failure): ProC-SAM3 audit; vocabulary = scale; scene-adaptive calibration closed.

**Risk.** Most of these are November 2026 preprints and code may be missing. With only ProC-SAM3 runnable, the
paper is the existing audit.

### Gap B ⭐⭐ — Per-query weight interpolation for never-labelled classes (open problem 1)

**The gap.** After few-label adaptation, classes absent from the labelled tiles collapse. The prior repairs
both fail the "one domain, partial label set" case:

- ConOVS and arXiv 2410.11536 route by input domain;
- WiSE-FT interpolates one global coefficient;
- LwF and MiB need an old-class head.

**SAM 3 has a property none of these papers exploit: one forward pass per concept.** So the zero-label
weights and the adapted weights can be mixed **per query**:

`θ_c = θ_0 + λ_c (θ_FT − θ_0)` (or the LoRA delta scaled by `λ_c`)

where `λ_c` comes from information available at deployment:

- how many labelled pixels class c had (0 for never-labelled classes, which the user does know because they
  drew the labels);
- text-embedding similarity of c to the labelled classes (Yan 2026: text alone predicts which classes a readout
  keeps).

For LoRA this is nearly free: scale the adapter per query.

**What is new against the closed rows.** "Deferral to the zero-label model" is the `λ ∈ {0,1}` special case, and
global WiSE-FT is the `λ_c = λ` special case; both are recorded as partial repairs. A continuous per-class `λ_c`
is the strictly larger family. Deferral costs labelled classes on UAVid and DLRSD because it is all-or-nothing.

**Peeking ceiling first.**

1. For each class pick the best `λ_c ∈ {0, 0.25, 0.5, 0.75, 1}` on the evaluation tiles.
2. Compare against (a) the better of FT and deferral, and (b) the best global WiSE-FT `λ`.

If per-class `λ_c` peeking does not beat the best of those by about 1 mIoU on 3 of 5 datasets, stop. Cost: 5
LoRA scales × classes forward passes, cacheable per class.

**Closed results that predict failure:**

- "anchor distillation / negatives / scope / WiSE-FT: partial repairs, none best everywhere";
- "class definitions absorbed after FT".

What is different: per-query `λ` uses SAM 3's one-concept-per-pass structure, which no general OVS repair can
use, and `λ_c` is fitted from counts the user already has.

### Gap C ⭐ — Fusion without halving the tiles: refit-on-full stacking (open problem 2)

**The gap.** LRS (LoRA fused with a network) failed because each model trains on half the tiles. The standard
remedy from stacked generalisation (Wolpert 1992) was not tried:

1. fit α on **out-of-fold** predictions (2-fold or 5-fold cross-fitting);
2. **retrain both models on all N tiles**;
3. deploy them with that α.

α is one scalar per dataset, so out-of-fold estimation is stable even at N = 25.

**Peeking ceiling.** LoRA and the network each trained on all 25 tiles, α chosen on the evaluation tiles. If
that does not beat LoRA alone by a margin worth reporting (about 1 point) on 3 of 5 datasets, the question is
closed for good, because no deployable α can do better.

**Closed rows that predict failure.**

- "LRS: halving costs more than the network adds" — but that is exactly the cost this removes.
- Adaptive fusion closed: per-tile rules fail. This proposal is one α per dataset, as in the FS rule that
  works.

**Cost.** One extra network training per draw.

### Gap D ⭐ — Few-label LoRA design space, and the competitor that now exists (open problem 3)

"How Does SAM-3 Adapt?" now covers rank sweeps, update geometry and LoveDA Urban→Rural with **full** training
data. The defensible gap is the **few-label regime plus unlabelled classes**, which their excerpts do not cover:

- rank, α (r vs 2r), learning rate and placement at 5/25/200 tiles;
- the Biderman "forgets less" claim measured on never-labelled classes. Your result is the opposite: LoRA
  forgets *more*.

That reversal is the publishable sentence. Run LoRA at 200 tiles to close the table. ⚠️ Cite and read this
paper first. It is the reviewer's first question about the LoRA arm.

### Gap E — Many-class legends: presence gating on TerraMesh-Masks / OpenEarth-OVS44 (open problem 4)

The perfect-checker ceiling was large only on DLRSD (+19.49), the one many-class dataset, and zero on
broad-class datasets. That matches the scene-palette precondition: it pays iff scenes exclude classes. Two
2026 benchmarks now have 44 and 200+ classes. Compute the **oracle presence ceiling** on one of them before any
MLLM work. If it is DLRSD-sized, an MLLM tagger with measured recall is a paper. If not, the closed row stands.

⚠️ The closed row's own warning applies: a checker that misses 10% of present classes hurts. Measure tagger
recall on aerial images first.

### Gap F — Labels from one region (open problem 5)

"How Does SAM-3 Adapt?" reports LoveDA Urban→Rural transfer with full data. Yours is the few-label version and
finds that nothing beats zero labels. Combined with the measured fact that threshold miscalibration across
regions is **appearance shift** (`LABEL_SHIFT_RESULTS.md`), the publishable piece is a short negative:

> *at few labels, single-region adaptation is worse than none; the cause is conditional shift, not class mix.*

A method here (region-aware active selection) has a closed neighbour: tile-selection rules found no label-free
rule. Lower priority.

---

## 4. Recommended order

| priority | gap | why first | cost |
|---|---|---|---|
| 1 | **C** refit-on-full stacking | one ceiling run decides it, and it directly repairs a closed failure | ≈ 1 GPU day |
| 2 | **B** per-query `λ_c` | the only method idea here that uses something SAM 3-specific; peeking ceiling is cheap from per-class caches | 1–2 GPU days |
| 3 | **D** cite and position against "How Does SAM-3 Adapt?" + LoRA at 200 | a reviewer will ask; mostly writing | 1 GPU day |
| 4 | **A** equal-supervision audit of the 2026 SAM 3 leaderboard | biggest paper, but depends on code release | weeks; check code first |
| 5 | **E** presence ceiling on a 44- or 200-class benchmark | data download + one oracle pass | days |

Every item above needs its pre-registration in `prereg/` before it runs.

---

## Sources (search results; full texts not opened)

- ReAttnCLIP, CVPR 2026: https://openaccess.thecvf.com/content/CVPR2026/papers/Niu_ReAttnCLIP_Training-Free_Open-Vocabulary_Remote_Sensing_Image_Segmentation_via_Re-defined_Attention_CVPR_2026_paper.pdf
- RSCLIP: https://www.techrxiv.org/doi/full/10.36227/techrxiv.175790902.28615776/v1
- PhraseSAM: https://arxiv.org/pdf/2611.36989
- DINO Soars / CAFe-DINO: https://www.alphaxiv.org/abs/2605.03175
- OVRSISBench / perturbation-regularized OVRSS: https://arxiv.org/pdf/2604.15652
- ProC-SAM3: https://arxiv.org/html/2606.21863v1
- ROSE-SAM3: https://arxiv.org/pdf/2611.28112
- AdaSeg: https://arxiv.org/pdf/2611.37175
- GFMR: https://arxiv.org/pdf/2610.04300
- SegEarth-OV-2 (annotation-free, SAR): https://arxiv.org/html/2508.18067v1
- How Does SAM-3 Adapt?: https://arxiv.org/pdf/2611.27142
- MedSAM3 annotation-efficient LoRA: https://arxiv.org/pdf/2608.18731
- SAM3-LoRA structural defects: https://arxiv.org/pdf/2609.00469
- Few-shot textual inversion (Heo & Park): https://arxiv.org/abs/2607.25563
- OpenEarth-OVS44: https://www.alphaxiv.org/abs/2610.29642
- TerraMesh-Masks: https://neurips.cc/virtual/2026/poster/139302
- Training-free text-based RS segmentation: https://arxiv.org/html/2602.17799
- ConOVS, NeurIPS 2025: https://nips.cc/virtual/2025/poster/115181 · predecessor https://arxiv.org/html/2410.11536
- X-Agent: https://pith.science/paper/2509.01275
- SAM 3 zero/one-shot RS evaluation: https://arxiv.org/html/2607.09583v1
