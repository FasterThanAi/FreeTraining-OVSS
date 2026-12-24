# Few-label adaptation of SAM 3, SAM 2 and other vision foundation models for remote-sensing segmentation (2025-2026): what the methods cannot do

Scope: methods that adapt a foundation model with a few labels (textual inversion, exemplar prompting, memory, adapters,
light fine-tuning) for remote-sensing (RS) open-vocabulary or few-shot semantic segmentation. Evidence comes from each
paper's own text and tables. Read depth is stated for every paper. All fetches were made on 1 Dec 2026. The
evaluation-accounting gaps already covered in `reports/Remote sensing segmentation research gaps.md` (single runs,
uncounted threshold labels, leaky splits, legend mismatch) are referred to here, not repeated.

Read depth legend: **FT** = full text (arXiv HTML) read; **FT-p** = full text read in part (stated which part);
**ABS** = abstract or search summary only; **PROJ** = earlier full-text reading recorded in this repo.

---

## 1. Per paper: what is adapted, and what each paper's own evidence shows it cannot do

### Takeaway
Only one paper adapts a SAM 3-based model for **multi-class RS land-cover** segmentation from a few labels: Heo & Park,
textual inversion on frozen SegEarth-OV3. It is the only one that reports variance across support draws. Its learned
queries fall **below zero-shot** on LoveDA at 1 and 5 shots and on UDD5 at 5 shots. Every other SAM 3 / SAM adaptation
is one of three kinds:
- binary episodic few-shot segmentation (ViRefSAM, ViTA-SAM, Tsai et al.);
- single-target object fine-tuning (Blushtein-Livnon et al., two papers);
- zero-training evaluation (Dabaja & Celik).

### Cited Findings

**Heo & Park, "Few-Shot Open-Vocabulary Remote Sensing Segmentation via Textual Inversion", arXiv 2607.25563 (FT; also
PROJ `docs/PRIOR_ART_PROMPTS.md`)**
- *What is adapted:* two pseudo-word input tokens per category, initialised from the class name. Adam, lr 1e-2, 300
  steps, EMA 0.99. The whole SegEarth-OV3 model stays frozen (embedding table, text encoder, image encoder, fusion,
  decoder). Loss: BCE + soft Dice, a presence term (λ 0.5) and a cross-category negative term (λ 0.5). Inference is
  text-only and the support is discarded. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Label unit:* "shots" are support masks per category, drawn from training-split patches where the category covers
  ≥ 50 px and ≥ 1% of the patch. Budgets are 1, 5 and 10. ± values are standard deviations over three support draws.
  — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Results (Table 1, mIoU, zero-shot → 1 / 5 / 10 shots):*
  - LoveDA 47.4 → 33.4±1.0 / 42.9±3.7 / 48.3±0.8;
  - Potsdam 57.9 → 56.7±4.6 / 64.6±1.4 / 65.5±0.5;
  - Vaihingen 60.8 → 61.9 / 63.8 / 67.1;
  - UAVid 58.6 → 65.3 / 69.6 / 68.7;
  - UDD5 71.7 → 66.0 / 70.6 / 71.3;
  - OpenEarthMap 44.1 → 44.0 / 53.0 / 55.0;
  - 8-dataset average 54.0 → 53.1 / 60.4 / 62.0.

  The 1-shot average is below zero-shot. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Never-enrolled classes:* on iSAID only 5 of 16 classes are enrolled: those with zero-shot IoU < 10 on a held-out
  selection split. The rest keep their names. Enrolled mean IoU goes 3.9 → 39.4±3.2 (5 shots), and full 16-way iSAID
  goes 27.4 → 42.7. The IoU of the non-enrolled classes is **not reported separately**, so harm to them through the
  argmax is not measured. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Baselines:* zero-shot, Name Ensemble (10 LLM names, pixelwise max; average 51.5, below zero-shot), SegRAG and
  FSS-SAM3 at 1/5/10 shots, and a fully supervised SegFormer-b0 on full data copied from SegEarth-OV3. There is **no
  decoder fine-tuning, no supervised network on the same shots, and no per-class threshold/scale fitted on the same
  labels**. The background threshold stays at SegEarth-OV3's per-dataset values for all methods. —
  [Heo & Park](https://arxiv.org/html/2607.25563)
- *Cross-region:* not tested. The support comes from the same dataset's training split, and support patches are
  removed from evaluation. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Ablation (Table 3, iSAID 5-shot enrolled mean):* replacing the name 39.4; appending to it 36.1; random init 29.3.
  1 token gives 41.2 and 4 tokens 42.2, both above the adopted 2 tokens. Soccer field has a standard deviation near 10
  points across draws. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Own limitations (paraphrased by the fetch tool):*
  - it fixes "nominal" failures only, and recovers less than visual-prompt methods on visually hard classes (baseball
    diamond, soccer field);
  - each address is fixed per category per dataset, sensitive to which masks are chosen, and "cannot track appearance
    shifts";
  - future work: route each category to a learned address or to visual grounding by failure type; make the address
    image-conditional. — [Heo & Park](https://arxiv.org/html/2607.25563)
- *Cross-paper reading of the same table:* exemplar-based SAM 3 baselines fall below text zero-shot on land-cover sets:
  - FSS-SAM3 on OpenEarthMap: 34.7 / 37.7 / 35.2 vs zero-shot 44.1;
  - FSS-SAM3 on UDD5: 56.5 / 59.6 / 59.5 vs 71.7;
  - SegRAG on LoveDA: 38.6 / 39.9 / 41.1 vs 47.4. — [Heo & Park, Table 1](https://arxiv.org/html/2607.25563)

**Tsai, Lin, Wang, "Few-Shot Semantic Segmentation Meets SAM3" (FSS-SAM3), arXiv 2604.05433 (FT)**
- *Method:* frozen SAM 3 with no training. Support and query sit on one 1008×1008 canvas. The positive exemplar is a
  tight box on one support instance, plus optional text. — [Tsai et al.](https://arxiv.org/html/2604.05433)
- *Benchmarks:* PASCAL-5i and COCO-20i only, with **no RS dataset and no RS discussion**. Episodes are binary
  (target vs background); 1,000 test episodes per fold. No seeds or variance are reported. —
  [Tsai et al.](https://arxiv.org/html/2604.05433)
- *Results:* COCO-20i 66.6 / 71.8 (1 / 5 shot) and 75.8 / 75.1 with text. PASCAL-5i 79.6 / 81.2, against FSSAM's
  81.0 / 85.4 in the same table. The fetch tool found text-vs-table mismatches (e.g. 81.6 in the text vs 81.2 in the
  table; a Table 7 baseline of 53.2). — [Tsai et al.](https://arxiv.org/html/2604.05433)
- *Negative results:*
  - negative exemplar prompts "often lead to prediction collapse" (Table 3: 66.6 → 44.7 with up to 5 negatives);
  - treating support and query as a pseudo-video for SAM 3's memory "failed to produce meaningful results" (§7, no
    numbers);
  - direct support-image-to-class-name similarity is "inherently unreliable in this architecture" (§7). —
    [Tsai et al.](https://arxiv.org/html/2604.05433)

**ViTA-SAM, visual memory and textual alignment on SAM 3, arXiv 2610.25641 (FT; authors "Wei et al." per PROJ
`docs/PRIOR_ART_MEMORY.md`)**
- *Method:* all SAM 3 components frozen (§4.2). Only a cross-modal alignment module is trained (Adam, lr 1e-4, BCE).
  A visual memory stores support features and masks. The parameter count and the **base/training class split are not
  stated**. — [ViTA-SAM](https://arxiv.org/html/2610.25641)
- *RS evidence:* DeepGlobe only (six land-cover classes, "unknown" excluded), in binary per-category episodes. 1-shot
  44.42, 5-shot 52.04; at 5 shots it is below ISA's 52.10. Raw SAM 3 text on DeepGlobe scores 6.38 (Table 4). In the
  ablation, text-only gives 36.49 against 43.10 for visual-only on DeepGlobe (Table 2). —
  [ViTA-SAM](https://arxiv.org/html/2610.25641)
- *Not reported:* episode counts, seeds and variance; novel-vs-base disjointness; retained open-vocabulary ability or
  forgetting. Text prompts are "template-based", and there is no limitations section. —
  [ViTA-SAM](https://arxiv.org/html/2610.25641)

**Blushtein-Livnon et al., "On the Effectiveness of Textual Prompting with Lightweight Fine-Tuning for SAM3 Remote
Sensing Segmentation", arXiv 2512.15564 v2 (FT; also PROJ `docs/SAM3_GAPS.md`)**
- *What is adapted:* text encoder + mask decoder are unfrozen (plus the geometry encoder in the hybrid pipeline); the
  vision encoder and DETR encoder-decoder stay frozen. No LoRA. lr 1e-5, 25 epochs, batch 2. —
  [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- *Targets:* four single object targets, each fine-tuned separately: residential structures, small PV, dead trees,
  sinkholes. These are **not land-cover classes**. Budgets are FT100/200/300 "objects", while the text also says the
  training data "consists of image tiles", so the unit is ambiguous. The validation set matches the training set in
  size; the test set is 500 samples per target. — [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- *Results (Table II, IoU, ZS / FT100 / FT200 / FT300):*
  - dead trees, text: 0.00 / 40.98 / 44.85 / 41.42;
  - dead trees, hybrid: 67.81 / 69.34 / 72.50 / 71.88;
  - sinkholes, text: 8.90 / 39.99 / 44.34 / 37.56.

  Text-only is weakest, and FT200 → FT300 is flat or negative on several targets. "Under-segmentation emerges as the
  dominant error mode." — [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- *Not measured:*
  - classes outside the fine-tuned target (open-vocabulary retention or forgetting). The paper notes only reduced text
    recall at FT300, read as "reduced generalization";
  - a geographically held-out test. Table III's aerial vs WorldView comparison covers 2 targets;
  - seeds or variance.

  The only supervised baseline is a ResUNet, with an unexplained second "PV" row. Prompt words are chosen on 50
  further annotated pairs. The fetch tool flagged that dead trees has 250 tiles in total, too few for FT300 plus a
  matched validation set plus 500 test samples. — [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)

**Blushtein-Livnon et al., SAM 3 for small-scale PV, arXiv 2608.10801 (FT-p: first ~100k of 122k characters; the end
of the conclusions is unread)**
- Same team, single target (PV, about 0.48% of pixels). Text-only and hybrid configurations unfreeze the text encoder
  + mask decoder (and the geometry encoder for hybrid); the vision encoder and DETR encoder-decoder stay frozen "to
  preserve pretrained representations". Budgets are 200–700 tiles of 256 px. — [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- **Cross-region transfer is tested:** France (Google 0.10 m, IGN 0.20 m) and Queens, NY are evaluated with the same
  prompts and budgets. Textual fine-tuning peaks near 400 samples, then recall and IoU decline. —
  [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- *Own limitations (§V-F):*
  - "the analysis focused on a single target category";
  - "only a single FM architecture, SAM3, was evaluated";
  - geometric prompts use ground-truth boxes, "idealized spatial guidance unavailable in fully automated settings".

  It reports no supervised baseline at equal labels and no open-vocabulary retention test. —
  [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)

**Dabaja & Celik, "Promptable Concept Segmentation from Above", arXiv 2607.09583 (FT, two offset reads)**
- *Setup:* SAM 3 with zero training. Prompts are text (class name), a one-shot box exemplar on the **same image**,
  text + box, and oracle variants that zero out absent classes. Box-only queries only classes known to be present
  (image-level ground truth). Seven seeds for exemplar draws. — [Dabaja & Celik](https://arxiv.org/html/2607.09583)
- *Results:*
  - DIOR mAP50:95: text-only 11.67; box-only 67.35±0.09; text + box 65.08.
  - iSAID instance segmentation: text-only 11.85; box-only 32.81±0.16; text + box 35.35.
  - AID scene classification from the presence head: Top-1 38.70% at best.
  - Oracle filtering of absent classes adds only ~1.5–2 points, so "the main bottleneck is missed detections".
  - Amorphous regions are weak (harbor 4.00 AP text; baseball diamond 0 text-only). —
    [Dabaja & Celik](https://arxiv.org/html/2607.09583)
- *Limitations it states:* failure patterns are not quantified; bare class names only; the resolution explanation is
  untested; mechanisms are hypotheses. Parameter-efficient fine-tuning of the text encoder and decoder is named as
  future work. There are **no land-cover/stuff segmentation datasets, no fine-tuning, and no unseen-class or
  cross-region split**. — [Dabaja & Celik](https://arxiv.org/html/2607.09583)

**ViRefSAM, arXiv 2507.02294 (FT-p: first ~100k of 121k characters)**
- *Method:* frozen SAM image encoder (SAM-Huge). A trained Dynamic Target Alignment adapter and a Visual Contextual
  Prompt encoder. Trained episodically on base classes. — [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- *Splits:* iSAID-5i (10 train / 5 test classes per fold) and LoveDA-2i (4 train / 2 test per fold); test classes are
  disjoint. Episodes are binary, 1,000 pairs per fold, with no seeds or variance. —
  [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- *Results:*
  - LoveDA-2i: 1-shot 28.60, 5-shot 34.14, against MGANet's 27.12 / 33.07;
  - iSAID-5i: 53.06 / 55.74.
  - Annotation type (1-shot, LoveDA-2i): point 15.18, scribble 21.98, box 21.52, mask 28.60.
  - Fully fine-tuning SAM's encoder costs 4.42 (47.19 vs 51.61). —
    [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- It notes that LoveDA "focuses on land cover categories rather than well-defined foreground objects" and scores lower
  there. It runs no cross-dataset test and no equal-label supervised baseline, and has no limitations section. —
  [ViRefSAM](https://arxiv.org/html/2507.02294v1)

**RemoteSAM, arXiv 2505.18022 (FT)**
- Not a few-label method. A referring-segmentation foundation model trained on RemoteSAM-270K (270K image-text-mask
  triplets, 297 categories), with labels largely generated by VLMs and expert models. LoveDA is a training source. —
  [RemoteSAM](https://arxiv.org/html/2505.18022)
- Unseen-dataset semantic segmentation (Table 2): Vaihingen 46.0, UDD5 45.6 (below SegEarth-OV's 50.6), DeepGlobe
  60.5. It does not verify that test classes are absent from training. No few-shot setting, no variance. Its own
  caveat: "a significant number of unreliable samples among the generated pseudo-labels". —
  [RemoteSAM](https://arxiv.org/html/2505.18022)

**SegEarth-R1, arXiv 2504.09644 (ABS)**
- Geospatial pixel reasoning: an LLM plus mask generator, supervised fine-tuning on EarthReason (5,434 masks, > 30,000
  implicit queries). It is a reasoning and referring model, not few-label adaptation. — [SegEarth-R1](https://arxiv.org/abs/2504.09644)
- Follow-up work criticises it as SFT-dependent and less robust to distribution shift (search summaries of
  [RemoteReasoner](https://arxiv.org/pdf/2507.19280) and [GRASP](https://arxiv.org/pdf/2508.17102); not verified in
  full text).

**DINOv3 (Siméoni et al., Meta), arXiv 2508.10104, §8 "DINOv3 on Geospatial Data" (FT-p: §8 read; the last 34k
characters are unread)**
- SAT-493M: 493M 512×512 Maxar RGB images at 0.6 m. The 7B model is distilled into a ViT-L. — [DINOv3](https://arxiv.org/html/2508.10104v1)
- *Frozen-backbone high-resolution results (Table 19):*

  | model | LoveDA mIoU | iSAID mIoU | DIOR mAP |
  |---|---|---|---|
  | Sat ViT-L | 54.4 | 62.9 | 72.7 |
  | Sat 7B | 55.3 | 64.8 | 76.6 |
  | **web** 7B | 56.2 | 71.4 | 80.5 |

  GEO-Bench segmentation mean (Table 18): web 7B 75.9, Sat 7B 75.0. The satellite model wins on canopy height
  (Table 17) and m-forestnet. — [DINOv3](https://arxiv.org/html/2508.10104v1)
- The section reports **no few-shot or low-label experiment and no zero-shot dino.txt result on RS**. —
  [DINOv3](https://arxiv.org/html/2508.10104v1)
- [Model card](https://huggingface.co/timm/vit_7b_patch16_dinov3.sat493m) (search summary): GEO-Bench segmentation
  average 75.0 (7B) and 74.5 (ViT-L).

**DINOv3-based OVSS and few-shot work in RS (ABS)**
- *DINO Soars / CAFe-DINO* (Faulkenberry & Prasad, CVPR 2026 MORSE workshop, arXiv 2605.03175): DINOv3 + dino.txt with
  cost aggregation, fine-tuned on an "RS-targeted subset of COCO-Stuff". It claims state of the art on unnamed RS
  datasets. The PDF exceeded the fetch limit and its tables were not read. — [DINO Soars](https://arxiv.org/abs/2605.03175)
- *SegRAG* (Boudiaf et al., arXiv 2605.17630): training-free SAM 3 + a class-indexed DINOv3 ViT-L feature bank built
  from a few annotated references, turned into point prompts. Its own evaluations are ADE20K, Cityscapes, LVIS and
  AgML, with no RS (search summary). Its RS numbers come only from Heo & Park's Table 1. —
  [SegRAG](https://arxiv.org/abs/2605.17630)

**ConceptBank (Pei et al., arXiv 2602.06333; PROJ `docs/CONCEPTBANK.md`, full text and code read 27 Nov)**
- Frozen SAM 3. Per-class prototypes from the **whole training split** (LoveDA 2,522 images) and label-weighted fusion
  of synonym phrases into one text embedding per class. Per-class background thresholds come from labels. —
  [ConceptBank](https://arxiv.org/html/2602.06333)
- LoveDA 49.4, Potsdam 60.5, Vaihingen 63.0, against SegEarth-OV3 as it reproduced it: 47.4 / 57.8 / 60.8. It reports
  no few-shot ablation, no unseen classes and no cross-dataset transfer (PROJ reading). —
  [ConceptBank](https://arxiv.org/html/2602.06333)

**Other SAM 2 few-shot work found (ABS)**
- FSSAM ("Unlocking the Power of SAM 2 for Few-Shot Segmentation", ICML 2025, arXiv 2505.14100) and SANSA (arXiv
  2505.21795): SAM 2 few-shot on natural-image benchmarks, with no RS focus in their abstracts. —
  [FSSAM](https://proceedings.mlr.press/v267/xu25an.html); [SANSA](https://arxiv.org/pdf/2505.21795)
- MapSAM2 (arXiv 2510.27547) notes that SAM 2's memory "remains empty" on single images. —
  [MapSAM2](https://arxiv.org/html/2510.27547v1)
- No 2025-2026 paper was found that uses SAM 2 memory for few-shot RS semantic segmentation (two searches).

### Inferences
- The strongest evidence on SAM 3 few-label adaptation for RS land cover rests on one paper (Heo & Park). Its own
  table shows the failure regime: on LoveDA, the most "stuff"-like benchmark, learned queries are below zero-shot at 1
  and 5 shots. Exemplar baselines are below zero-shot on LoveDA, OpenEarthMap and UDD5.
- On RS, visual exemplars help objects (DIOR box-only 67.35 vs text 11.67) but do not help land cover (FSS-SAM3, SegRAG
  below text zero-shot on LoveDA, OEM, UDD5; ViRefSAM LoveDA-2i 28.6). One plausible reading is that an exemplar box
  or a single mask does not define an amorphous class. This is inferred across papers, not tested by any of them.
- DINOv3's satellite variant does not beat its web variant on high-resolution semantic tasks (LoveDA 55.3 vs 56.2,
  iSAID 64.8 vs 71.4) and gives no low-label numbers. A "satellite-pretrained backbone" therefore has no reported
  few-label advantage for RS segmentation.

### Gaps
- ViTA-SAM's training classes and source domain are not stated in the text the fetch tool saw. Whether its DeepGlobe
  classes are novel is unknown.
- The last part of ViRefSAM (about 21k characters) and of the PV paper (about 22k characters) were not read; a
  limitations passage there cannot be ruled out.
- DINO Soars tables, SegEarth-R1 full text, FSSAM and SANSA full texts were not read.
- No paper that studies forgetting of SAM 3's open vocabulary after RS adaptation was found (two searches); see §2.

---

## 2. After adaptation, do they measure the open vocabulary (never-labelled classes)? Is forgetting reported?

### Takeaway
**No 2025-2026 RS paper found measures never-labelled classes after adapting SAM 3, or reports forgetting.**
- Heo & Park come closest: on iSAID, 11 of 16 classes are never enrolled and keep their names. They report only the
  16-way mIoU, not those classes. Their frozen-model design cannot forget by construction, except through argmax
  competition, which is unmeasured.
- The episodic papers measure "novel classes" in the few-shot sense, which is a different quantity.
- Forgetting of open vocabulary after adaptation is measured in natural-image detection and segmentation (kNN-CLIP,
  ZiRa, DitHub), not in RS segmentation with SAM 3.

### Cited Findings
- Heo & Park: iSAID full 16-way mIoU 27.4 → 42.7 (5 shots); non-enrolled class IoU not reported separately; no
  forgetting discussion. On the other seven datasets every class is enrolled, so no never-labelled class exists there.
  — [Heo & Park](https://arxiv.org/html/2607.25563)
- Blushtein-Livnon et al. (2512.15564): performance outside the four fine-tuned targets is not evaluated. Fine-tuning
  unfreezes the **text encoder** and mask decoder, the parts that would carry other words. —
  [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- PV paper (2608.10801): "focused on a single target category"; no open-vocabulary retention test, with the text
  encoder unfrozen. — [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- ViTA-SAM: retained open-vocabulary ability is not measured; text prompts are template-based. —
  [ViTA-SAM](https://arxiv.org/html/2610.25641)
- ViRefSAM: test classes are disjoint from its base classes (iSAID-5i, LoveDA-2i). That is episodic novel-class
  transfer with a mask exemplar at test time, not open-vocabulary naming. — [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- RemoteSAM claims "segmentation on unseen categories" but does not verify that the test classes are absent from its
  270K training set; LoveDA was a training source. — [RemoteSAM](https://arxiv.org/html/2505.18022)
- kNN-CLIP (2024, natural images): continued training on new classes causes "concept forgetting, i.e., degradation of
  the open-vocabulary performance by a large margin" (search summary). — [kNN-CLIP](https://arxiv.org/pdf/2404.09447)
- Generalized few-shot RS segmentation benchmark (OpenEarthMap extension; Broni-Bediako et al., arXiv 2409.11227,
  Sep 2024, so outside the 2025-2026 window): it requires adapting to novel classes "while maintaining performance on
  the training base classes". Shots, metrics and results were not on the abstract page (ABS). —
  [GFSS RS benchmark](https://arxiv.org/abs/2409.11227)
- Detection prior art that does measure retention (ZiRa: zero-shot COCO after ODinW adaptation; DitHub: class modules
  chosen by query word) is recorded from full texts in PROJ `docs/PRIOR_ART_SCOPE.md`, in detection, not RS
  segmentation. — [ZiRa](https://arxiv.org/abs/2403.01680); [DitHub](https://arxiv.org/abs/2503.09271)

### Inferences
- The gap is real in the RS + SAM 3 literature found: the methods that change shared weights (Blushtein-Livnon,
  text encoder unfrozen) never test other words. The method that keeps the weights frozen (Heo & Park) never reports
  the never-enrolled classes. The remedies themselves (query-routed modules, frozen fallback) are prior art in
  detection, so a new method would need to claim the **measurement in a multi-class land-cover argmax**, or a new
  mechanism, not "retention" in general.
- The project's own runs (scope Z1–Z6, negatives N1–N5, anchor A1–A5; `results/sam3ft/`) already measure this quantity
  for fine-tuned SAM 3. That puts the project ahead of the published RS literature on this point. It is a measurement
  claim with detection prior art for the remedy.

### Gaps
- The GFSS RS benchmark's numbers (base vs novel mIoU, and whether base classes are forgotten) were not read.
- No search result covered forgetting after LoRA or adapter tuning of SAM 3 or SAM 2 in RS specifically. Absence
  across two searches is not proof.

---

## 3. Do they compare at equal labels against fine-tuning the decoder, a supervised student, or post-hoc calibration?

### Takeaway
None of the papers compares all three. **No paper compares against post-hoc calibration** (per-class threshold or
scale) on the same labels. Only Blushtein-Livnon et al. (2512.15564) train a supervised network at the same budget
(ResUNet). Only ViRefSAM ablates full encoder fine-tuning. Heo & Park's only supervised reference is a full-data
SegFormer-b0, with numbers copied from another paper.

### Cited Findings
- Heo & Park:
  - **no** decoder fine-tuning, **no** supervised network on the same shots, **no** per-class threshold fitted;
  - the threshold is fixed at SegEarth-OV3's per-dataset values;
  - "fully supervised" SegFormer-b0 numbers are on full data, copied from SegEarth-OV3 (e.g. UAVid 59.7 and VDD 62.9,
    both below their own 5-shot 69.6 and 75.8, which suggests a protocol mismatch in the copied row).
  - The PROJ reading notes their claim that a per-category threshold "cannot reproduce the gain" is argued from AUPRC,
    not measured. — [Heo & Park](https://arxiv.org/html/2607.25563); PROJ `docs/PRIOR_ART_PROMPTS.md`
- Blushtein-Livnon et al. 2512.15564: ResUNet at FT100/200/300, with RSt FT300 IoU 60.46, below the SAM 3
  configurations. There is an unexplained "PV" vs "SP" row (69.81 vs 38.31). Single runs. —
  [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- PV paper 2608.10801: no supervised baseline at equal labels. —
  [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- ViRefSAM: no equal-label supervised baseline. Fully fine-tuning SAM's image encoder: 47.19 vs 51.61 (Table VIII
  context). — [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- Tsai et al.: compared against episodically trained FSS methods and SAM-based methods, not against fine-tuning on the
  support. — [Tsai et al.](https://arxiv.org/html/2604.05433)
- ViTA-SAM: compared against FSS methods (DFN, ISA, ...); no fine-tuning or calibration arm. —
  [ViTA-SAM](https://arxiv.org/html/2610.25641)
- ConceptBank fits per-class background thresholds from labels inside the method, but does not compare against
  calibration alone (PROJ). — [ConceptBank](https://arxiv.org/html/2602.06333)

### Inferences
- In the literature found, "few-shot adaptation" is never priced against "fit thresholds/scale on the same shots" or
  "train a small network on the same shots". The project's equal-label results (Stage B/C/D, F1 of the fine-tune
  pre-registration) answer exactly this. Fine-tuned SAM 3 beats the fused published model at 25 tiles on 5 of 5, and
  FTS beats both. The literature has no counterpart.

### Gaps
- Whether Heo & Park's released code supports threshold refitting was not checked here (the project's Stage D ran it
  unmodified).

---

## 4. Do they test labels from one region applied to another (cross-region), or only the evaluated area?

### Takeaway
Only the PV paper (2608.10801) tests transfer to other regions (France, Queens) after fine-tuning, for one object
class. Every multi-class or few-shot paper draws support from the same dataset as evaluation (usually its training
split). Heo & Park list "cannot track appearance shifts" as a limitation but do not test it.

### Cited Findings
- PV paper: external France (Google 0.10 m; IGN 0.20 m) and Queens, NY datasets are evaluated with the same prompts
  and budgets. — [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- 2512.15564: four targets at four locations (Negev, California, Lahav Forest, Dead Sea), each fine-tuned and tested at
  its own location. Aerial vs WorldView comparison (Table III) for 2 targets. No geographic hold-out. —
  [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- Heo & Park: support from the same dataset's training split. Own limitation: addresses are fixed per dataset and
  "cannot track appearance shifts". — [Heo & Park](https://arxiv.org/html/2607.25563)
- ViRefSAM: no cross-dataset transfer. — [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- Dabaja & Celik: one exemplar drawn from **the same image** as the query, which is the most in-area protocol possible.
  — [Dabaja & Celik](https://arxiv.org/html/2607.09583)
- DINOv3: no cross-region or low-label test in §8. — [DINOv3](https://arxiv.org/html/2508.10104v1)

### Inferences
- Cross-region few-label adaptation of SAM 3 for multi-class land cover is untested in the literature found. The
  project's G3 (LoveDA regions: fused − tuned −1.80 at 25 tiles, nothing beats zero labels) and the queued
  one-region fine-tune (R1–R4) are the only measurements known here. Heo & Park's stated limitation predicts the same
  failure.

### Gaps
- The PV paper's cross-region numbers were not extracted by the fetch tool (only that they exist).

---

## 5. How is the label budget defined, how many support draws, what variance?

### Takeaway
Budgets are counted in five incompatible units:
- support masks per category (Heo & Park);
- objects or tiles, ambiguous (2512.15564);
- tiles (PV paper);
- one mask or box per binary episode (ViRefSAM, Tsai, ViTA-SAM);
- one box per present class in the same image (Dabaja & Celik).

Two papers repeat over support draws: Heo & Park (3 draws, SD) and Dabaja & Celik (7 seeds). The rest are single
values. This repeats gap 1 and gap 4 of the existing report and is listed only for completeness.

### Cited Findings
- Heo & Park: SD over three draws. It is large where the method fails: LoveDA 5-shot ±3.7; Potsdam 1-shot ±4.6;
  VDD 1-shot ±8.3; soccer field ~±10. — [Heo & Park](https://arxiv.org/html/2607.25563)
- Dabaja & Celik: 7 seeds, mAP within ~0.2; vehicle large-instance AP 49.63 ± 5.17. —
  [Dabaja & Celik](https://arxiv.org/html/2607.09583)
- ViRefSAM, Tsai et al., ViTA-SAM, 2512.15564, RemoteSAM: no seeds or variance. —
  [ViRefSAM](https://arxiv.org/html/2507.02294v1); [Tsai et al.](https://arxiv.org/html/2604.05433);
  [ViTA-SAM](https://arxiv.org/html/2610.25641); [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)
- The PV paper gives distributions and tests (Friedman, Wilcoxon, 95% CIs in Fig. 8), but no repeated training seeds.
  — [Blushtein-Livnon et al. PV](https://arxiv.org/html/2608.10801)
- Dabaja & Celik's box-only arm uses image-level ground truth (it queries only present classes), so its one-shot
  budget hides a presence oracle. — [Dabaja & Celik](https://arxiv.org/html/2607.09583)

### Inferences
- No paper reports a label curve that crosses zero-shot except, implicitly, Heo & Park (1-shot average below
  zero-shot). The point where few-label adaptation starts to pay is not stated by any paper.

### Gaps
- None beyond those in the existing report.

---

## 6. Which multi-class, land-cover ("stuff") settings do they handle versus single-object episodes?

### Takeaway
Multi-class dense land-cover evaluation with SAM 3 adaptation appears only in Heo & Park (LoveDA, OpenEarthMap,
Potsdam, Vaihingen, UAVid, UDD5, VDD), and in DINOv3 with full-data frozen probing. Everything else is binary episodes
(ViRefSAM's LoveDA-2i, ViTA-SAM's DeepGlobe), single objects (Blushtein-Livnon) or instances and detection (Dabaja &
Celik). Several papers say themselves that stuff and amorphous classes are where they fail.

### Cited Findings
- ViRefSAM: LoveDA "focuses on land cover categories rather than well-defined foreground objects". It scores 28.60 /
  34.14 there against 53.06 / 55.74 on iSAID-5i. — [ViRefSAM](https://arxiv.org/html/2507.02294v1)
- Dabaja & Celik: harbor "visually complex, poorly bounded" (4.00 AP text, 24.50 multimodal); baseball diamond 0 under
  text; ground track field false positives on generic grass. — [Dabaja & Celik](https://arxiv.org/html/2607.09583)
- Heo & Park: visually hard field-type classes (baseball diamond, soccer field) recover less than with visual prompts.
  LoveDA is the dataset where the method falls below zero-shot. — [Heo & Park](https://arxiv.org/html/2607.25563)
- ViTA-SAM: DeepGlobe is the weakest of its four benchmarks (44.42 / 52.04 vs FSS-1000 87.71 / 88.83). Raw SAM 3 text
  gets 6.38 there. — [ViTA-SAM](https://arxiv.org/html/2610.25641)
- Tsai et al.: no stuff evaluation; negatives collapse predictions in multi-category COCO images. —
  [Tsai et al.](https://arxiv.org/html/2604.05433)
- Blushtein-Livnon et al.: "under-segmentation emerges as the dominant error mode", and the targets "do not cover the
  full spectrum of RS object types". — [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564)

### Inferences
- Few-shot SAM work is designed for things with boundaries: exemplar boxes, binary masks, instance AP. In a dense
  multi-class legend, the decision between classes (argmax, catch-all, threshold) is where land cover fails. No
  adaptation paper changes that decision; Heo & Park keep the published threshold.

### Gaps
- No paper isolates whether the LoveDA failure is the label unit (support patches with ≥ 1% coverage), the
  class definition, or SAM 3's recognition. This is untested.

---

## 7. Which limitations are shared, and does ANY paper already fix a given one?

### Takeaway
Eight limitations recur. Two are partly fixed somewhere:
- **variance over draws:** Heo & Park, Dabaja & Celik;
- **cross-region transfer:** the PV paper, single class.

Retention of never-labelled classes is addressed only in detection prior art (ZiRa, DitHub), not in RS segmentation.
The rest are fixed by no paper found.

### Cited Findings

Cross-paper table (✔ done, ✘ not done, ~ partial; read depth as in §1):

| paper (read depth) | what adapts | label unit | draws / variance | multi-class land cover | never-labelled classes measured | forgetting reported | equal-label: decoder FT / student / calibration | cross-region | RS data |
|---|---|---|---|---|---|---|---|---|---|
| Heo & Park 2607.25563 (FT) | 2 input tokens/class, frozen model | support masks / class | ✔ 3 draws, SD | ✔ 7 datasets | ~ iSAID 11/16 unenrolled, not reported apart | ✘ | ✘ / ✘ (full-data copy) / ✘ | ✘ | ✔ |
| Tsai et al. 2604.05433 (FT) | nothing (canvas prompts) | 1 box per episode | ✘ | ✘ binary | novel FSS folds only | ✘ | ✘ | ✘ | ✘ |
| ViTA-SAM 2610.25641 (FT) | alignment module, memory | 1/5 masks per episode | ✘ | ✘ binary (DeepGlobe) | split not stated | ✘ | ✘ | ✘ | ~ DeepGlobe |
| Blushtein-Livnon 2512.15564 (FT) | text enc. + mask dec. (+ geometry) | "objects"/tiles, ambiguous | ✘ | ✘ single target | ✘ | ✘ | ✘ / ~ ResUNet / ✘ | ✘ | ✔ |
| Blushtein-Livnon PV 2608.10801 (FT-p) | text enc. + mask dec. | tiles (200–700) | ~ CIs, no seeds | ✘ single target | ✘ | ✘ | ✘ | ✔ France, Queens | ✔ |
| Dabaja & Celik 2607.09583 (FT) | nothing | 1 box/class, same image | ✔ 7 seeds | ✘ instances | ✘ | n/a | ✘ | ✘ | ✔ |
| ViRefSAM 2507.02294 (FT-p) | adapter + prompt encoder | 1/5 masks per episode | ✘ | ✘ binary (LoveDA-2i) | novel FSS folds | ✘ | ~ encoder FT ablation / ✘ / ✘ | ✘ | ✔ |
| RemoteSAM 2505.18022 (FT) | full model, 270K pseudo-labels | not few-shot | ✘ | ✔ (unseen datasets) | claimed, unverified | ✘ | n/a | ~ unseen datasets | ✔ |
| DINOv3 §8 2508.10104 (FT-p) | frozen probe heads | full training sets | ✘ (not stated) | ✔ LoveDA | n/a | n/a | n/a | ✘ | ✔ |
| ConceptBank 2602.06333 (PROJ) | text embedding fusion + thresholds | whole training split | ✘ | ✔ | ✘ | n/a | ✘ | ✘ | ✔ |
| SegRAG 2605.17630 (ABS) | nothing (DINOv3 bank → points) | few references | in Heo & Park only | via Heo & Park | ✘ | n/a | ✘ | ✘ | via Heo & Park |
| DINO Soars 2605.03175 (ABS) | fine-tuned on COCO-Stuff subset | source labels | unknown | unknown | unknown | unknown | unknown | unknown | ✔ |

Sources: [Heo & Park](https://arxiv.org/html/2607.25563); [Tsai et al.](https://arxiv.org/html/2604.05433);
[ViTA-SAM](https://arxiv.org/html/2610.25641); [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564);
[PV](https://arxiv.org/html/2608.10801); [Dabaja & Celik](https://arxiv.org/html/2607.09583);
[ViRefSAM](https://arxiv.org/html/2507.02294v1); [RemoteSAM](https://arxiv.org/html/2505.18022);
[DINOv3](https://arxiv.org/html/2508.10104v1); [ConceptBank](https://arxiv.org/html/2602.06333);
[SegRAG](https://arxiv.org/abs/2605.17630); [DINO Soars](https://arxiv.org/abs/2605.03175).

Shared limitations, with whether any paper fixes each:

1. **Open vocabulary after adaptation is unmeasured**: no RS paper reports never-labelled classes or forgetting.
   *Fixed by:* none in RS. Detection only: ZiRa, DitHub (PROJ `docs/PRIOR_ART_SCOPE.md`).
2. **Adaptation can fall below zero-shot, with no guard.** Heo & Park LoveDA 1/5-shot, UDD5 5-shot; exemplar
   baselines on OEM, UDD5, LoveDA; text FT300 below FT200 in 2512.15564; the PV paper's text pipeline declining past
   ~400. *Fixed by:* none. No paper has a rule that keeps the zero-shot model where adaptation does not pay. —
   [Heo & Park](https://arxiv.org/html/2607.25563); [Blushtein-Livnon et al.](https://arxiv.org/html/2512.15564);
   [PV](https://arxiv.org/html/2608.10801)
3. **Stuff / land-cover classes are the failure regime** (LoveDA-2i, DeepGlobe, harbor, fields). *Fixed by:* none.
   Heo & Park propose routing by failure type as future work. — [ViRefSAM](https://arxiv.org/html/2507.02294v1);
   [Heo & Park](https://arxiv.org/html/2607.25563)
4. **The decision rule (background threshold, presence, argmax) is left as published.** Heo & Park keep per-dataset
   thresholds, and Dabaja & Celik show the presence head is weak (AID Top-1 38.70%). *Fixed by:* ConceptBank fits
   per-class thresholds, but with the whole training split. — [Heo & Park](https://arxiv.org/html/2607.25563);
   [Dabaja & Celik](https://arxiv.org/html/2607.09583); [ConceptBank](https://arxiv.org/html/2602.06333)
5. **No equal-label comparison against decoder fine-tuning, a supervised student, or calibration.** *Fixed by:* none
   fully; ResUNet only in 2512.15564.
6. **Adaptation is fixed per dataset and does not follow appearance shift; cross-region transfer is untested.**
   *Fixed by:* the PV paper tests transfer (single class), but nothing adapts to the shift.
7. **Memory and negative-exemplar mechanisms fail on disjoint images.** Tsai §7 (pseudo-video failed; negatives
   66.6 → 44.7); MapSAM2's note that memory is empty on single images. *Fixed by:* ViTA-SAM trains an alignment
   module and memory, but only in binary episodes without variance. — [Tsai et al.](https://arxiv.org/html/2604.05433);
   [ViTA-SAM](https://arxiv.org/html/2610.25641)
8. **Label units are incompatible and draws are rarely repeated.** *Fixed by:* partly, Heo & Park (3 draws) and
   Dabaja & Celik (7 seeds).

### Inferences
Gaps a new method could fix, ranked by how directly the papers' own evidence supports them:
- **(a) Few-label adaptation that cannot fall below the zero-shot model, class by class, in a multi-class land-cover
  argmax.** This is supported by limitation 2 in three papers.
  - It needs a selection rule decided on the labelled tiles: per class, adapted vs published query or weights.
  - That is close to query-routed modules (DitHub) and to the project's "scope", so the novelty would be the
    per-class *gated* choice for stuff classes and its measurement, not routing itself.
- **(b) Adaptation measured on never-labelled classes in RS** (limitation 1). The project's scope / negatives / anchor
  results already measure it for fine-tuned SAM 3. No RS paper does, so this is the clearest place where the project
  leads. It is a measurement, with detection prior art for the remedies.
- **(c) A text + visual hybrid for stuff classes** (limitations 3 and 7). Heo & Park name routing by failure type as
  future work. The evidence that visual exemplars hurt land cover (FSS-SAM3 and SegRAG below zero-shot) argues
  against an exemplar-first design for stuff, so a new method should not assume exemplars help there.
- **(d) Cross-region few-label adaptation for multi-class land cover** (limitation 6). Untested in the literature; the
  project's G3 result predicts failure (−1.80 at 25 tiles). Any method here must first beat that recorded negative.
- **(e) Adapting the decision rule rather than the representation** (limitation 4). No adaptation paper touches it,
  but the project's closed results (label-free calibration closed; the scale is worth +1 to +6 with labels) mean
  this is a measurement contribution, not a new method.

Two or more closed project results predict failure for (d) (G3; the cross-dataset combiner X1) and for any
label-free version of (e) (Idea 1; Stage 0). Under CLAUDE.md §1, these should not be run without naming what is
different.

### Gaps
- The search for a 2026 paper that fine-tunes SAM 3 on multi-class RS land cover found none beyond the papers above
  (one extended search). ProC-SAM3 (arXiv 2606.21863, IEEE GRSL) adapts SAM 3's text-prompt interface but is not
  few-label (search summary only) — [ProC-SAM3](https://arxiv.org/abs/2606.21863).
- The SANSA and FSSAM full texts were not read; their RS behaviour is unknown.
- The GFSS RS benchmark's (2024) results on base-class retention were not read, and it is outside the 2025-2026
  window.
