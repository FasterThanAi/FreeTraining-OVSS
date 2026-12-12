# Survey papers read in full (11 Dec 2026)

Read through a fetch tool from arXiv HTML (full text unless noted); quotes and numbers below are from the page text.
Supersedes the "unread" status of these entries in `docs/LIT_REVIEW_GAPS_2026-12.md`.

## Few-label / adaptation of SAM 3

**Kazakov, Javat, Cakir, "How Does SAM-3 Adapt? Capacity, Update Geometry, and Domain Transfer", arXiv 2611.27142 v1
(20 Nov 2026), ECCV 2026 MEDFMB Workshop.** Five datasets (MRI-Scler, CT-Colon, CT-Vessel with box prompts; LoveDA and
Apple DMS with class-name prompts, binary mask per class prompt). Methods: Full FT (all 840M), LoRA r 8 (4.28M, attention
projections of vision encoder, text encoder, geometry encoder, DETR enc/dec, mask decoder), QuanTA, HiRA, KRAdapter.
Full training sets; **no label-budget sweep, no few-shot**. LoveDA reported on the validation split, which also selected
the checkpoints. LoveDA DSC/IoU: Base .541/.430, Full FT .630/.515, LoRA .615/.495. "LoRA achieves the best DSC on four of
the five datasets"; "Full Fine-Tuning is strongest on LoveDA". Urban→Rural: Full FT highest cross-domain, LoRA smallest
drop (numbers only in a figure). **No forgetting measured**: no evaluation of classes absent from fine-tuning labels.
Update geometry (Sec. 5.2, Table 4): Full FT's dominant updated component is the DETR on LoveDA (77.15 %), LoRA's the vision backbone (61.99 % on LoveDA, 98.27 % on CT-Colon). Single training run per method. → Cite and position: our setting is few-label (5/25/200), measures never-labelled
classes, and compares against frozen uses; our FT trains after the encoders only (40.5M), theirs all weights.

**Hwang, Kim, Lee, Oh, Choe, "OVS Meets Continual Learning: Towards Sustainable Open-Vocabulary Segmentation" (ConOVS),
NeurIPS 2025, arXiv 2410.11536 v2.** fc-clip and X-Decoder; pre-train COCO, fine-tune on Cityscapes/ADE20K with full
labels; forgetting of COCO and zero-shot datasets (fc-clip fine-tuned on Cityscapes: COCO −22.7 PQ, ADE20K −10.3).
Repair: one expert decoder per incremental dataset, task vectors mixed **per input sample** by Gaussian likelihoods of
image and text embeddings. **No remote sensing; no case of classes left unlabelled inside the target dataset.** Section 7
(limitations) not read verbatim. → Cite as the closest repair; routing by input domain cannot see within-dataset
unlabelled classes.

**Dudda Nagaraju et al., "A Few Cases Are All You Need: ... Annotation-Efficient LoRA Fine-Tuning of MedSAM3",
arXiv 2608.18731 v1 (19 Aug 2026).** LoRA r 16 on vision, text, geometry encoders, DETR enc/dec, mask decoder (18.5M);
1, 2, 5, 10 training cases; single-class binary models per organ; baselines zero-shot SAM3/MedSAM3, specialists,
nnU-Net; **no full-FT comparison; classes absent from training not measured**. → Cite: the few-label question in
another domain, single-class.

**Malaisree et al., "SAM3-LoRA: ... Multi-Class Structural Defect Segmentation", arXiv 2609.00469 v1 (31 Aug 2026).**
LoRA r 16, α 32, lr 1e-4; text encoder **frozen on purpose** ("adapting the text encoder on it was found to erode the
prompt discrimination"); full training splits (431 / 563 images), no budget curve; baseline only frozen SAM 3; they note
positive-only training collapse ("prompting with an unrelated concept such as 'car' still returns the crack") but report
"no quantitative negative-prompt benchmark". → Cite: qualitative sign of our never-labelled-class collapse, unmeasured.

## 2026 training-free SAM 3 methods for RS-OVSS (all report the 8-benchmark average, background included)

| paper | change | label / tuning practice (from the text) | avg (SegEarth-OV3 row they use) | code |
|---|---|---|---|---|
| ROSE-SAM3, arXiv 2611.28112 (18 Nov 2026, submitted to TGRS) | up to 2 residual prompt words per class, chosen by a 5-fold rule on unlabelled calibration images | thresholds "fixed" (values and selection not stated); residual budget chosen from an mIoU sweep on four reported benchmarks | 57.3 (53.8, own rerun) | github.com/YanghuiSong/ROSE-SAM3 (not checked) |
| AdaSeg, arXiv 2611.37175 v3 (27 Nov / 3 Dec 2026) | Qwen3-VL-4B policy (SFT + GRPO on FLAIR labels) outputs a per-image configuration | source labels for training; hyperparameter sweep on Vaihingen (a reported benchmark), default is the best cell | 59.9 (53.4, published) | "will be released" |
| PhraseSAM, arXiv 2611.36989 (27 Nov 2026) | LLM-written phrases screened on an unlabelled pool + pairwise class correction | main setting fits on the **unlabelled test images**; "we tune the background floor for each dataset" (criterion not stated); sensitivity on the test sets | 60.5 (53.4 published; 54.0 own rerun) | github.com/crosage/phrasesam (not checked) |

SegEarth-OV3 baseline varies across papers: UAVid 54.7 (published) / 56.8 (ROSE rerun) / 60.1 (PhraseSAM rerun);
average 53.4 / 53.8 / 54.0. None reports catch-all-excluded mIoU or an equal label budget. Averaging conventions differ
(macro over per-dataset evaluators vs pooled confusion), so cross-paper averages are not strictly comparable.
