# Pre-registration: concept-bank decoding on frozen SAM 3, stage 1 (the peeking ceiling)

**Written 27 Nov 2026, before any bank score map exists.** The commit hash is the timestamp. Code:
`scripts/concept_ceiling.py` (fit and scoring), `scripts/cache_word_scores.py` (GPU cache; `--tiles` and `bank` added
today), `configs/concept_bank.json` (the bank, fixed now), runner `scripts/run_concept_bank.sh` (waits for the current
GPU queue). Nothing in this file is changed after the run starts. A failed prediction is reported as failed.

CPU checks already passed:
- `concept_ceiling.py --self-test`:
  - a synthetic world where a bank concept separates two classes the legend cannot: the bank probe gains +66 points;
  - a noisy world where only the legend carries information: gain +0.0, split-half −0.1;
  - IoU equals brute force.
- `cache_word_scores.py --self-test` (word order with a bank, refusal of duplicates and commas, max composition).
- An end-to-end run of `score` on a fake Potsdam bank cache (recorded legend channels plus three random channels;
  scratchpad only, not a result):
  - all gates pass (max |Δ| 0.0000, agreement 1.00000, P_A 64.80 vs 64.80);
  - random bank channels add nothing: Cs − L +0.00 peeking, −0.02 split-half;
  - the arms run in about 1 min of CPU.

## 1. Why

The equal-label paper's claim is that the best use of a few labelled tiles is to adapt SAM 3 itself (fine-tune after
the encoders, then fuse a small network). Its measured price is that **classes nobody labelled lose** after
fine-tuning: LoveDA −10.48, Vaihingen −18.41, UAVid −4.89, DLRSD −4.81 (F6). A method that adapts the *legend* instead
of the *weights* would not pay that price by construction. SAM 3 answers any short noun phrase, so a class could be
re-defined from the score maps of many concepts: "agricultural = farmland + greenhouse + paddy field − lawn". This would
be few-label adaptation with no weight change. A new or changed legend would need only a refit on cached maps, and the
fitted definitions could be read.

The ceiling rule (CLAUDE.md) says: measure what perfect knowledge of the weights buys before building the method. This
stage is that ceiling: the weights are fitted on the very tiles they are scored on.

## 2. Prior work, read 27 Nov (what is not ours)

| work | what it does | how read | what it leaves |
|---|---|---|---|
| **ConceptBank**, Pei et al., arXiv 2602.06333 (preprint) | frozen SAM 3. An LLM writes synonyms and attribute variants of each class name, "conditioned on the dataset documentation", and must not add "new visual concepts". Candidates are ranked by Dice against ground-truth masks of the **target training split**, and the top ones fused as **text embeddings** with softmax weights. It reports LoveDA 49.4, Potsdam 60.5, Vaihingen 63.0 against its SAM 3 at 35.6, 54.1, 49.1 | HTML, first ~40% verbatim, rest as a summary | concepts outside the class's own name; output-side combination; a few-label budget; never-labelled classes |
| CoCo-SAM3, Chen et al., arXiv 2604.19648 (preprint) | training-free; per-class SAM 3 logits plus a Perception-Encoder semantic prior over LLM synonyms. "Without introducing any new visual categories" | HTML, first half verbatim | no labels, no extra concepts |
| PCM / UNVEIL, Wu et al., arXiv 2611.25747 (preprint) | promptable concept maps (shadow, mirror, edges ...) from SAM 3 with trained presence modules | HTML, ~70% verbatim | no combination of concept maps into classes; no remote sensing |
| ActiveSAM (2606.16996), Open-V (2606.09474) | label-free decoding over the vocabulary's own scores | parts read (round 3) | — |
| our VOCAB_CALIBRATION (26 Sep) | label-chosen synonym sets, max composition, LoveDA | own record | — |
| concept-bottleneck models (LaBo, LF-CBM, SALF-CBM, DCBM) | image classification | search summaries | dense prediction |

**Consequence:** "label-fitted combinations of concepts on frozen SAM 3" is **not new** (ConceptBank). What this test
can still make ours is narrower. The bank's information may come from **concepts that are not names of the class**,
including concepts of *other* things ("shadow", "greenhouse"), combined on the **score maps** with weights fitted from
a **few tiles**. Our measured target is the unlabelled-class price of fine-tuning. Before any claim, ConceptBank must be
read in full and run as a baseline (its code is released: `pgsmall/ConceptBank`, not yet inspected).

## 3. Closed results that predict failure (the rule requires the list)

1. **Stage 0 C1 ⛔ (7 Nov):** an in-domain probe on the legend's own score maps, thresholded with peeking, added
   +0.51 (LoveDA), +1.03 (Potsdam) over the peeking per-class τ.
2. **VOCAB_CALIBRATION ⛔ (26 Sep):** label-chosen words from a 36-word synonym pool on top of both levers, VC − C
   +0.25 on LoveDA. The peeking ceiling was +2.26.
3. **Specialist panel and tree specialist ⛔ (11-12 Nov):** maps of single concepts from other models are weaker than
   SAM 3's own on these images.

That is **two or more**, so the rule forbids the run unless something is different. **What is different:**
1. and 2. used only the legend's names and their synonyms; this bank has 133 channels the legend does not contain
(other land uses, objects, materials, illumination). Whether SAM 3's maps for non-legend concepts carry information
the legend's maps lack has never been measured. Arm L reproduces closed result 1 in this test's own setting, so the
difference is measured, not assumed.

**My forecast (written now, not a bar):** K1 fails on LoveDA. I expect the bank to add +0.5 to +2.0 over L, because
the score maps' room above the peeking τ was small in Stage 0. If so, the direction closes for about 3 GPU-hours.

## 4. Design

- **Datasets:** LoveDA and Potsdam. They are the two primary benchmarks with the largest fine-tuning unlabelled-class
  losses (LoveDA) or the largest lever gains (Potsdam). Why not all five: the ceiling decides whether stage 2 exists;
  two datasets with opposite behaviour under the levers suffice to stop.
- **Tiles:** draw 0 of the recorded fair-eval split: 200 calibration and 300 EV300 tiles (Stage B's evaluation tiles),
  at stride 8 (LoveDA, 1024 px) and stride 4 (Potsdam, 512 px), both 128 × 128 per tile.
  - Why not the record's stride 2: 144 channels at stride 2 is about 38 GB per dataset, uncompressed, and the disk has 17 GB free.
  - The published arms are recomputed on the same grid, so every comparison is within one grid.
  - The calibration tiles are cached now for stage 2, but they are not used in stage 1.
- **Bank** (`configs/concept_bank.json`, 136 phrases, 133 per dataset after removing that dataset's legend words):
  - generic remote-sensing nouns, written before any bank map exists, not chosen on any result;
  - the same list for both datasets.
  - Why not an LLM-generated or class-conditioned bank: that would be ConceptBank's step, and a class-conditioned list
    already encodes the answer; a generic bank tests SAM 3's concept maps, not the list-writer.
- **Features:** log(score + 0.001) of each channel, standardised; the score is the segmentor's per-query
  max(P_sem, P_inst) · S_pres. Why log: the scale lever is an additive bias in log score.
- **Fit:**
  - class-balanced multinomial logistic regression, L-BFGS for 300 iterations, L2 1e-4, on 2000 labelled pixels per
    tile (seeded);
  - the catch-all is a class of the fit; decision is the argmax over all classes.
  - Why linear: the "definition" claim needs readable weights. A non-linear probe would be a network on score maps,
    and that is Stage 0's closed head.
- **Arms** (land-cover and full mIoU on all labelled EV300 pixels):

| arm | what | role |
|---|---|---|
| P_A | published (legend words by max, published τ) | gate and reference |
| P_C | the record's draw-0 scale and thresholds (200 calibration tiles, honest) | **K1's comparator** |
| P_C* | scale and thresholds fitted on EV300 itself (peeking) | descriptive |
| L | probe on the legend's own word channels (peeking) | **K2's comparator**; reproduces closed result 1's question |
| Cp | probe on legend + bank, weights ≥ 0 (peeking) | descriptive only (see the self-test note) |
| Cs | probe on legend + bank, signed (peeking) | **the ceiling** |
| L_h, Cp_h, Cs_h | the same fitted on half the EV300 scenes and scored on the other half, both ways | descriptive: how much of the ceiling survives without peeking |

**Dropped before any real run (self-test finding, 27 Nov):** I had planned a prediction "signed weights beat
positive-only by ≥ 1.0", to separate this from ConceptBank's non-negative fusion. The synthetic world showed it
cannot be told apart. In a multinomial argmax, a negative weight on class c can be replaced by positive weights on
its rivals: the positive-only probe reached the signed probe's 100.0 on a world built around a negative concept. Cp is
therefore reported but tests nothing.

## 5. Gates (hard stops; root cause before anything is read)

- **G-gt:** the bank cache's ground truth equals the recorded cache's at the same stride, on all 300 EV300 tiles.
- **G-leg:** the legend channels composed by max equal the recorded class scores: max |Δ| ≤ 0.02 (both float16),
  argmax agreement ≥ 0.999 on labelled pixels.
- **G-PA:** P_A from the bank cache is within 0.05 land-cover of P_A from the recorded cache on the same grid.
- **Budget:** the smoke test (2 LoveDA tiles) projects the GPU time. Above 8 h, or below 8 GB free disk, the runner
  stops with ASK_USER.

## 6. Predictions and bars (land-cover mIoU; both datasets must pass)

| | prediction | bar |
|---|---|---|
| **K1** ⭐ | the ceiling clears the honest levers: Cs − P_C | ≥ +3.0 on both |
| **K2** ⭐ | the bank carries what the legend lacks: Cs − L | ≥ +1.5 on both |

Why +3.0: an honest few-label fit loses part of a peeking ceiling. Here the loss was 50-90% at 25 tiles: point budget,
tile selection, Stage A's split-half. Fine-tuning at 25 tiles is already +0.93 to +2.07 above the fused published
model. A ceiling below +3.0 over P_C cannot leave a few-label method in that range. Why +1.5: the bank's value must be
clearly above closed result 1's +0.51 / +1.03.

**Branch:**
- **K1 and K2 pass:** stage 2 may be pre-registered.
  - Honest fits at n = 5, 25 and 200 on the calibration tiles, three draws, scene intervals.
  - Comparators: P_C, the fused published model and FT.
  - The never-labelled-class unit of F6, a re-legend test, and ConceptBank run from its released code as the baseline.
  - Stage 2 needs the remaining three datasets' caches (more GPU time) and the user's go-ahead.
- **Either fails:** concept-bank decoding on SAM 3's score maps is **closed** on these datasets. No second bank,
  feature, regulariser or fit is tried on these tiles. The paper gains one sentence (the bank adds X over the
  legend's own maps), not a method.

Reported whatever happens (descriptive): full mIoU for every arm; split-half rows; per-class IoU; the five largest
positive and negative weights per class; Cs − P_C*.

## 7. Cost

- Smoke-measured before the run. Expected about 0.06 s per query per tile, so about 9-10 s per tile at 140 queries and
  about 2.5-3 h for 1000 tiles.
- Disk about 1.5 GB per dataset (float16, compressed, 128 × 128 × 140).
- CPU scoring: about 10-20 min per dataset.

## 8. Decisions (also in `docs/DECISIONS.md`, row C-bank)

| decision | why | not taken, and why | status |
|---|---|---|---|
| ceiling first, two datasets | the rule; two closed results predict failure | full stage 2 now: about 10+ GPU-hours on unknown room | argued |
| generic bank, fixed now | tests SAM 3's concept maps, not a list-writer | LLM or class-conditioned bank: ConceptBank's step, and it leaks the answer | argued |
| linear probe, log scores | readable definitions; the scale lever is log-additive | MLP or CNN on maps: Stage 0's closed head | argued |
| K1 against honest P_C | stage 2 must beat the levers honestly | against P_C*: a peeking-vs-peeking bar, reported descriptively | argued |
| no signed-vs-positive test | the self-test showed it is not identifiable in a multinomial argmax | keep it: a test that cannot fail | measured (synthetic) |
| stride 8 / 4 | the disk (17 GB free) | stride 2: about 38 GB per dataset, uncompressed | measured (arithmetic) |
