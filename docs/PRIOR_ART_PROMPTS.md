# Prior art for learned concept prompts on SAM 3 (search of 9 Nov 2026)

**Method.**
- Web search only: arXiv is blocked in the cloud session, and the session could not be moved to the environment that
  allows it.
- Entries come from abstracts and index pages. Full texts are **not yet read**; read them on the workstation before
  any contribution sentence is written.

| paper | what it does | how close to Stages A–C |
|---|---|---|
| Heo & Park, *Few-Shot Open-Vocabulary Remote Sensing Segmentation via Textual Inversion*, arXiv 2607.25563 (28 Jul 2026); **full text read below: frozen SegEarth-OV3** | Argues that much of open-vocabulary segmentation's gap on overhead imagery comes from the **text query**, not the model. Learns the query from a few examples by **textual inversion on a frozen model**; inference is text-only. Affected categories 3.9 → 39.4 mIoU on one benchmark. Beats few-shot visual-prompt methods on **eight remote-sensing datasets** (SegEarth-OV's protocol includes LoveDA, Potsdam, Vaihingen, UAVid). Baselines: zero-shot, name ensembles, two visual-prompt methods. | **Very close: same idea, same domain, same motivation.** Unread: which frozen model (SAM 3 or a CLIP pipeline), what is learned per class, shot counts, per-dataset numbers. |
| Zhou et al., *Mask to Concept (M2C)*, arXiv 2606.26711, MICCAI 2026, code github.com/Huster-Hq/M2C | Adds a **learnable vector to SAM 3's text concept embedding**, tuned from a few labelled images, with the backbone frozen; medical annotation (1-shot, 5-shot). | **Same mechanism on SAM 3**, different domain. |
| POT-SAM3, MICCAI 2026 | Prompt-only tuning of SAM 3 (learned prompt tokens, frozen backbone), electron microscopy, one-shot. | Same family (prompt tuning on SAM 3), different domain. |
| *Few-Shot Concept Prompt Learning for Segmentation Foundation Models via Visual Grounding* (FS-CPL), 2026 | Title only (seen in a survey list). | Possibly the same family; unverified. |
| Blushtein-Livnon et al., arXiv 2512.15564 | SAM 3 on remote sensing: text, geometric and hybrid prompts under lightweight fine-tuning (100 / 200 / 300 samples). Text-only is weakest. | Same model and domain; fine-tuning, not prompt learning; no calibration or student comparison. |
| *Promptable Concept Segmentation from Above*, arXiv 2607.09583 | SAM 3 zero-shot and one-shot evaluation on remote sensing, training-free. | Evaluation only. |
| *Few-Shot Semantic Segmentation Meets SAM3*, arXiv 2604.05433 | A frozen SAM 3 with spatial concatenation as a strong few-shot baseline. | Training-free baseline. |
| FoMA, CVPRW 2024 (recorded earlier in `docs/PROJECT_HISTORY.md`) | Foundation-model fusion for few-shot remote sensing. | Prior art for **student fusion**. |

## Full texts read (10 Nov 2026; PDFs supplied by the user)

### Heo & Park, arXiv 2607.25563v1 (TelePIX; code github.com/ROKMC1250/FewShot-OVRS-TI)

**Setup.**
- **Model:** a **frozen SegEarth-OV3**, the same model and pipeline as ours, with the published threshold per dataset:
  0.5 LoveDA/iSAID, 0.3 UAVid/VDD, 0.1 OEM/Potsdam/Vaihingen/UDD5.
- **Datasets:** iSAID, LoveDA, OpenEarthMap, Potsdam, Vaihingen, UAVid, UDD5, VDD.

**What is learned.**
- **Two pseudo-word input tokens per category**, in the token-embedding table's space. That is *before* the text
  encoder (textual inversion).
- The tokens are initialised from the class name and replace it.
- Training:
  - 300 Adam steps at learning rate 1e-2;
  - an EMA (decay 0.99) of the tokens is used as the final query;
  - the support is augmented with the eight rotations and flips of a square.
- Loss: BCE + soft Dice on a smooth-max fused score, a presence term (λ 0.5), and a negative term on other enrolled
  categories (λ 0.5).

**Labels.**
- 1, 5 or 10 **support masks per category**: train-split patches where the category covers ≥ 50 px and ≥ 1%.
- These are not fully labelled tiles.
- Three seeds.
- Evaluation is on the official split with every support patch removed.

**Results (Table 1, mIoU; zero-shot → 5-shot → 10-shot).**

| dataset | zero-shot | 5-shot | 10-shot |
|---|---|---|---|
| LoveDA | 47.4 | **42.9** (below zero-shot) | 48.3 |
| Potsdam | 57.9 | 64.6 | 65.5 |
| Vaihingen | 60.8 | 63.8 | 67.1 |
| UAVid | 58.6 | 69.6 | 68.7 |
| 8-dataset average | 54.0 | 60.4 | 62.0 |

- On iSAID, the five enrolled categories go from 3.9 to 39.4.

**Baselines.**
- Zero-shot.
- Name Ensemble (10 LLM names per class, pixelwise max).
- Two visual few-shot methods: SegRAG and FSS-SAM3.
- A *fully supervised* SegFormer-b0 reference trained on full data, with values copied from SegEarth-OV3.

**Not done:**
- **no per-class threshold or per-class scale fitted on the same labels**. Their claim that "a per-category threshold
  on the name cannot reproduce the gain" is argued from threshold-free AUPRC, not measured;
- **no supervised network trained on the same few shots**;
- no scene-level intervals;
- no test of harm to classes that were never labelled, except that iSAID's other classes keep their names;
- no cost comparison beyond "one-time enrollment".

### Zhou et al., M2C, arXiv 2606.26711v2, MICCAI 2026 (code github.com/Huster-Hq/M2C)

**Setup.**
- SAM 3 (official weights), frozen.
- y = SAM(x, TEnc(T) + E): a learnable vector E is **added to the text encoder's output**, initialised at zero. This is
  our Stage A residual's location and form, except that ours is per token and per word, plus a shared vector.
- Training: SAM 3's native loss (IoU + cross-entropy), AdamW at 5e-4 with cosine decay.
- 1, 5 or 10 shots.

**Domain and results.**
- **Binary** medical segmentation (Kvasir-SEG, ISIC-2017), measured by Dice.
- No multi-class argmax and no thresholds.
- Plus an uncertainty-driven human-in-the-loop annotation loop.

### What this settles

| | status |
|---|---|
| Learning SAM 3's concept embedding from a few masks (frozen model) | **published**: M2C, same location as ours |
| Doing it on frozen SegEarth-OV3 for remote sensing, on LoveDA / Potsdam / Vaihingen / UAVid | **published**: Heo & Park, same model and datasets |
| LoveDA does not benefit at 5 shots | **independently confirmed** (their 42.9 vs 47.4; our Stage A/B LoveDA weakness) |
| Learned prompts vs per-class thresholds **and scales** fitted on the same labels | **ours only** (Stage B). Thresholds alone do not reproduce the gain (consistent with their AUPRC argument). The scale recovers much of it at 25 tiles (P_C − P_B: Potsdam +6.0, UAVid +6.6), and there learned prompts lose to or tie the levers. |
| Learned prompts vs a student trained on the same labels, and inside student fusion | **ours only** (Stage C, running) |
| Effect on classes never labelled; scene intervals over three draws | **ours only** (Stage B) |

## Consequence (stated now, before Stage C is scored)

- **"Learning SAM 3's concept prompts from a few labels" is not a new method.**
  - M2C published the mechanism on SAM 3.
  - Heo & Park published few-shot textual inversion for open-vocabulary remote sensing on eight datasets, with our
    own motivation.
- **"Fusing a foundation model with a small supervised student" is not new either** (FoMA).
- **What none of these abstracts reports**, and Stages B–C measure:
  - equal-label comparisons, on the same tiles, of the five uses of labels: per-class thresholds, per-class scales,
    learned prompts, a trained student, and fusion;
  - a label curve with three draws and scene intervals;
  - the effect on classes never labelled;
  - whether learned prompts survive student fusion.

  This is an analysis contribution: "where a small label budget should go". It fits the audit paper's line, not a
  separate method paper.
- **Owed:**
  1. ~~Read 2607.25563 in full~~ (done 10 Nov; it uses frozen SegEarth-OV3).
  2. A pre-registered audit of Heo & Park with their released code, on our tiles and draws, at equal labels. Does
     their gain survive per-class τ + scale fitted on the same labels, and a student on the same labels? This is
     exactly the audit paper's absorption test (as for ProC-SAM3 and ConInfer).
  3. Cite M2C and Heo & Park wherever learned prompts appear; our Stage A residual is M2C's form, not a new method.

## Sources

- https://arxiv.org/abs/2607.25563
- https://arxiv.org/abs/2606.26711
- https://github.com/Huster-Hq/M2C
- https://papers.miccai.org/miccai-2026/0802-Paper0801.html (POT-SAM3)
- https://arxiv.org/abs/2512.15564
- https://arxiv.org/abs/2607.09583
- https://arxiv.org/abs/2604.05433
