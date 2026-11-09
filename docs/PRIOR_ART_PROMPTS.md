# Prior art for learned concept prompts on SAM 3 (search of 9 Nov 2026)

**Method.**
- Web search only: arXiv is blocked in the cloud session, and the session could not be moved to the environment that
  allows it.
- Entries come from abstracts and index pages. Full texts are **not yet read**; read them on the workstation before
  any contribution sentence is written.

| paper | what it does | how close to Stages A–C |
|---|---|---|
| Heo & Park, *Few-Shot Open-Vocabulary Remote Sensing Segmentation via Textual Inversion*, arXiv 2607.25563 (28 Jul 2026) | Argues that much of open-vocabulary segmentation's gap on overhead imagery comes from the **text query**, not the model. Learns the query from a few examples by **textual inversion on a frozen model**; inference is text-only. Affected categories 3.9 → 39.4 mIoU on one benchmark. Beats few-shot visual-prompt methods on **eight remote-sensing datasets** (SegEarth-OV's protocol includes LoveDA, Potsdam, Vaihingen, UAVid). Baselines: zero-shot, name ensembles, two visual-prompt methods. | **Very close: same idea, same domain, same motivation.** Unread: which frozen model (SAM 3 or a CLIP pipeline), what is learned per class, shot counts, per-dataset numbers. |
| Zhou et al., *Mask to Concept (M2C)*, arXiv 2606.26711, MICCAI 2026, code github.com/Huster-Hq/M2C | Adds a **learnable vector to SAM 3's text concept embedding**, tuned from a few labelled images, with the backbone frozen; medical annotation (1-shot, 5-shot). | **Same mechanism on SAM 3**, different domain. |
| POT-SAM3, MICCAI 2026 | Prompt-only tuning of SAM 3 (learned prompt tokens, frozen backbone), electron microscopy, one-shot. | Same family (prompt tuning on SAM 3), different domain. |
| *Few-Shot Concept Prompt Learning for Segmentation Foundation Models via Visual Grounding* (FS-CPL), 2026 | Title only (seen in a survey list). | Possibly the same family; unverified. |
| Blushtein-Livnon et al., arXiv 2512.15564 | SAM 3 on remote sensing: text, geometric and hybrid prompts under lightweight fine-tuning (100 / 200 / 300 samples). Text-only is weakest. | Same model and domain; fine-tuning, not prompt learning; no calibration or student comparison. |
| *Promptable Concept Segmentation from Above*, arXiv 2607.09583 | SAM 3 zero-shot and one-shot evaluation on remote sensing, training-free. | Evaluation only. |
| *Few-Shot Semantic Segmentation Meets SAM3*, arXiv 2604.05433 | A frozen SAM 3 with spatial concatenation as a strong few-shot baseline. | Training-free baseline. |
| FoMA, CVPRW 2024 (recorded earlier in `docs/PROJECT_HISTORY.md`) | Foundation-model fusion for few-shot remote sensing. | Prior art for **student fusion**. |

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
  1. Read 2607.25563 in full: model, parameters, shots, per-dataset numbers, code.
  2. If it uses SAM 3 or SegEarth-OV3, compare with it on our tiles, at equal labels, under its own
     pre-registration.
  3. Cite M2C and Heo & Park wherever learned prompts appear.

## Sources

- https://arxiv.org/abs/2607.25563
- https://arxiv.org/abs/2606.26711
- https://github.com/Huster-Hq/M2C
- https://papers.miccai.org/miccai-2026/0802-Paper0801.html (POT-SAM3)
- https://arxiv.org/abs/2512.15564
- https://arxiv.org/abs/2607.09583
- https://arxiv.org/abs/2604.05433
