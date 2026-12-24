# Root cause of F1, F2, F3, F5, F6 (prereg/predict_spec_ft.md)

Written 3 Dec 2026 after the generated scorecard (`SCORECARD.md`, commit `ccc37b2`). Numbers come from `SCORECARD.md`,
`spec_ft.json` and `f5_diag.json`. The last is written by `scripts/spec_ft_diag.py` (CPU, saved confusions; its self-test passes).

## 1. Our own code and logic, checked first

- **The gates passed exactly:**
  - G-zero: every zero-label arm equals its record (UAVid P_A confusions exact on 3 of 3 draws).
  - G-restore: max |delta| 0.0000 after every arm.
  - G-rep: UAVid P at 5 and 25 frames is within 0.26 of the recorded fine-tune on every draw.
  - G-vocab passed every time.
- **The definition words were active in training:** s/step 4.6–5.0 for D (22 words) against 1.8–2.0 for P (7 words).
- **The never-labelled unit reproduces the recorded fine-tune:**

  | | never-labelled mIoU | labelled mIoU |
  |---|---|---|
  | this run, arm P | 54.26 | 66.60 |
  | recorded FT (`sam3ft_anchor.json`) | 54.07 | 66.73 |

  The never-labelled classes ([2, 5] = road, vegetation) match the record.
- **The ignore and skip sets are built as in the recorded run.** `spec_ft.py:258-259` matches `sam3_finetune.py:370`:
  - pixels of the never-labelled classes are ignored;
  - every query word whose class (`G.qidx`) is never labelled gets no loss.

  The class-to-word map is the one that G-vocab checks.
- **The F5/F6 effect is not one draw.** Never-labelled mIoU, P vs D:

  | draw | P | D |
  |---|---|---|
  | 0 | 56.22 | 44.93 |
  | 1 | 52.60 | 44.03 |
  | 2 | 53.96 | 43.60 |

  Labelled mIoU: D is below P on 3 of 3 draws.

No fault was found in our code or logic.

## 2. F1, F2, F3: fine-tuning absorbs the specification

After the 25-tile fine-tune, the gap between the specification and the name is small on every cell:
- the largest gap is +0.38 (LoveDA vegetation);
- the smallest is −0.41 (LoveDA built-up area);
- every interval contains 0.

With zero labels the gaps were +2.43 to +22.13, so F4 ✅ holds on 7 of 7. The fine-tune learns the class boundary from
25 labelled tiles, whichever words it starts from. This is the outcome that closed results 1 and 2 of the
pre-registration predicted. It is a measured result, not a fault.

## 3. F5, F6: extra untrained words for the never-labelled classes

In the never-labelled unit, the definition vocabulary gives the two never-labelled classes extra words:
- road: road, bridge;
- vegetation: vegetation, grass, bush, shrub.

These words get no loss, as in the recorded unit. Fine-tuning still moves the shared decoder under them.

Arm D against arm P, pooled over three draws (`f5_diag.json`):

| class | effect under D |
|---|---|
| predicted road | 10.6% of pixels vs 9.3%; made of clutter 27% vs 17%, building 7% vs 0%, road 60% vs 78% |
| road IoU | 59.5 → 43.7 |
| predicted vegetation | 22.1% of pixels vs 17.5%; made of tree 44% vs 34% |
| vegetation IoU | 49.0 → 44.7 |
| ground-truth tree | goes to vegetation 41% vs 25% |
| tree IoU | 63.2 → 49.9 |

With zero labels the same words cost nothing: tree is 53.0 vs 53.2, and never-labelled mIoU is 59.58 vs 59.06.

**Mechanism (descriptive).** A class's score is the maximum over its words. After fine-tuning, each untrained word's
score drifts. The maximum over four drifting words takes more pixels than one word does, and the trained labelled
word (tree) does not win them back. Most of those pixels belong to labelled classes, so labelled classes lose too
(F6, −3.79).

## 4. Consequences

- **Anchor at 25 tiles** (`prereg/predict_sam3ft_anchor25.md`): F5 ⛔, so no definition-vocabulary amendment is written.
  The run keeps the published words, as fixed.
- **Paper sentence:** writing definitions for classes that will never be labelled is unsafe once the other classes
  are fine-tuned. That is the opposite of the zero-label result.
- **Mitigation, argued and untested:** scope at inference uses the published model's rows for the never-labelled
  words, so it would remove this drift by construction. Measuring it needs its own pre-registration.
