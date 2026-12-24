# Pre-registration: how much could a perfect class-presence checker add to SegEarth-OV3? (peeking ceiling)

**Written 11 Dec 2026, before any gated map is computed.** The commit hash is the timestamp. User's request 11 Dec
("run one hour check", after reading FSeg-LLaVA, Zhang et al., CVPR 2026: an MLLM answers "does the image have a
{class}? yes/no" per class, and only the classes it accepts are segmented). Stage 0 of a possible direction; CPU only.

## 1. Why

FSeg-LLaVA's first module is a yes/no presence question per class. On top of SegEarth-OV3 (SAM 3, no labels), a
checker that removes classes absent from a tile would turn some wrong-class pixels into right ones: our pixel study
found that on Potsdam, UAVid and DLRSD most of fine-tuning's newly correct pixels had been given a *wrong class* by the
zero-label model, not discarded. Before any MLLM is downloaded or run, the project rule asks for the peeking ceiling:
the gain of a *perfect* checker, which reads presence from the ground truth. If even that is small, the direction
stops here.

| choice | why | alternative not taken, and its status |
|---|---|---|
| arm A: published SegEarth-OV3 decision from the cached scores (`decide_map`, the rule proven equal to the record in `qual_ft.py`); arm O: the same scores with every class absent from the tile's ground truth set to 0 before the decision | O − A is exactly what a perfect yes/no checker adds; nothing else changes | gating at the pixel level: that is segmentation, not a presence check |
| "absent" = no labelled pixel of the class on the tile's cache grid (main); variant O.5: classes under 0.5 % of the tile's labelled pixels also count as absent (a checker looking at the whole tile cannot be expected to see slivers) | the main arm is the strict upper bound; the variant is what a good checker could see | – |
| the catch-all class (LoveDA, UAVid `background`, Potsdam, Vaihingen `clutter`) is never removed; DLRSD has a sink, not a class | it is SegEarth-OV3's below-threshold sink | – |
| five datasets, three draws, each draw's 300 evaluation tiles (UAVid 70 frames), scene bootstrap draw-paired, land-cover mIoU (full mIoU reported) | the equal-label protocol, so the ceiling sits next to the label-using arms | – |
| noisy checker (descriptive, draw 0): each present class kept with probability r, each absent class removed with probability s, independently per tile and class; r, s ∈ {1.0, 0.9, 0.8}; 3 seeds | the break-even accuracy a real MLLM would need | modelling correlated MLLM errors: not possible without the MLLM |

## 2. Closed results that could predict failure

1. **SAM 3 already has a presence head.** SegEarth-OV3 multiplies every class map by SAM 3's per-image presence score;
   removing it costs −11.97 on LoveDA (`docs/PROJECT_HISTORY.md`, WEEK1 §9.2b), so much of what a presence check does is
   already done. This predicts a small ceiling.
2. **On LoveDA the errors are gaps, not wrong classes** (joint-query ceiling, `results/joint_fill/CEILING.md`: 38.9 %
   of labelled pixels below threshold). A gate only removes classes; it cannot fill gaps. This predicts little on
   LoveDA (and UAVid, 16.5 % gaps).
3. Not predictive either way: Stage 0 C1 (a per-pixel probe on score features, ≤ +1.92) used SAM 3's own scores; here
   the information is from outside SAM 3 (the ground truth now, an MLLM later).

**What is different this time:** no closed test measured tile-level class presence from outside SAM 3. The ceiling is
the cheapest test that can close the direction, so it is run; nothing beyond it is run without a new pre-registration.

## 3. Gates (hard stops)

- **G-self:** `scripts/presence_oracle.py selftest` (a removed class's pixels go to the next-best class or the sink; a
  tile whose classes are all present is unchanged; the noisy checker at r = s = 1 equals the oracle; at r = 1, s = 0 it
  equals A).
- **G-pub:** arm A reproduces the recorded zero-label arm P_A (Stage C `C_<ds>_d<k>_n25.npz`) per tile exactly, on every
  tile of every draw.
- **G-sub:** the evaluation tiles are Stage C's.

## 4. Predictions (land-cover mIoU, mean of three draws, 95 % scene interval, draw-paired)

| id | | prediction |
|---|---|---|
| P1 | ⭐ | a perfect checker is worth building: O − A ≥ +2.0 with interval > 0 on ≥ 3 of 5 |
| P2 | | it is worth more where errors are wrong classes: O − A on Potsdam, Vaihingen and DLRSD each exceeds O − A on LoveDA |
| P3 | | a checker that sees only what a person would see keeps most of it: O.5 − A ≥ 0.75 × (O − A) on ≥ 3 of 5 |

**Branch, fixed now.** P1 fails: the MLLM presence checker is closed for SegEarth-OV3; the result is one paragraph
(a ceiling) and nothing is downloaded. P1 holds: stage 1 is pre-registered separately (a released MLLM in its own
environment, never `segov3`; its yes/no answers per tile and class; the same arms; cost table; the user's go-ahead for
the GPU time), with the noisy-checker table as its bar.

Descriptive, reported whatever happens: full-mIoU O − A; per class, the IoU change; the share of the gain from pixels
moved to the correct class vs to the catch-all; the noisy-checker grid; O − A next to what 25 labelled tiles buy
(P_C − P_A and FT − P_A from the records).

## 5. Files

`scripts/presence_oracle.py` (`selftest`, `run`), results `results/presence_oracle/SCORECARD.md`,
`presence_oracle.json`. Reads Stage C records and the published caches only; writes nothing else.
