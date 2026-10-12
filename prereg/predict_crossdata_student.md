# Pre-registration: a student trained on four OTHER datasets, tested on LoveDA with zero LoveDA labels

**Written 12 Oct 2026, before any cross-dataset student was trained.** Commit hash is the timestamp.
Proposed by the guide on 10 Oct: keep LoveDA aside, find LoveDA's classes in the other four
datasets, train on those, test on LoveDA.

## Why

The 200-tile students beat calibrated SAM 3 on every dataset (`STUDENT_RESULTS.md`), so the 200
labels are worth more as training data than as calibration, and a pipeline that uses them is not
training-free on its target. This run asks the question in the setting the paper's title claims:
**no label of the target dataset at all.** The labels come from other datasets, other sensors and
other countries; SAM 3 is frozen.

## What is run (`scripts/run_crossdata.sh`)

- **Sources:** DLRSD (2100 tiles), UAVid (200 real train + 70 val frames; augmented copies
  excluded), Potsdam (2016 tiles), Vaihingen (398 val + 344 train). Labels read from each dataset's
  SAM 3 cache, mapped by `configs/crossdata_loveda.json`; ambiguous classes (grass, low vegetation,
  cars, people, courts, docks, ships, tanks, chaparral) are **ignored**, never relabelled.
- **Class presence first** (`scripts/class_presence.py`): for every LoveDA class and source,
  present/absent, pixel share, tile frequency, the source classes it comes from.
- **Student:** SegFormer-B2 (ImageNet MiT-B2), 7 LoveDA classes, 4000 iterations, batch 8,
  crop 512, every source drawn equally often, seeds 0 and 1.
- **Two scale arms:** `gsd` resizes every source tile to LoveDA's 0.3 m per pixel (Potsdam
  shrinks 6×, small tiles packed into a mosaic); `native` uses each source at its cache grid.
  **`gsd` is the primary arm**, chosen now because it matches the test imagery's ground size.
- **Target:** all 1669 LoveDA val tiles, the published τ = 0.5. Gate: arm A must reproduce
  **47.37** full mIoU before any training starts.

| arm | rule | LoveDA labels |
|---|---|---|
| A | SAM 3 as published | none |
| SS | the student alone | none |
| **FZ** | `argmax [log s + α·log p]`, α = **1** fixed here, threshold the raw score at τ 0.5 | **none** |
| FO | the same, α chosen on LoveDA from {0, 0.25, 0.5, 1, 2, 4} | ⛔ yes, a ceiling only |

A LoveDA class with no training pixel in any source is never predicted by the student, and its
student term in the fusion is neutral, so SAM 3 decides it alone.

Reference values on the same 1669 tiles (A, land cover = mean of the six real classes): **47.69**;
building 63.81, road 53.89, water 51.44, barren 35.73, forest 33.78, agricultural 47.47.

## Predictions (land cover, `gsd` arm unless stated, means of 2 seeds)

| | prediction | bar |
|---|---|---|
| **X0** gate | arm A reproduces the recorded baseline | full mIoU 47.37 ± 0.05 |
| **X1** | the student alone is WORSE than SAM 3 on LoveDA: other countries, other sensors, three classes from one dataset | SS < A − 5, both seeds |
| **X2** ⭐ *the test* | the fused rule beats SAM 3 with zero LoveDA labels | FZ − A > 0 in both seeds |
| **X3** | matching the ground size helps the student | SS(gsd) > SS(native) |
| **X4** | classes learnt from several sources gain more than classes from DLRSD alone | mean ΔIoU (FZ − A) over the classes present in ≥ 3 sources > mean over the classes present in 1 |
| **X5** | the fixed α is close to the best one | FO − FZ < 1.0 |

My honest expectation: X1 holds, and X2 is close to a coin flip. A weak student at α = 1 can pull
correct SAM 3 pixels away as easily as it fixes wrong ones.

## Branches, fixed now

- **X2 holds** → a zero-label route beats the published SAM 3 pipeline on LoveDA. Next: verify
  end to end with `eval.py`, and report per class beside the presence table.
- **X2 fails but FO − A ≥ +0.5** → the student carries signal but α = 1 is wrong, and choosing α
  without LoveDA labels is the open problem. ⛔ No α is then picked after the fact.
- **X2 fails and FO − A < +0.5** → four other datasets teach nothing SAM 3 does not already know
  about LoveDA. SAM 3 stays the zero-label choice, which is the paper's training-free claim, and
  the in-domain 200-tile student remains the few-label choice. Reported as such.
- ⛔ The mapping file, iterations, α and the primary arm are not changed after seeing a result.

## Outcome (12 Oct 2026) — ⛔ X2 fails, oracle α = 0: the third branch fires

All 1669 LoveDA tiles, zero LoveDA labels, 2 seeds per arm. Land cover = mean of the six real classes.

| arm | gsd *(primary)* | native |
|---|---|---|
| A — SAM 3 as published | 47.68 *(full 47.37 ✅ gate)* | 47.68 |
| SS — student alone | 28.26 (28.13, 28.39) | 19.62 (18.22, 21.02) |
| FZ — fused, α = 1 fixed | 44.96 (44.65, 45.27) **−2.72** | 43.42 **−4.26** |
| FO — α picked on LoveDA (ceiling) | 47.68, **α = 0 in both seeds** | 47.68, α = 0 |

Per class, gsd arm, IoU (A → SS → FZ):

| class | in how many sources | A | SS | FZ | FZ − A |
|---|---|---|---|---|---|
| background | 4 | 45.51 | 0.12 | 45.61 | +0.10 |
| building | 4 | 63.80 | 49.35 | 63.61 | −0.19 |
| road | 4 | 53.88 | 26.91 | 53.64 | −0.24 |
| water | 1 | 51.41 | 36.35 | 53.55 | **+2.14** |
| barren | 1 | 35.76 | 16.86 | 34.93 | −0.83 |
| forest | 4 | 33.75 | 21.57 | 36.44 | **+2.69** |
| agricultural | 1 | 47.48 | 18.50 | 27.59 | ⛔ **−19.89** |

| | bar | result | |
|---|---|---|---|
| **X0** | A = 47.37 ± 0.05 | 47.37 | ✅ |
| **X1** | SS < A − 5, both seeds | 28.13, 28.39 against 42.68 | ✅ |
| **X2** ⭐ | FZ − A > 0, both seeds | −3.03, −2.41 | ⛔ **FAIL** |
| **X3** | SS(gsd) > SS(native) | 28.26 > 19.62 | ✅ |
| **X4** | mean ΔIoU of the 4-source classes > the 1-source classes | +0.75 > −6.19 | ✅ |
| **X5** | FO − FZ < 1.0 | 2.72 | ⛔ FAIL |

**Branch reached: X2 fails and FO − A = 0.00 < +0.5.** Labels from four other datasets teach the
student nothing that improves SAM 3 on LoveDA at any fusion weight on the grid: the best weight,
chosen with LoveDA's own labels, is 0 (SAM 3 alone) in all four runs. SAM 3 stays the zero-label
choice; the in-domain 200-tile student stays the few-label choice.

- ⛔ **The damage is one class.** `agricultural` falls 47.48 → 27.59 under fusion. It is LoveDA's
  second-largest class (28.58% of pixels) and only 0.86% of the training pixels, all of it DLRSD's
  US crop fields. The student scores it 18.50 alone.
- ⭐ **Where the student has data from several sensors it does not hurt, and twice it helps:**
  `forest` +2.69 (four sources), and `water` +2.14 despite one source. Building and road are flat.
- ⭐ **Matching the ground size matters for the student** (28.26 vs 19.62 alone; `building` 49.35
  vs 23.02), but the fused result is negative under both scales.
- ⛔ **The student never learns LoveDA's `background`** (0.12 IoU alone): its training background is
  ISPRS clutter and UAVid clutter, not LoveDA's catch-all of everything else.
- ⚠️ Not tested, and only as a NEW pre-registration if at all: a rule fixed in advance that lets the
  student vote only on classes present in ≥ 3 sources. ⛔ No α and no class list are chosen from
  this table after the fact.
