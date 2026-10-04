# Audit, data point 1: ProC-SAM3 on LoveDA. Its gain is absorbed by calibration

**3 Oct 2026.**
- Pre-registered in `prereg/predict_procsam3_absorption.md` (`037b729`), before the cache existed.
- Plan: `RESEARCH_DIRECTION_AUDIT.md`.

## Gates

| | | |
|---|---|---|
| reproduction | ProC-SAM3's `eval.py`, shipped prompt pool (sha256 `9c60ef6c…`) | **46.06** vs published 46.1 ✅ |
| G0 | the cache's published-τ row (`tau_oracle.py`) | **46.06** ✅ |
| G1 | rule check: the model's prediction vs the thresholded argmax of the cached scores | **0 of 1,704,296,271** px differ ✅ |
| G2 | SegEarth-OV3 rerun | see below. **The gate was mis-specified**, the run is sound |

### ⚠️ G2 was mine and badly posed

The gate quoted A 47.63 and C − B +1.16 ± 0.19. Those come from the **5 Sep fold partition**, which was replaced when the partition was moved to its own random stream (ARGMAX_SCALING_RESULTS, "two settings of one knob").

The rerun's rung A per fold reads **47.92 / 45.41 / 48.44 / 46.11 / 48.68**, with **B − A = +1.18 ± 0.45**. That is identical, fold by fold, to WEEK3 §9b and to the recorded wide-range control. So the arm is a faithful rerun on the current partition.

The comparison below is paired on identical folds, which is the property that matters. This is recorded as a badly posed gate, like U4, D6 and W6, and is **not** quietly relaxed.

## The result: both arms, same 1669 tiles, same 5 folds

Each arm is run at its own published operating point, then calibrated identically: `argmax_reorder.py`, objective `real`, scale range 0.40–2.50, seed 0.

| rung | SegEarth-OV3 | ProC-SAM3 | **Δ (ProC − OV3)** | folds where ProC is ahead |
|---|---|---|---|---|
| **A** published τ | 47.31 | 46.04 | **−1.27 ± 0.56** | 0/5 |
| **B** + per-class τ | 48.50 | 48.13 | **−0.36 ± 0.35** | 1/5 |
| ⭐ **C** + per-class scale | **49.68** | **49.42** | ⭐ **−0.26 ± 0.31** | 1/5 |

Per fold, Δ at C is −0.15, +0.15, −0.67, −0.45, −0.19.

> ⭐ **R1 holds: |Δ_C| = 0.26 ≤ 0.5**, against a pre-registered point estimate of −0.3. Once both pipelines receive the same ~200-tile calibration, ProC-SAM3's prompt pool and fusion give **no advantage over SegEarth-OV3 on LoveDA**. Its published-point difference (−1.27) is mostly a difference of *decision rule*, which calibration equalises. Its changes **substitute** for calibration. They do not add evidence that survives it.

### ⭐ The two pipelines want the SAME correction

Mean fitted scales, renormalised to geometric mean 1:

| | background | building | road | water | barren | forest | agricultural |
|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.40 | 0.59 | 0.98 | **2.60** | 1.07 | 1.51 | 1.01 |
| ProC-SAM3 | 0.44 | 0.74 | 1.02 | **2.38** | 1.07 | 1.29 | 0.93 |

- The 28-prompt pool, including two new words for the catch-all, **leaves the water/background competition where it was**. ProC-SAM3 still needs `water` promoted about 2.4× and `background` demoted about 0.44×, as SegEarth-OV3 does.
- What its prompts did not fix, the scale fixes, in both pipelines.

### ⭐ Its operating point is off-level, and its `water` gain IS the low threshold

| oracle (peeks at labels) | SegEarth-OV3 | ProC-SAM3 |
|---|---|---|
| best global τ over published | **+0.04** | ⭐ **+1.45** (τ 0.535 vs published 0.1) |
| best per-class τ over published | +1.46 | +2.37 |
| `water`'s oracle τ | 0.170 | 0.310, worth only **+0.19** over 0.1 |

- **R3 ✅.** ProC-SAM3's published τ of 0.1 is wrong *as a level*: one better global value is worth +1.45. SegEarth-OV3's is right as a level (+0.04).
- **`water` is already close to its own optimum at 0.1.** So ProC-SAM3's headline per-class gain (`water` +9.25 over SegEarth-OV3 at their published points) **is the low global threshold**. Per-class τ gives SegEarth-OV3 the same thing (`water` at 0.170).
- That low τ costs every class that over-fires: −3.6 to −6.9 IoU on `road`, `building`, `background` and `barren`.

## Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| G0 / G1 | gates | 46.06 · 0 px differ | ✅ |
| G2 | rerun reproduces A 47.63, C − B +1.16 ± 0.19 | A 47.31, C − B +1.19 ± 0.71, B − A **+1.18 ± 0.45 exact** | ⚠️ **badly posed** (old partition) |
| **R1** ⭐ | \|Δ_C\| ≤ 0.5 | **0.26** | ✅ |
| R2 | `water` advantage ≤ +3.0 IoU at C | **+9.41 → +2.51 → +1.03** (A → B → C) | ✅ |
| R3 | best global τ ≥ +1.0 over 0.1 | **+1.45** | ✅ |
| R4 | lever 1 on ProC-SAM3 ≥ +1.5 | **+2.09 ± 0.73** | ✅ |
| R5 | catch-all-excluded \|Δ_C\| ≤ 0.5 | **−0.42 ± 0.32** (1/5 ahead) | ✅ *narrowly* |

## Both metrics and every class, paired (`scripts/audit_compare.py`)

| rung | metric | SegEarth-OV3 | ProC-SAM3 | Δ | folds ahead |
|---|---|---|---|---|---|
| A | full | 47.31 | 46.05 | −1.27 ± 0.56 | 0/5 |
| A | excl. catch-all | 47.62 | 47.04 | −0.58 ± 0.62 | 1/5 |
| B | full | 48.50 | 48.14 | −0.36 ± 0.35 | 1/5 |
| B | excl. catch-all | 49.00 | 48.43 | −0.57 ± 0.37 | 0/5 |
| **C** | **full** | **49.68** | **49.42** | **−0.26 ± 0.32** | 1/5 |
| **C** | **excl. catch-all** | **50.45** | **50.04** | **−0.42 ± 0.32** | 1/5 |

| class | Δ at A | Δ at B | Δ at C |
|---|---|---|---|
| background *(catch-all)* | −5.38 | +0.91 | +0.66 |
| building | −4.19 | −0.25 | −0.07 |
| road | −3.56 | −0.60 | −1.00 |
| ⭐ water | **+9.41** | +2.51 | **+1.03** |
| ⛔ barren | −6.91 | −7.67 | **−3.07** |
| forest | +1.59 | +1.63 | +0.48 |
| agricultural | +0.18 | +0.96 | +0.14 |

**How the gaps change as calibration is applied:**
- **ProC-SAM3's large per-class differences at A are mostly decision-rule differences.** Four of the six real classes end at C within 1 IoU of SegEarth-OV3.
- **`water`'s +9.41 falls to +1.03.**
- ⛔ **`barren` is the one class where ProC-SAM3 is genuinely worse evidence**: −3.07 even after calibration. Its expanded words (`bare soil`, `wasteland`) plausibly add collisions (`VOCAB_PAIRWISE_RESULTS`: `barren` single-word swaps all cost 0.5–5.2).
- ⭐ **Real classes only, ProC-SAM3 is slightly behind at every rung** (−0.42 at C). Its full-mIoU deficit at A was not hiding a land-cover gain.

## What it is worth, and what it is not

- **The first measured instance of the audit's question.** A 2026 method's change to the baseline is reachable by calibrating the baseline. The two pipelines' independently fitted corrections agree.
- ⚠️ **One dataset.** ProC-SAM3's headline is an *average over eight datasets*, and on LoveDA its own published number is already below SegEarth-OV3's. **Potsdam (+1.0 published) is the test that could go the other way.**
- ⚠️ **Cost.** ProC-SAM3 runs 28 prompts per tile against 11. On this card that is about **5.1 s/tile** (20.3 s per 4-tile iteration) against SegEarth-OV3's 0.85 s/tile (WEEK1 §6), roughly 6× slower,, with no LoveDA benefit after calibration. Report this beside the accuracy.
- Disk: the cache is 19 GB, and the workstation is at 97% (13 GB free). Potsdam needs space freed first.

---

# Data point 2: Potsdam. The full-mIoU lead survives, and it is entirely the catch-all

**4 Oct 2026.** Pre-registered in `prereg/predict_procsam3_potsdam.md` (`af11344`).

## Gates, all passed

| gate | requirement | measured | |
|---|---|---|---|
| G0 | ProC-SAM3 reproduces its published 58.8 | **58.83**; cache cross-check 58.83 | ✅ |
| G1 | rule check | **0 of 490,655,997** px differ | ✅ |
| G2 | SegEarth-OV3's rung A per fold equals 58.33 / 58.00 / 57.35 / 57.88 / 57.65 | identical | ✅ |
| G3 | same tiles and ground truth in both caches | same 2016 tile names, **0** tiles with different gt | ✅ |

## The result, paired over identical folds

| rung | metric | SegEarth-OV3 | ProC-SAM3 | Δ | folds ahead |
|---|---|---|---|---|---|
| A | full | 57.84 | 58.79 | +0.95 ± 0.66 | 5/5 |
| A | excl. catch-all | 66.03 | 66.60 | +0.56 ± 0.39 | 5/5 |
| B | full | 58.44 | 59.10 | +0.66 ± 0.42 | 5/5 |
| B | excl. catch-all | 67.08 | 66.96 | −0.12 ± 0.47 | 2/5 |
| **C** | **full** | **63.30** | **63.98** | **+0.68 ± 0.56** | 4/5 |
| ⭐ **C** | **excl. catch-all** | **73.08** | **72.81** | ⭐ **−0.27 ± 0.44** | 2/5 |

Per class (Δ IoU, ProC-SAM3 minus SegEarth-OV3):

| class | A | B | C |
|---|---|---|---|
| road | +1.78 | +0.97 | +1.18 |
| building | +0.29 | +0.57 | +0.33 |
| grass | +0.16 | +0.03 | −0.27 |
| ⛔ tree | −1.69 | −1.68 | **−1.28** |
| car | +2.26 | −0.50 | −1.29 |
| ⭐ **clutter** *(catch-all)* | +2.89 | +4.54 | ⭐ **+5.41** |

> ⭐⭐ **ProC-SAM3's whole full-mIoU lead at C is the catch-all.** `clutter` +5.41 IoU, divided over 6 classes, is **+0.90 mIoU**, more than the +0.68 total. **On the five land-cover classes the lead is absorbed (−0.27 ± 0.44), exactly as on LoveDA (−0.42 ± 0.32).** This is the WEEK3 §9h catch-all artefact a fourth time, now inside a competitor's gain, and it is why both metrics are always reported.

### ⚠️ Why the catch-all difference survives: the protocol never calibrates it

Both arms are fitted with `--objective real`, which does **not** score the catch-all. Its scale and threshold are not identified (`clutter` is fitted at 1.78 in SegEarth-OV3 and 3.36 in ProC-SAM3, with fold-to-fold spreads of 1.26–3.77).

So **the absorption test, as pre-registered, cannot absorb a difference on the catch-all.** "It survives" means "this protocol does not reach it". It does not mean "calibration cannot reach it".

ProC-SAM3's new catch-all words (`mixed`, `scattered`) do raise `clutter` IoU by 2.9–5.4. Whether calibration could produce the same improvement is an open question, and it needs its own pre-registered arm (`--objective all`).

## Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| **P1** ⭐ | \|Δ_C\| ≤ 0.5 (full) | **+0.68** | ⛔ **fails**, entirely through the catch-all |
| P2 | Δ_C ≤ Δ_A − 0.5 | +0.95 → +0.68 | ⛔ |
| P3 | `tree`:`grass` scale ratio within 30% | 8.2 vs 6.0 (37%) | ⛔ |
| P4 | ProC-SAM3's `tree` Δ at C ≤ +2.0 | **−1.28** | ✅ |
| **P5** | catch-all-excluded \|Δ_C\| ≤ 0.5 | **−0.27** | ✅ |

⛔ **The branch the pre-registration named for Δ_C > +0.5 fired, and its stated mechanism is refuted.** It read: *"new evidence on the one pair a decision rule cannot reach"*. But `grass` −0.27 and `tree` −1.28 at C. The `grass`↔`tree` pair is **not** where the lead lives. The extra `grass` words added nothing that survives calibration. That is recorded as a branch whose condition held and whose explanation did not.

## Both data points, read together

| | LoveDA | Potsdam |
|---|---|---|
| published-point gap, full | −1.27 | +0.95 |
| **after both levers, full** | −0.26 | **+0.68** (all catch-all) |
| ⭐ **after both levers, land cover only** | ⭐ **−0.42 ± 0.32** | ⭐ **−0.27 ± 0.44** |
| largest surviving per-class gap | `barren` −3.07 | `clutter` +5.41 *(catch-all)*, `tree` −1.28 |

> ⭐⭐ **On land cover, ProC-SAM3's changes to SegEarth-OV3 are absorbed by ~200-tile calibration on both datasets**, even though its published differences were large and went in opposite directions on the two (−1.27 and +0.95). What survives is in the classes the calibration objective does not score (the catch-all), or is a loss (`barren`, `tree`). Its prompt pool costs ~6× the inference time.

---

# Data point 2b: Potsdam with the catch-all calibrated (`--objective all`)

Pre-registered in `prereg/predict_procsam3_potsdam_objall.md` before either arm ran. It is identical to data point 2 except that both arms are refitted with `--objective all`, which scores `clutter`, so lever 2 can move it.

✅ **H0 passes in both arms**: rung A per fold is identical to the `real` runs.

## The result, both objectives side by side

ProC-SAM3 − SegEarth-OV3, paired over the same 5 folds:

| rung | metric | `real` | **`all`** |
|---|---|---|---|
| A | full | +0.95 ± 0.66 | +0.95 ± 0.66 |
| A | land cover | +0.56 ± 0.39 | +0.56 ± 0.39 |
| C | full | +0.68 ± 0.56, 4/5 | **+0.60 ± 0.88**, 4/5 |
| C | ⭐ land cover | −0.27 ± 0.44 | ⭐ **−0.02 ± 0.69** |
| C | `clutter` IoU | +5.41 | **+3.72** |

Per class at C under `all`: `road` +1.71, `building` +0.75, `grass` +0.04, `tree` −1.22, `car` −1.37, `clutter` +3.72.

Absolute rung C, each arm:

| | `real` full | `all` full | `real` land cover | `all` land cover |
|---|---|---|---|---|
| SegEarth-OV3 | 63.30 | 63.56 | 73.08 | 72.94 |
| ProC-SAM3 | 63.98 | 64.17 | 72.81 | 72.93 |

## Reading

- **Calibrating the catch-all closes about a third of ProC-SAM3's `clutter` lead (+5.41 → +3.72), not half.** The remaining full-mIoU lead, +0.60, is that `clutter` gap and nothing else: 3.72 / 6 classes = +0.62. It is also inside the noise (sd 0.88, mean − 2sd −1.16).
- **Land cover is a tie under either objective** (−0.27 and −0.02). The absorption verdict on land cover does not depend on which objective the fit uses.
- The fits differ on `clutter`. SegEarth-OV3 gives it a scale of **2.19**; ProC-SAM3 gives it **3.66**, tied with `tree`, while `road`, `grass` and `car` are tied at 0.46. ⚠️ That tie structure suggests ProC-SAM3's fit sits on the edge of the search range for several classes, so its `clutter` gain may be under-fitted. Not chased: the pre-registration fixes the range.

## Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| H0 | rung A unchanged | identical in both arms | ✅ |
| **Q1** ⭐ | `clutter` Δ at C ≤ +2.7 | **+3.72** | ⛔ |
| Q2 | full \|Δ_C\| ≤ 0.5 | **+0.60** | ⛔ narrowly |
| Q3 | land cover \|Δ_C\| ≤ 0.5 | **−0.02** | ✅ |
| Q4 | in each arm, `all` gives higher full and lower land cover than `real` | SegEarth-OV3 ✅; ProC-SAM3 ⛔: its land cover also rises (72.81 → 72.93) | ⛔ |

**Branch fired: `clutter` Δ between +2.7 and +4.0, so the catch-all difference is partly absorbed and gets no verdict.** Q4's failure is mine: I assumed the WEEK3 §9b trade (scoring the catch-all costs land cover) would hold in both arms, and on ProC-SAM3 it does not.

## Where the audit stands after three arms

| | LoveDA | Potsdam `real` | Potsdam `all` |
|---|---|---|---|
| land cover, after both levers | −0.42 ± 0.32 | −0.27 ± 0.44 | −0.02 ± 0.69 |
| full, after both levers | −0.26 | +0.68 | +0.60 (all `clutter`) |

> ⭐ **ProC-SAM3 brings no land-cover evidence that per-class calibration of SegEarth-OV3 cannot reach, on either dataset or objective.** Its one surviving difference is a partly-absorbed `clutter` gain on Potsdam (+3.72 IoU, 0.90% of pixels). It costs ~6× the inference time.

**Next, in order:**
1. A second method family: ConInfer against SegEarth-OV (CLIP).
2. Vaihingen: same prompts as Potsdam, published by ProC-SAM3.
