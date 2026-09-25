# Vaihingen — the sixth dataset, reproduced at 60.76 against a published 60.8

**25 Sep 2026.** 398 val tiles at 512², `cfg_vaihingen.py` unchanged — its own vocabulary,
`prob_thd=0.1`, `confidence_threshold=0.4`, `bg_idx=5`.

---

## 1. ✅ The gate passed first try

| | published | ours | Δ |
|---|---|---|---|
| LoveDA | 47.4 | 47.38 | 0.02 |
| Potsdam | 57.8 | 57.83 | 0.03 |
| ⭐ **Vaihingen** | ⭐ **60.8** | ⭐ **60.76** | ⭐ **0.04** |
| UAVid | 54.7 | 56.86 | ⚠️ **+2.16, unexplained** |
| DLRSD | ⛔ *none published* | 37.89 | — |

`aAcc 81.26 · mAcc 78.41 · mPrecision 72.40 · mRecall 78.41`

⭐ **This is the gate DLRSD never had.** Its standing weakness is that SegEarth-OV3 publishes no
DLRSD row, so its 37.89 rests on internal consistency alone. Vaihingen has a published number and
reproduces to **0.04**, which makes it the *second-best* reproduction in the project.

## 2. How it was prepared — and three traps avoided

mmsegmentation v1.2.2's own `tools/dataset_converters/vaihingen.py`, at
**`--clip_size 512 --stride_size 512`**. ⭐ The stride is not the converter's default (256); it
matches how Potsdam was prepared, which is provable from Potsdam's tile count: 2016 val tiles ÷ 14
areas = **144 = 12×12**, which is 6000 px at stride 512. Stride 256 would give 529 per area.

⛔⛔ **Three traps in that converter, all silent:**

1. ⭐ **It requires the ERODED ground truth.** Its colour map reserves index **0 for black
   (0,0,0)**, which exists only in the eroded file, and `ISPRSDataset` sets
   `reduce_zero_label=True` to turn that 0 into *ignore*. **The whole encoding is built around it,
   and the published 60.8 is therefore an eroded-GT number.**
2. ⛔⛔ **Feeding it the non-eroded `ground_truth_COMPLETE.zip` overwrites the imagery.** It
   decides image-vs-label by `if 'noBoundary' in src_path`. The eroded files are
   `..._areaN_noBoundary.tif`; the COMPLETE ones are `..._areaN.tif`, so they are written into
   **`img_dir/`**, on top of the aerial photos, with matching names. The run then completes and
   produces a full, plausible, meaningless table.
3. ⛔ **`glob('*.zip')` takes everything in the folder**, and the branch test is a substring match,
   so `'ISPRS_semantic_labeling_Vaihingen' in zipp` is true for three of the five zips ISPRS
   ships. They all extract into one shared temp dir and trample each other.

✅ All three are avoided by giving the converter a directory holding **exactly two** zips:
`ISPRS_semantic_labeling_Vaihingen.zip` and `..._ground_truth_eroded_COMPLETE.zip`.

⚠️ **The "verified to the pixel" claim is WEAKER here than on DLRSD.** There, `2100 × 256 × 256`
closed against the original rasters because tiles were whole images. Vaihingen's converter
**shifts edge tiles back to fit**, so boundary pixels appear in two tiles. The total closes against
`tiles × 512²` and **not** against the source area. Say so.

| | val | train |
|---|---|---|
| tiles | **398** | 344 |
| areas | 17 | 16 |

## 3. ⭐⭐ The catch-all depresses the published headline by 10.87 — the largest in the project

| class | IoU | precision | recall | **P − R** |
|---|---|---|---|---|
| building | 87.20 | 90.47 | 96.02 | −5.55 |
| impervious surface | 76.00 | **94.54** | 79.49 | **+15.05** |
| tree | 74.15 | 80.66 | 90.18 | −9.52 |
| car | 68.73 | 76.48 | 87.15 | −10.67 |
| ⭐ **low vegetation** | **52.10** | **85.59** | **57.10** | ⭐ **+28.49** |
| ⛔ **`clutter`** *(catch-all)* | ⛔ **6.39** | ⛔ **6.67** | 60.51 | −53.84 |

| | |
|---|---|
| full mIoU *(published metric)* | **60.76** |
| ⭐ real-class mean | ⭐ **71.64** |
| ⛔ **what the catch-all costs the headline** | ⛔ **−10.87** |

⛔ **`clutter` fires at 6.67% precision and owns 1/6 = 16.7% of the metric.** Compare Potsdam's
`clutter` at 16.96 IoU (−8.18 on its headline) and OpenEarthMap's `background` at 17.13 (−3.38).
**Vaihingen is the most extreme case of the artefact this paper is about, measured on a published
baseline we did not produce.**

## 4. ⭐⭐⭐ POTSDAM AND VAIHINGEN SHARE SIX IDENTICAL PROMPTS AND FAIL IN MIRROR IMAGE

`cls_vaihingen.txt` is byte-identical to `cls_potsdam.txt`:
`road · building · grass · tree · car · clutter`.

Same model, same prompts, same class definitions, same catch-all, same `prob_thd=0.1` —
**different sensor** (9 cm **IRRG**, near-infrared replacing blue) and different city.

| the under-firing class *(high precision, low recall)* | |
|---|---|
| ⭐ **Potsdam** | **`tree`** — P 93.34 / R **38.63**, gap **+54.7** |
| ⭐ **Vaihingen** | **`low vegetation`** — P 85.59 / R **57.10**, gap **+28.49** |
| and the other green class | Potsdam `grass` is healthy; Vaihingen `tree` is healthy (R 90.18) |

> ⭐⭐ **The two green classes swap roles between the two datasets.** On Potsdam the method's whole
> lever-2 gain is `tree` (+21.17 IoU); if the mechanism is real rather than a Potsdam quirk, the
> gain on Vaihingen must land on **`low vegetation` instead**. That is a sharp, falsifiable,
> mechanism-driven prediction available *before any fit*, and it is what the pre-registration
> commits to.

⚠️ **Plausible cause, unmeasured:** in IRRG both grass and trees are NIR-bright, so the two greens
separate differently than they do in Potsdam's RGB. Stated as a hypothesis, not a finding.

⛔ **And I was once wrong about this dataset in the opposite direction.** I advised dropping
Vaihingen because IRRG would break SAM 3. `BASELINE_NUMBERS.md` records that as refuted by their
published 60.8 — and now by our own 60.76, above both Potsdam and LoveDA.

## 5. What is NOT done

- ⏳ the ground-truth class histogram over all 398 tiles (values ⊆ {0..6}, class shares, eroded
  no-label fraction)
- ⏳ the **pre-registration**, which must be committed before any cache exists
- ⏳ the cache, the oracle bound, and both levers
- ⛔ ⚠️ **`cfg_vaihingen.py` sets `confidence_threshold=0.4`** where LoveDA and Potsdam use 0.5.
  That is SAM 3's *decoder* threshold and changes `seg_logits` themselves, so a generated config
  that hardcodes 0.5 would run a **different model**. The templates were fixed to inherit from
  `_base_`, but **that fix has never been exercised on a dataset where the base value differs** —
  read every generated config here before deploying it.

---

## 6. ⛔⛔ SIX OF EIGHT PREDICTIONS FAILED — and the failure is the finding

`prereg/predict_vaihingen.md` (`ce8e815`), committed before the cache existed.
✅ Cross-check: the histogram path recomputes the published-τ row at **60.75** against `eval.py`'s
**60.76**; fold-averaged rung A is **60.78**. The cache is sound, which is what makes the rest
readable as a result rather than as a bug.

| | prediction | measured | |
|---|---|---|---|
| **V1** | discard **2.0–7.0%** | **7.71%** | ⛔ **FAIL** |
| **V2** | lever 1 **< +1.5** | ⭐ **+2.02 ± 0.89, 5/5** | ⛔ **FAIL — and it PASSES the gate** |
| **V3** | lever 2 **> +3.0** | ⛔ **+0.60 ± 0.42, 4/5** | ⛔ **FAIL, badly** |
| ⭐ **V4** | `grass` largest ΔIoU, **≥ +8**, beats `tree` | **+1.28 vs tree −0.84** | ⚠️ **class right, magnitude wrong** |
| **V5** | `grass` fits **w > 1.5** | **1.44** (1 of 5 folds above) | ⛔ **FAIL** — direction right |
| **V6** | `clutter` unidentified; its IoU **falls** | **5/5 at the ceiling** ✅; IoU **rises +2.04** ⛔ | ⚠️ **half** |
| **V8** | the range binds on `grass` ≥ 3/5 | binds on `car` (floor 5/5) and `clutter` (ceiling 5/5); **never on `grass`** | ⛔ **FAIL** |

### ⭐⭐⭐ THE RESULT: THE TWO LEVERS SWAP ROLES ACROSS A SENSOR CHANGE

| 5-fold, same prompts, same τ = 0.1, same classes, same converter | Potsdam (RGB, 5 cm) | ⭐ **Vaihingen (IRRG, 9 cm)** |
|---|---|---|
| **lever 1** — per-class τ | ⛔ **+0.59 ± 0.50, 4/5** *(gate FAIL)* | ⭐ **+2.02 ± 0.89, 5/5, mean−2sd +0.25** *(gate PASS)* |
| **lever 2** — per-class scale | ⭐ **+4.86 ± 0.35, 5/5** *(gate PASS)* | ⛔ **+0.60 ± 0.42, 4/5** *(gate FAIL)* |

> ⭐⭐ **`cls_vaihingen.txt` is byte-identical to `cls_potsdam.txt`. The threshold and the class
> definitions are identical. The camera is not — and the two levers trade places.**

⭐ **And the mechanism was identified BEFORE the numbers were seen**, from the discard table alone:

| | missing recall | **threshold discard** | argmax loss |
|---|---|---|---|
| Potsdam `tree` | 61.4% | 2.9% | ⭐ **58.4% — 95%, only lever 2 reaches it** |
| ⭐ **Vaihingen `grass`** | 42.9% | ⭐ **15.7% — 37%, lever 1 reaches it** | 27.2% |

**Potsdam's worst class loses almost everything to the argmax; Vaihingen's loses over a third to
the threshold.** That was written down as a reason V2 might fail, and V2 failed.

> ⭐⭐ **The claim this licenses, narrower than the one it replaces: which lever pays is set by
> WHERE a dataset's deficit sits — below the threshold, or lost at the argmax — not by the
> dataset's vocabulary and not by the method.** Two datasets with identical prompts and opposite
> answers is the strongest form of that statement available.

### ⛔ Lever 2's number here is NOT READABLE, and the script says so

The fitted scales move **19.7%** between folds. The report's own verdict refuses to call it, and
that refusal is honoured here. ⚠️ Both causes it names are **ruled out**: rung A is 60.78 against
a published 60.8, so the cache is not partial; and the subsample gate passed at **0.058** against
a 0.15 bar.

⭐ **The real cause is power.** Fold baselines span **56.89 to 63.38 — 6.49 mIoU — against an
effect of 0.60. Noise ÷ effect is 10.8×.** That is OpenEarthMap's position exactly (384 tiles
swinging 10 points against a ~1 mIoU effect) and UAVid-val's (7 scenes, 18 points).
⭐ **Lever 1's +2.02 is large enough to clear the same noise; lever 2's +0.60 is not.**
⛔ **So "lever 2 is small on Vaihingen" is supported; "lever 2 is +0.60 on Vaihingen" is not.**

### ⭐⭐ The oracle says the published THRESHOLD is wrong here — and 72% of that is the catch-all

| rung | free params | mIoU | Δ |
|---|---|---|---|
| published τ = 0.1 | 0 | 60.75 | — |
| ⭐ **best GLOBAL τ = 0.005** | 1 | **64.25** | ⭐ **+3.50** |
| best per-class τ | 5 | 64.68 | +3.93 |

⛔⛔ **This inverts the project's signature result.** LoveDA's best global τ is worth **+0.04** and
DLRSD's **+0.04** — *"the level is already right, the shape is wrong"*. **On Vaihingen the level is
wrong: a single better global threshold captures +3.50 of the +3.93, and the per-class shape adds
only +0.43.**

⚠️ **But read the decomposition before quoting it.** The oracle maximises **full** mIoU, which
`WEEK3 §9b` warns lets the search buy the metric by repairing an over-predicted catch-all:

| | Δ IoU | as full mIoU | |
|---|---|---|---|
| ⛔ **`clutter` alone** | **+16.90** | **+2.82** | ⛔ **72% of the headline** |
| the five real classes | +6.70 | +1.12 | ⭐ **+1.34 catch-all-excluded** |

⭐ **So the honest statement is: `clutter` fires at 6.67% precision, and almost any threshold
change that suppresses it buys ~3 mIoU of a 6-class metric.** That is the OpenEarthMap artefact
(§8.1) on a third dataset, and it is why this file reports **catch-all-excluded as primary**, as
the pre-registration fixed in advance.

### What must happen before any of this is quoted

1. ⏳ **A train-split cache and a train→val transfer.** 344 train tiles exist, and their class
   shares match val within ~1.5 pp. UAVid's val was underpowered the same way (+0.51 ± 0.95,
   3/5) and fitting on the larger split turned it into **+1.03 transferred, with 0 of 200
   permutation draws matching it**. That is the right instrument for an underpowered split.
2. ⏳ **Both metrics** via `metric_report.py`; full mIoU here is levered 16.7% by a class covering
   0.90% of the pixels.
3. ⏳ **End-to-end `eval.py`** — and ⛔ read the generated configs first: `confidence_threshold`
   is **0.4** here, not 0.5.

---

## 7. ⭐⭐ BOTH METRICS AGREE ON LEVER 1, AND THE CATCH-ALL MOVES +0.00

`metric_report.py`, 398 val tiles, 5-fold, fit objective `real`:

| | full mIoU | catch-all-excluded | `clutter` |
|---|---|---|---|
| published τ | 60.75 | 71.62 | 6.37 |
| **per-class τ** | **62.77** | **74.05** | 6.38 |
| **Δ** | **+2.02** | ⭐ **+2.43** | ⭐ **+0.00** |

> ⭐⭐ **The catch-all does not move at all, so Vaihingen's +2.02 is pure land cover.** It is
> structurally immune to the artefact that qualifies OpenEarthMap's +2.28 (110% catch-all) and
> ConInfer's +2.51 (a third). Only LoveDA's lever 1 (−0.02) is as clean.

| class | published τ | fitted | Δ |
|---|---|---|---|
| ⭐ **car** | 68.67 | 73.06 | ⭐ **+4.39** |
| ⭐ **grass** | 52.09 | 56.10 | ⭐ **+4.02** |
| road | 75.99 | 78.21 | +2.22 |
| building | 87.21 | 88.44 | +1.23 |
| tree | 74.16 | 74.42 | +0.27 |
| `clutter` | 6.37 | 6.38 | **+0.00** |

⭐ **`car` and `grass` are 69% of the real-class gain**, and `grass` is the class the
pre-registration named from the baseline's precision/recall table. ⚠️ **V4 named the right class
and the wrong lever** — `grass` is repaired by the **threshold** (+4.02), not the scale (+1.28),
which is exactly what its 37%-threshold-reachable deficit predicts and what Potsdam's
95%-argmax-lost `tree` does not.

## 8. ⛔⛔ AN INSTRUMENT FINDING: `tau_oracle.py` MAXIMISES FULL mIoU AND HAS NO `--objective`

The fitted real-class gain (**+2.43**) **exceeds the oracle's real-class movement (+1.34)**. That
is not a paradox and not a bug in the fit — **the two optimise different objectives**:

| | objective | `building` | `tree` | `clutter` | real-class mean |
|---|---|---|---|---|---|
| ⛔ `tau_oracle.py` | **full mIoU** | ⛔ **−3.58** | ⛔ **−0.97** | ⭐ **+16.90** | +1.34 |
| ⭐ our fit | **`real`** | **+1.23** | **+0.27** | **+0.00** | ⭐ **+2.43** |

> ⭐⭐ **The oracle SACRIFICED two real classes to repair the catch-all** — precisely the behaviour
> `WEEK3 §9b` warns about and the reason every fit in this project uses `--objective real`. It is
> the first time the warning has been demonstrated on a dataset rather than argued.

⛔ **Consequence: Vaihingen's +3.93 is NOT an upper bound on our method.** It is the bound for a
*different* objective, and on this dataset the two diverge enormously because `clutter` fires at
6.67% precision and is hugely repairable. The real-class oracle has **not been computed** —
`tau_oracle.py` cannot compute it.

⚠️ **And that puts a caveat on every "share of the oracle captured" figure in the project**
(LoveDA 83%, Potsdam 73%, DLRSD 79%, UAVid 96%, OEM 11%): they compare a `real`-objective fit
against a full-mIoU oracle. ⭐ Where the catch-all is healthy the two objectives nearly agree and
the ratio is meaningful — LoveDA's oracle moves `background` **+1.59** of a **+10.22** total, 16%.
⛔ Where it is pathological the ratio is meaningless, and `WEEK3 §9a` already says so of OEM
(`background` **+49.22**, real classes **−1.71**). **Vaihingen is the second such case, and it is
the one where our fit visibly beats "the oracle".**

## 9. ⭐ The train split matches val — transfer is a fair test here

| | train (344) | val (398) | ratio |
|---|---|---|---|
| baseline mIoU | **60.91** | **60.75** | 0.16 apart |
| discard rate | **8.02%** | **7.71%** | ⭐ **1.04×** |
| `grass` lost to background | 16.26% | 15.71% | 1.03× |
| `road` lost to background | 12.74% | 11.15% | 1.14× |

⭐ **1.04× puts Vaihingen beside UAVid (1.01× → transfer +1.03)** and far from LoveDA train→val
(2.04× → **−0.12**) and LoveDA's domain pairs (2.1× → −0.40 / −1.11). By the label-free criterion
in `UAVID_RESULTS §14`, **train→val transfer should work here** — a prediction on the record
before the run.

⚠️ One train tile reaches **100%** discard where val's worst is 79.43%. Single tile, noted.

---

## 10. ✅✅ VERIFIED END TO END — 63.02 against a predicted 63.01

Both parameter sets fitted on the **344 train tiles** and applied unchanged to all **398 val
tiles**. `cfg_vaihingen_scale.py` was written by `scale_transfer.py --deploy-cfg` straight from
the fit, never transcribed — the segmentor's length check cannot catch a **permutation**.

| | predicted | **`eval.py`** | Δ |
|---|---|---|---|
| **mIoU** | 63.01 | ⭐ **63.02** | ⭐ **0.01** |
| road *(impervious surface)* | 78.85 | 78.84 | 0.01 |
| tree | 74.00 | 73.99 | 0.01 |
| building | 87.33 | 87.35 | 0.02 |
| grass *(low vegetation)* | 58.11 | 58.09 | 0.02 |
| car | 73.85 | 73.90 | 0.05 |
| `clutter` | 5.90 | 5.95 | 0.05 |

⭐ **Max per-class disagreement 0.05 — the tightest in the project** (LoveDA 0.04 on the headline
but 0.04 per class, UAVid 0.14, DLRSD 0.20, Potsdam 0.23). **Eighth verified chain**, and the
first to exercise a `confidence_threshold` other than 0.5.

### The chain, and both metrics agree

| | A published τ | **C both levers** | Δ |
|---|---|---|---|
| full mIoU | 60.76 | ⭐ **63.02** | **+2.26** |
| ⭐ **catch-all-excluded** | 71.62 | ⭐ **74.43** | ⭐ **+2.81** |
| `clutter` | 6.37 | 5.95 | −0.42 |
| ⭐ **aAcc** *(pixel accuracy)* | 81.26 | ⭐ **84.08** | ⭐ **+2.82** |

✅ **Full +2.26, land cover +2.81, catch-all −0.42.** The gain is land cover, not a repaired
catch-all. ⭐ **And `aAcc` rises 2.82, so the picture improves and not only the class average** —
the fifth dataset where that holds, against LoveDA's −0.37.

### ✅ The configuration trap the pre-registration named — checked, and clean

`cfg_vaihingen_scale.py` carries **`confidence_threshold=0.4`**, inherited from
`cfg_vaihingen.py`, not the hardcoded 0.5 that once made generated configs run a *different
model*. ⭐ **That fix had never been exercised on a dataset whose base value differs. It is now.**

### ⛔ Lever 2 is honestly null here, and two protocols agree

| | lever 1 | lever 2 |
|---|---|---|
| 5-fold within val, group-disjoint | **+2.02 ± 0.89**, 5/5 | **+0.60 ± 0.42**, 4/5 — ⛔ *the script refuses to call it* |
| **train → val transfer** | ⭐ **+1.98** | ⛔ **+0.28** |
| permutation control, 200 draws | — | ⛔ **5.5% of shuffles match or beat it** |

⭐ **Lever 1 keeps 98% of its within-split value across a split boundary** — better than UAVid's
77%, and consistent with the 1.04× discard-rate match that predicted it (`§9`, on the record
before the run).
⛔ **Lever 2 cannot be claimed.** UAVid's control gave **0 of 200**; here 5.5% of random
reassignments do as well. **Scaling *something* helps a little; *this* assignment is not shown to
carry.**

⭐ Its transfer captures **72%** of the destination bound (arm D, +3.13) and lever 1 alone **63%**.

### ⭐⭐ Where Vaihingen leaves the two-lever picture

| | lever 1 | lever 2 |
|---|---|---|
| LoveDA (SAM 3) | +1.18 | +1.16 |
| Potsdam (SAM 3) | +0.59 | ⭐ **+4.86** |
| UAVid (SAM 3) | +1.34 | ⭐ **+5.89** |
| DLRSD (SAM 3) | +2.37 | ⭐ **+5.84** |
| ⭐ **Vaihingen (SAM 3)** | ⭐ **+2.02** | ⛔ **~0** |
| ConInfer-LoveDA (CLIP) | +2.51 | ⛔ −0.10 |
| ConInfer-Potsdam (CLIP) | +1.99 | +1.77 |

> ⭐⭐ **Lever 1 is positive in 7 of 7 cells and sits in a narrow band, +0.59 to +2.51. Lever 2
> ranges from −0.10 to +5.89 and is null in two of seven.** The threshold is the **reliable**
> lever; the scale is the **high-payoff, high-variance** one. That is a more honest framing than
> the paper's current one, which leads with lever 2 as *"the biggest result"*.

⭐ **And there is a candidate rule for which you get, measured on two datasets with identical
prompts:**

| | of its missing recall, lost to the **threshold** | lever 2 |
|---|---|---|
| Potsdam `tree` | **2.9%** — 95% lost at the **argmax** | ⭐ **+4.86** |
| Vaihingen `grass` | ⭐ **15.7%** — 37% threshold-reachable | ⛔ **~0** |

⚠️ **Two points, not a law.** ⭐ But `reachability.py` already computes this statistic and has run
on LoveDA, OEM and Potsdam, so extending it to all seven cells is CPU work, not GPU work — and it
would answer the paper's largest open question: *why does lever 2 vary twentyfold?*

### How to quote Vaihingen

| | |
|---|---|
| reproduction *(their config, unchanged)* | **60.76** vs published **60.8** |
| ⭐ **the method, verified end to end** | ⭐ **63.02, +2.26** *(land cover +2.81, aAcc +2.82)* |
| of which lever 1 | **+1.98** — fitted on a disjoint split, 98% of its within-split value |
| ⛔ of which lever 2 | **+0.28** — ⛔ **fails its permutation control, do not claim it** |

---

## 11. ⭐⭐⭐ WHY LEVER 2 IS NULL HERE — measured on both sides, and it is a candidate RULE

The confusion matrices answer it directly. For each dataset's **starved** class (high precision,
low recall — the one lever 2 exists to repair), where do its pixels actually go, and **is the
class holding them right or wrong?**

| | starved class | biggest **donor** | mass it holds | **donor is wrong** | opportunity | lever 2 |
|---|---|---|---|---|---|---|
| ⭐ **Potsdam** | `tree` | ⭐ **`grass`** | ⭐ **47.4%** | ⭐ **35.6%** | **16.9** | ⭐ **+4.86** |
| ⛔ **Vaihingen** | `grass` | **`tree`** | **19.0%** | ⛔ **19.3%** | **3.7** | ⛔ **+0.28** |

> ⭐⭐⭐ **Lever 2 pays in proportion to how much of the starved class a single competitor holds
> AND how often that competitor is wrong. Potsdam's opportunity is 4.6× Vaihingen's, and both
> factors point the same way.**

**Vaihingen's full split for `grass` (42.9% of its pixels missing):**

| goes to | share of `grass` | that class's precision | whose lever |
|---|---|---|---|
| ⭐ **`clutter`** *(the discard)* | **15.7%** | ⭐ **6.7% — nearly always wrong** | ⭐ **lever 1, cheap** |
| ⛔ **`tree`** | **19.0%** | ⛔ **80.7% — usually right** | ⛔ lever 2, expensive |
| `building` | 4.3% | ⛔ **90.5%** | ⛔ expensive |
| `road` | 3.7% | ⛔ **94.5%** | ⛔ expensive |
| `car` | 0.2% | 76.4% | — |

⭐ **The cheap mass sits behind the threshold and lever 1 takes it: `grass` +4.02.** The argmax
mass is held by classes that are right 81–95% of the time, so **roughly four in five of the
pixels lever 2 would take from `tree` are pixels `tree` gets right.** That is the measured −0.34
on `tree` and −1.17 on `building` against +1.99 on `grass`, and it is why lever 2 keeps only
**40%** of what it wins here against Potsdam's **97%**.

⭐⭐ **And the symmetry is striking: on BOTH datasets the starved green class loses to the OTHER
green class — `tree`→`grass` on Potsdam, `grass`→`tree` on Vaihingen. Identical prompts, identical
confusion pair, direction flipped by the sensor.**

### ⭐ What this would be worth if it extends

The paper's largest unanswered question is **why lever 2 ranges from −0.10 to +5.89.** This gives
a mechanism with two measurable terms, computed from a confusion matrix in seconds:

```
opportunity(c) = (share of class c's pixels held by its biggest competitor)
               × (that competitor's false-positive rate)
```

⚠️ **n = 2.** It is motivated rather than fitted, and it is measured on the two datasets that
share a vocabulary, which is the best-controlled pair available. ⛔ **It is not a law until it is
computed on the other five cells** — LoveDA, DLRSD, UAVid, and both ConInfer arms — and every one
of those confusion matrices already exists. **CPU work, not GPU work.**

⚠️ And it must be checked against the case that already resists a simpler version of this story:
**LoveDA's `barren` runs at 51.49% precision** — a badly-calibrated class — **yet lever 2 there is
only +1.16.** If the rule is right, LoveDA's *starved* class must have a small or well-calibrated
donor. If it does not, the rule fails on its first extension and is reported as such.
