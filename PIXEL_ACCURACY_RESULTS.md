# Pixel accuracy — does the PICTURE get better, not just the class average?

**17–18 Sep 2026.** `scripts/pixel_accuracy.py`, `fig_pixel_accuracy.py`, `fig_pixel_maps.py`.
CPU only, computed from the cached score stack on the **same held-out tiles `eval.py` ran on**,
with the same fitted vectors read out of the deployed configs.

---

## 1. Why this exists

Every headline in this project is **mIoU — a mean over classes**. A reader is entitled to ask
the other question: *of all the pixels in the image, how many more are now right?* That is
**overall pixel accuracy (`aAcc`)**, and it is **weighted by pixel count**, so a rare class
cannot move it. The two metrics can disagree, and where they disagree the disagreement is the
finding.

**Definitions, exactly as mmseg's `IoUMetric` computes them:**

| | formula | reads as |
|---|---|---|
| `aAcc` | Σ_c (correct pixels of c) ÷ Σ_c (pixels labelled c) | *share of all labelled pixels that are right* |
| per-class `Acc` | correct pixels of c ÷ pixels labelled c | **recall** of class c |
| IoU | TP ÷ (TP + FP + FN) | what the headline averages |

⚠️ Pixels with no ground truth (mask value 0) are excluded from every column, as mmseg excludes
them.

---

## 2. The instrument, and its gate

The script streams each held-out tile, applies the three decision rules to the cached scores,
and accumulates one confusion matrix per rung. **It prints its own mIoU next to `eval.py`'s and
refuses to pass if any rung is off by more than 0.15**, because if the mIoU disagrees the
accuracy cannot be trusted either.

| gate | measured | eval.py | Δ |
|---|---|---|---|
| DLRSD mIoU A / B / C | 37.33 / 39.09 / 44.45 | 37.27 / 39.04 / 44.42 | ≤ 0.06 |
| ⭐ **DLRSD aAcc A / C** | **59.00 / 65.79** | **58.94 / 65.78** | ⭐ **0.06 / 0.01** |
| Potsdam mIoU A / B / C | 57.63 / 58.40 / 63.30 | 57.60 / 58.35 / 63.27 | ≤ 0.05 |

✅ Both datasets passed. ⭐ **DLRSD's `aAcc` is verified against the pipeline directly**, so the
instrument is checked on the metric it reports, not only on mIoU.
✅ Correctness of the arithmetic is asserted against a brute-force per-pixel loop on two
synthetic datasets — one with an unscored sink (DLRSD's shape) and one with a scored catch-all
(Potsdam's) — in the tests shipped beside the script.

---

## 3. The headline table

| % of all labelled pixels correct | A baseline | B + per-class τ | C + per-class scale | C − A |
|---|---|---|---|---|
| **DLRSD** (1701 tiles) | 59.00 | **58.51** | **65.79** | ⭐ **+6.79** |
| **Potsdam** (1816 tiles) | 76.99 | **76.98** | **80.76** | ⭐ **+3.77** |

| discarded share of labelled pixels | A | B | C |
|---|---|---|---|
| DLRSD | 5.88% | **12.78%** | 10.56% |
| Potsdam | 5.65% | 5.73% | 4.89% |

> ⭐⭐ **The method improves the picture, not just the class average.** This is the answer to
> *"your mIoU rose because you fixed three tiny classes"* — `aAcc` cannot be moved that way.

---

## 4. ⭐ THE THEORY: lever 1 *cannot* raise pixel accuracy on DLRSD, and this is provable

Lever 1 changes **no argmax**. It only decides whether the class that already won is kept or
sent to `bg_idx`. On DLRSD `bg_idx` is an **unscored sink**, so a discarded pixel is wrong for
its true class, always. For one pixel there are exactly two cases:

| the argmax was | raising τ_c discards it → | effect on aAcc |
|---|---|---|
| **correct** | correct → discarded | ⛔ **−1** |
| **wrong** | wrong → discarded | **0** |

and symmetrically, lowering τ_c can only turn a discard into a correct pixel (+1) or into a
wrong one (0). So:

> **On a dataset whose discard target is unscored, `aAcc` is monotone in the threshold vector:
> it can only fall as any τ_c rises. The aAcc-optimal threshold vector is therefore τ = 0 for
> every class — "never discard anything".**

That is not what mIoU wants, because mIoU counts a false positive against the class that made
it. The fit (objective = real-class mIoU) raised most DLRSD thresholds — discards go
**5.88% → 12.78%** — and pays **−0.49 aAcc** to buy **+1.77 mIoU**. Both numbers are correct;
they price different things.

⭐ **A second exact statement, useful for reading the per-class figure.** Under rung B the
argmax is fixed, so a class's recall depends on **its own threshold alone**:

```
Acc_c(B) = |{pixels: gt = c, argmax = c, raw score ≥ τ_c}| / |{gt = c}|
```

**A class's bar therefore moves down if and only if its own threshold went up.** No
cross-class effect can be involved, and that is visible in the figure:

| DLRSD class | A | B | so its τ went |
|---|---|---|---|
| `water` | 75.56 | **61.18** | **up** |
| `airplane` | 97.65 | **84.93** | **up** (deliberately — see §6) |
| `field` | 47.79 | 36.67 | up |
| `tanks` | 45.37 | 25.45 | up |
| `pavement` | 82.65 | **87.12** | **down** (fitted τ = 0.000) |
| `trees` | 74.58 | 78.57 | down |

⛔ **Potsdam does not obey the monotone rule**, and the reason is its label design: `bg_idx = 5`
**is** `clutter`, a scored class. A discard there is a `clutter` prediction, which is *correct*
wherever the truth is clutter. Lever 1 is consequently near-exactly neutral (−0.01) rather than
negative, and `clutter`'s own recall *rises* (33.38 → 33.96).

---

## 5. ⭐ Why lever 2 CAN raise it

Lever 2 changes **which class wins**, so a wrong pixel can become a right one — the one thing a
threshold can never do. That is where all of the pixel-accuracy gain comes from: **+7.28 on
DLRSD and +3.78 on Potsdam**, measured from rung B.

| biggest per-class accuracy gains, C over A | | |
|---|---|---|
| Potsdam `tree` | 38.72 → **66.85** | **+28.1** |
| DLRSD `grass` | 32.25 → **58.71** | **+26.5** |
| DLRSD `bare soil` | 21.97 → **44.58** | +22.6 |
| DLRSD `court` | 44.15 → **65.24** | +21.1 |
| DLRSD `ship` | 15.20 → **29.08** | +13.9 |

| and the losses | | |
|---|---|---|
| DLRSD `water` | 75.56 → **57.29** | ⛔ **−18.3** |
| DLRSD `field` | 47.79 → 32.45 | −15.3 |
| DLRSD `airplane` | 97.65 → 84.89 | −12.8 *(intended)* |
| Potsdam `car` | 96.91 → 91.76 | −5.1 |
| Potsdam `grass` | 83.65 → 79.85 | −3.8 |

---

## 6. ⚠️ How to read a per-class accuracy drop

**Per-class accuracy is recall.** It rises whenever a class is predicted more — including
wrongly — so a fall is not automatically a loss:

- ⭐ **`airplane` is supposed to fall.** It fired almost everywhere: recall **97.65%** at
  precision **59.03%**. A threshold of 0.955 takes it to **85.05 / 84.87** — its **IoU rises
  +15.6** while its accuracy bar drops 12.8. The bar shows the cost; the IoU shows the point.
- ⛔ **`water`'s fall is a genuine loss.** Its IoU falls too (−2.73 under both levers), which is
  why it is named as this dataset's worst class everywhere it is quoted.

⛔ **Never read the per-class accuracy figure alone.** Read it beside precision and IoU, both of
which the JSON carries.

---

## 7. ⭐⭐ Where the two metrics disagree, and why it matters

Widening lever 2's search range (@ARGMAX_SCALING_RESULTS.md) gives the sharpest case:

| DLRSD, both verified by `eval.py` | mIoU | aAcc |
|---|---|---|
| search range 0.40–2.50 *(the method)* | 44.42 | **65.79** |
| search range 0.10–10 | ⭐ **45.52** | ⛔ **63.66** |

**The wider range gains 1.10 mIoU and loses 2.13 points of pixel accuracy.** Four rare classes
covering 7.3% of the pixels gain 34 IoU between them; `buildings`, `water` and `pavement` —
39.4% of the pixels — pay for it. mIoU counts every class once and rewards the trade; `aAcc`
counts pixels and refuses it.

> ⭐ **This is `WEEK3 §9h`'s leverage argument applied to our own method.** It is the reason the
> headline stays on the pre-registered range, and it is a caution the paper should state
> plainly: **a class-averaged metric can be improved by decisions that make the average picture
> worse.**

⚠️ Potsdam's comparison is cross-source — 80.76 from the cache against 80.48 from `eval.py` on
the wider range — so the −0.28 there is indicative, not a like-for-like measurement, until the
default range's `aAcc` is read off a pipeline run.

---

## 8. The right/wrong maps

`fig_pixel_maps.py` colours **every pixel** by outcome, baseline against ours:
green = correct · red = a different class · dark grey = discarded · white = no ground truth,
plus a fifth panel showing what the method **changed**: green fixed, red broken, yellow one
error swapped for another.

- `docs/pixel_maps_dlrsd/sheet.png`, `docs/pixel_maps_potsdam/sheet.png` — four tiles each,
  chosen to argue rather than to flatter: the biggest gain, the **biggest loss**, a tile the
  method barely touches, and a median tile.
- `--all` writes every held-out tile plus an `index.csv` sorted worst-first.

⭐ Tiles are selected by the script, not by hand: DLRSD's loss panel is `buildings57`
(94.1% → 21.3%) and Potsdam's is `5_13_5488_3072_6000_3584` (88.5% → 45.8%). **A failure panel
stays in the sheet** — the five-fold gains are averages, and a sheet of four wins would
misrepresent them.

---

## 9. Reproducing it

```bash
python scripts/pixel_accuracy.py --preset dlrsd     # writes results/dlrsd/pixel_accuracy.{json,md}
python scripts/pixel_accuracy.py --preset potsdam
python scripts/fig_pixel_accuracy.py \
  --json results/dlrsd/pixel_accuracy.json results/potsdam/pixel_accuracy.json \
  --out docs/fig_pixel_accuracy                     # add --rungs A,C for baseline vs ours only
python scripts/fig_pixel_maps.py --preset dlrsd --auto --out docs/pixel_maps_dlrsd
```

The plot script **refuses to draw** a JSON whose gate failed, so a figure cannot be produced
from numbers that disagree with `eval.py`.

---

## 10. What is not measured yet

⚠️ **LoveDA and UAVid have no `aAcc` row from this instrument.** UAVid's is known from its
`eval.py` run (79.24 → 84.81, @UAVID_RESULTS.md §18) but not the per-class accuracy table;
LoveDA has neither. Each is one CPU pass once its deploy config and held-out split are pointed
at the script.
⚠️ Potsdam's `aAcc` has not been read off a pipeline run on the **default** range (§7).

---

## 11. ⛔⛔ LoveDA LOSES PIXEL ACCURACY — the fourth dataset, and the first negative

**22 Sep 2026.** `pixel_accuracy.py --preset loveda`, the 1469 held-out tiles of the
**reorder** deployment (@ARGMAX_SCALING_RESULTS.md), τ = 0.5, the deployed vectors read from
the generated configs. ✅ **Gate passed on all three rungs, largest gap 0.02.**

| LoveDA, 1469 held-out tiles | mIoU | **aAcc** | discarded |
|---|---|---|---|
| A published τ = 0.5 | 47.64 *(eval.py 47.65)* | **64.07** | 42.90% |
| B + per-class τ | 47.66 *(47.68)* | ⛔ **62.51** | 33.47% |
| C + per-class scale | 49.03 *(49.02)* | **63.70** | 35.05% |
| **total** | ⭐ **+1.38** | ⛔ **−0.37** | −7.85 pp |

> ⛔⛔ **The method gains 1.38 mIoU on LoveDA and costs 0.37 points of pixel accuracy.
> Three datasets gain on both metrics; this one does not.**

| dataset | catch-all share of GT | Δ mIoU | **Δ aAcc** |
|---|---|---|---|
| DLRSD | **0.00%** | +7.15 | ⭐ **+6.79** |
| Potsdam | 4.29% | +5.67 | ⭐ **+3.77** |
| UAVid | 16.16% | +6.69 | ⭐ **+5.57** |
| ⛔ **LoveDA** | ⛔ **36.1%** | +1.38 | ⛔ **−0.37** |

### ✅ §11a — THE MECHANISM IS MEASURED, and the decomposition closes to 0.001

The per-class table was read on 22 Sep. `aAcc` is the pixel-weighted mean of the per-class
recalls, so it decomposes with no residual:

| class | share of pixels | A | C | **C − A** | weighted |
|---|---|---|---|---|---|
| ⭐ **water** | 11.64% | 55.63 | 70.91 | ⭐ **+15.28** | +1.779 |
| ⭐ **forest** | 7.50% | 45.24 | 59.55 | ⭐ **+14.31** | +1.073 |
| barren | 4.40% | 53.85 | 62.48 | +8.63 | +0.380 |
| building | 7.29% | 78.69 | 79.86 | +1.17 | +0.085 |
| road | 4.65% | 70.69 | 71.65 | +0.96 | +0.045 |
| agricultural | 28.35% | 62.10 | 61.87 | −0.23 | −0.065 |
| ⛔ **`background`** | ⛔ **36.17%** | 69.69 | 59.55 | ⛔ **−10.14** | ⛔ **−3.668** |
| | | | | | **−0.371** |

> ⭐⭐ **The six real classes contribute +3.30 and the catch-all alone −3.67. Every real class
> improves except `agricultural`, which loses 0.23.** The hypothesis in the first draft of this
> section is confirmed exactly: the loss is `background`'s recall falling 10.14 points across
> 36.17% of every labelled pixel.

⭐⭐ **AND OUR OWN REPORTING RECOMMENDATION RESOLVES IT.** `WEEK3 §9h` recommends reporting the
metric over the **real classes** beside the headline, because a catch-all moves the headline in
either direction without land cover changing. Applied to pixel accuracy — the share of
*real-class* pixels labelled correctly:

| LoveDA | A | C | Δ |
|---|---|---|---|
| full `aAcc` | 64.07 | 63.70 | ⛔ **−0.37** |
| ⭐ **real-class pixels only** | **60.89** | **66.06** | ⭐ **+5.16** |

**So LoveDA is not the dataset where the method fails to improve the picture; it is a third
independent instance of the catch-all artefact**, after OpenEarthMap's `background` inflating
mIoU by +22.67 (§8.1) and LoveDA-urban's deflating it by −3.51 (§9e). ⭐ **The first two were
about mIoU; this one is about pixel accuracy, which the paper had been treating as the
artefact-free metric.** It is not artefact-free — it is artefact-free with respect to *rare*
classes, which is a different property.

✅ **A fifth independent consistency check, unplanned.** The rung-A column here reproduces
`WEEK1 §7.6`'s per-class accuracy table, measured ten months earlier on a different split by a
different script: building 78.69 against 78.6, road 70.69 / 70.5, agricultural 62.10 / 62.0,
barren 53.85 / 53.9, forest 45.24 / 44.7, water 55.63 / 54.7.

⛔ **What to quote:** the full column as the headline, because it is what a reader will compute,
**with the real-class column beside it** — exactly the discipline this project recommends to
others.

### ⚠️ The original reading, before the per-class table was read

LoveDA's `background` is a **scored** catch-all covering **36.1%** of ground truth, and
**42.90%** of labelled pixels are assigned to it at the published threshold — by far the
largest in the project. A pixel correctly left in that class is *correct* for `aAcc`. Our
fit lowers most LoveDA thresholds (`water` 0.5 → 0.175), which pulls pixels **out** of the
catch-all: discards fall **42.90% → 33.47%** at rung B. Every true-background pixel pulled
out is a new error, and there are a great many of them to lose.

⭐ **That is the same trade the method is built to make** — @DISCARD_AFTER_RESULTS.md measures
that rung B recovers real-class pixels at **77.7%** correct and rung C at **79.2%**, far
better than lowering τ globally (36.6%). **But `aAcc` also counts what the recovery costs the
catch-all, and mIoU divides that cost by seven classes while `aAcc` weighs it by pixels.**

⛔ **Four points and a post-hoc reading. State it as a hypothesis.** UAVid sits at 16.16%
catch-all and gains **more** accuracy than Potsdam at 4.29%, so the relation is not monotone
in catch-all share, and this project has been burned before by fitting a line through four
points (@SCENE_ADAPTIVE_RESULTS.md §8). ⚠️ **The per-class accuracy table for LoveDA has not
yet been read**, and it is what would settle whether the loss is `background`'s recall
falling as predicted or something else.

### ⭐ Two things this sharpens

⭐ **Lever 1 costs 1.56 points of accuracy here for +0.02 mIoU.** ⚠️ That particular
deployment draw was unlucky for thresholds — τ alone gives +0.03 against a five-fold +1.16 —
so the *mIoU* figure is not representative. **The accuracy cost is not a draw artefact**: it
follows from the thresholds moving down on a dataset whose catch-all is a third of every
image, and the same movement is what the five-fold fits.

⛔ **And the discard rate is NOT monotone across our own rungs**: 42.90% → 33.47% → **35.05%**.
The scale *re-discards* 1.58 points of pixels the thresholds had released, because changing
which class wins the argmax also changes which raw score the threshold reads. **Do not
describe the method as "recovering discarded pixels" without this row** — lever 2 partly
undoes lever 1's recovery and improves the result anyway.

### What to quote

⭐ **Report all four datasets, including this one.** The paper's claim is that the picture
improves and not only the class average; on LoveDA that claim **fails**, and it fails on the
dataset with the largest catch-all — which is the same label-design axis the rest of the
paper is about. **A reviewer who computes `aAcc` on LoveDA themselves must find it in our
table, not discover it.**
