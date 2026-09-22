# Pre-registration — are our per-class thresholds DERIVABLE rather than fitted?

**Committed 22 Sep 2026, before `threshold_law.py` is run on any cache.**
Synthetic validation was run first and is reported below; no real cache has been read.

## The question, and why it is not a thirteenth statistic

`CLAUDE.md` says: *"Do not look for a thirteenth statistic that fits five points."* That rule
was written about hunting correlations across five **dataset rows**. This is a different object
and the distinction has to be stated before the run, not after it:

| the eleven/twelve failed attempts | this |
|---|---|
| a **statistic** proposed, then scored | a **closed-form condition** derived from the metric |
| fitted across ~5 dataset rows | tested on ~**50** (dataset, class) cells |
| failure = another null | failure = the condition does not describe this pipeline, which is diagnostic |

## The derivation

`SEPARABILITY_RESULTS.md` proved that with the argmax fixed, `TP_c`, `FP_c`, `FN_c` depend on
`τ_c` **alone** — measured at exactly 0.000000 on 19 class-sweeps. So each threshold is the peak
of a one-dimensional curve. Write `N(t)` for the pixels class *c* wins at score ≥ t, `TP(t)` for
the correct ones, and `K` for the class's true pixel count — constant in *t*, because a pixel of
class *c* lost to **another** class's argmax cannot be recovered by any threshold. Then
`U(t) = N(t) + K − TP(t)` and

> **d(IoU)/dt = 0 ⟺ q(t) = IoU / (1 + IoU)**

where **q(t)** is the **local** precision at the threshold: the fraction of the *marginal* pixels,
those sitting right at *t*, that are correct.

⚠️ **ATTRIBUTION, stated before any result.** This is the IoU form of a published theorem —
Lipton, Elkan & Naryanaswamy (2014) showed the F1-optimal threshold is `F1*/2`, and
`F1 = 2·IoU/(1+IoU)` makes the two identical. Deriving it independently is evidence it is right,
**not a claim of priority**, and the paper must cite them.
⭐ **What is untested is the setting.** Their result assumes **calibrated probabilities**, where
the score at *t* **is** the local precision. SAM 3's scores are not calibrated, so the same raw
score carries different local precision for different classes — a candidate explanation for why
one global threshold is the wrong *shape*, which is this paper's central claim.

## ✅ Validated on synthetic data BEFORE the prediction was written

`threshold_law.py --selftest`, five regimes, optimum found by brute force:

| regime | oracle τ | IoU | q\* predicted | q measured | where | ΔIoU if solved by the condition |
|---|---|---|---|---|---|---|
| separated | 0.440 | 0.6783 | 0.4042 | 0.4006 | interior | **0.0001** |
| overlapping | 0.170 | 0.4249 | 0.2982 | 0.2955 | interior | 0.0000 |
| sharp | 0.500 | 0.9094 | 0.4763 | 0.4969 | interior | 0.0000 |
| no signal | 0.000 | 0.4590 | 0.3146 | 0.5243 | **floor** | 0.0000 |
| mostly wrong | 0.000 | 0.4800 | 0.3243 | 0.9930 | **floor** | 0.0000 |

⛔ **A badly-posed test was caught here and is recorded rather than hidden.** The first version
scored the two *floor* cases against the equality and reported the derivation as broken. A
first-order condition is an equality only at an **interior** optimum; at a boundary it makes an
**inequality** (`q > q*` at the floor, `q < q*` at the ceiling), and both hold. **Fourth
badly-posed prediction in this project**, after UAVid's U4 and DLRSD's D6 and W6.

## Predictions

Scored over every real class of every dataset. The catch-all is **excluded structurally**, not by
choice: a pixel below any threshold becomes the catch-all, so its IoU is coupled to all of them
and separability does not hold for it.

| | prediction | falsified by |
|---|---|---|
| **T1** | **interior equality** — mean \|q_local − q\*\| ≤ **0.10**, and ≥ **70%** of interior classes within ±0.10 | either bound missed |
| **T2** | **boundary inequality** — ≥ **80%** of floor classes have `q_local > q*`, and of ceiling classes `q_local < q*` | below 80% |
| ⭐ **T3** | **the condition LOCATES the peak** — solving for τ by the condition instead of sweeping costs < **0.5** mIoU, averaged over classes | ≥ 0.5 mIoU |
| ⭐ **T4** | **the collapse** — sd of oracle τ in raw-score space is ≥ **2×** its sd in local-precision space. On DLRSD specifically, a raw span of **0.000–0.915** becomes a precision-space span **< 0.40** | ratio < 2×, or DLRSD's span ≥ 0.40 |
| **T5** | **the control, and §9d's explanation** — mean \|q_**aggregate** − q\*\| ≥ **2×** mean \|q_local − q\*\| | ratio < 2× |
| **T6** | **backbone independence** — T1 holds on the **ConInfer (CLIP)** cache as well as the SAM 3 ones | T1 passes on SAM 3 and fails on ConInfer |

## What each outcome means, decided in advance

- ⭐ **T1, T3 and T4 hold** → the per-class thresholds this project fits are consistent with a
  closed-form optimality condition rather than being free parameters, and the raw-score spread
  that motivates the whole method collapses in precision space. **That is a derived method where
  there was an empirical one**, and T4 is a figure. The next question — estimating `q(t)`
  **without labels**, by mixture modelling of the score distribution — becomes well posed, and
  gets its **own** pre-registration. It is not claimed here.
- ⚠️ **T1 holds, T3 fails** → the condition is true but the peak is too flat to locate, which is
  itself informative: it would mean threshold choice is *insensitive* near the optimum and the
  gains come from getting the order of magnitude right, not the value.
- ⛔ **T1 fails (< 40% within band)** → the condition does not describe this pipeline. **The
  label-free programme built on it is dropped, not patched.** Likeliest causes to report, not to
  fix: the float16 cache and 200-bin grid, or per-class score distributions too ragged for a
  local estimate. **This branch is an acceptable outcome and must not be softened afterwards.**
- ⛔ **T6 fails** → the condition is a property of SAM 3's calibration rather than of the metric,
  which contradicts the derivation and means an error somewhere. Treat the run as suspect and
  re-check before reading anything else.

## ⛔ What this experiment does NOT establish

**It uses labels throughout.** `IoU(t)` and `q(t)` are both label-derived here. The experiment
asks only whether the condition **describes** thresholds we already fit with labels — the
prerequisite for a label-free rule, and nothing more. ⛔ **No claim about a label-free method may
be made from this run**, and the estimation step is a separate pre-registration with its own
gate.

## Protocol, fixed now

- `scripts/threshold_law.py`, one pass per cache, CPU only, no new inference
- local precision over a window of **±2 bins** of 200; the report prints sensitivity at ±1, 2, 4, 8
- every cache in the project, including **ConInfer (CLIP)** for T6 and both UAVid splits
- no split file: the condition is a property of the score distribution, so all tiles are used
