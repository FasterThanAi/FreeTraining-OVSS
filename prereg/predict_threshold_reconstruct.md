# Pre-registration — one curve and one number: how accurate must each be?

**Committed 23 Sep 2026, before `threshold_reconstruct.py` is run on any cache.**
Implemented and self-tested on synthetic data only.

## Where this comes from, and the caveat it exists to remove

`THRESHOLD_LAW_RESULTS.md` §10: an isotonic estimate of the local precision curve, plus the
condition `q = IoU/(1+IoU)`, returns the swept oracle threshold **exactly on 52 of 54 classes**.

⛔ **But that solver reads `IoU(t)` to build its own target, and `IoU(t)` is the sweep.** It
proved the condition exact and reduced supervision by nothing. This removes that.

## What is removed

`IoU(t)` is **rebuilt** from the curve instead of read:

| | | supervision |
|---|---|---|
| `n(b)` | pixels class *c* wins in bin *b* | ⭐ **label-free** — a count |
| `N(t) = Σ_{b≥t} n(b)` | | ⭐ **label-free** |
| `q(b)` | local precision in bin *b* | **the curve** |
| `TP(t) = Σ_{b≥t} q(b)·n(b)` | | from the curve |
| `K` | the class's true pixel count | **one scalar** |
| `IoU(t) = TP / (N + K − TP)` | | |

> **The labelled input collapses to one curve and one number per class.** This measures how
> accurate each has to be **before** anything is built to estimate them — the
> `DROP_CATCHALL_RESULTS.md` rule, which killed an equally plausible idea in two minutes of CPU.

⭐ **And `K` is a QUANTIFICATION problem, not a segmentation one** — *how many pixels of this
class exist*, which has its own literature (BBSE; Saerens et al.'s EM for prior shift). Naming
that in advance matters: if `K` must be known to a few percent, the remaining step is a studied
but genuinely hard problem; if a factor of two will do, it is nearly free. **R2 decides which.**

## Predictions

| | prediction | falsified by |
|---|---|---|
| **R1** | **reconstruction is faithful** — true curve, true `K`, costs < **0.5 mIoU** against the sweep | ≥ 0.5 |
| ⭐ **R2** | **`K̂` anywhere in 0.7–1.5× costs < 0.5 mIoU** — the scalar is cheap | any point in that range ≥ 0.5 |
| ⭐ **R3** | **a ±0.05 bias in the curve costs < 0.5 mIoU** — this is the accuracy spec a label-free estimator must hit | either sign ≥ 0.5 |
| **R4** | **the naive label-free `K = N(0)` FAILS** (≥ 0.5 mIoU), so `K` is not free for nothing | it succeeds |
| **R5** | `N(0)/K` spans more than **3×** across classes, which is why R4 should fail | span ≤ 3× |

**R1 is a gate, not a discovery.** Isotonic pooling preserves the weighted mean inside each
block, so `Σ q̂·n` equals the true `TP` at every block boundary; the reconstruction should be
near-exact and a failure would mean an implementation error, not a finding.

⭐ **R3 is the one that matters.** It converts *"build a mixture model to estimate `q`"* into
*"build one accurate to ±X"*, with X measured in advance. If ±0.05 is tolerable, that is a
loose spec and a mixture model is worth attempting. If only ±0.01 works, it is not.

## What each outcome means, decided in advance

- ⭐ **R2 and R3 both hold** → the remaining unsupervised problem is a **curve to ±0.05** and a
  **scalar to ±30%**, which is a concrete, priced specification. The mixture-model experiment
  becomes worth pre-registering, with those tolerances as its gate.
- ⚠️ **R3 holds, R2 fails** → the curve is easy and the scalar is the blocker. The next step is
  then a quantification method (BBSE / EM), not a mixture model, and that is a different and
  better-studied literature.
- ⛔ **R3 fails** → a label-free curve would have to be more accurate than any plausible
  estimator, and the label-free programme **closes here** with the condition reported as a
  descriptive result: it explains the fitted thresholds, explains twelve failed rules, and
  cannot replace the 200 labelled tiles. **An acceptable outcome; it must not be softened.**
- ⛔ **R1 fails** → an implementation error. Fix the code, do not reinterpret the result.

## ⛔ What this still does NOT establish

**Every number is label-derived.** `q` is fitted on labelled per-bin precision and `K` is the
true count. This prices what an unsupervised estimator must achieve; **it is not one**, and no
claim about label-free calibration follows from this run.

⚠️ **And the standing risk, restated.** This is the third experiment in this line. The first
(T3) failed; the second (isotonic) passed but did not reduce supervision. **If this one prices
the tolerances as impossibly tight, that is the answer** — the branch above is written down so
a fourth attempt cannot be improvised afterwards.

## ⭐ A process fix, applied here

Four pre-registered predictions have been lost to reports that computed a quantity and did not
print it — T2 and T3 in the first round, I4 and I5 in the second. **`threshold_reconstruct.py`
generates its verdict table from the prediction list itself**, so a prediction that exists in
the code cannot be missing from the report.

## Protocol, fixed now

- `scripts/threshold_reconstruct.py`, one pass per cache, CPU only, no new inference
- the same seven caches, 200 bins, isotonic curve weighted by per-bin pixel count
- `K̂/K` swept over 0.5, 0.7, 0.9, 1.0, 1.1, 1.5, 2.0
- curve bias swept over −0.10, −0.05, −0.02, 0, +0.02, +0.05, +0.10
- scoring always uses the true swept IoU — the reconstruction chooses, the sweep judges
