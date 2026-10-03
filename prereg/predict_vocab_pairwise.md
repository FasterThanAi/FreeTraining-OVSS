# Pre-registration: the label-free pairwise prompt check, at scale

**Written 3 Oct 2026. This is BEFORE `vocab_pairwise.py` has read any real cache, and BEFORE the
Potsdam word cache exists.** `git log` is the timestamp. This file is not edited afterwards.

- Script: `scripts/vocab_pairwise.py`.
- Tests: `scripts/test_vocab_pairwise.py` (all pass on synthetic caches).
- Potsdam pool: `configs/vocab_pool_potsdam.json`.

## Why

`prereg/predict_vocab_labelfree.md` closed **exclusivity as a search**. Its V1 failed: 36.20 against a bar of 44.13, because the search rewards words that grab the undetectable catch-all.

As a **pairwise check**, the same statistic agreed with the label on **4 of 4** scorable swaps, and it picked the label-best combination on both pair datasets. Four is not evidence, and two of those swaps came from the very cases that motivated the statistic.

This test scores **every** single-word decision that the LoveDA 36-word cache allows. It then adds a third dataset that has never been looked at.

## The test, fixed now

**Decisions.** Each decision changes exactly one class's word set, relative to the published vocabulary:

- **replace**: the class's set becomes `{w}`, for every pool word `w` of that class;
- **add**: the set becomes `published ∪ {w}`;
- **remove**: the set becomes `published − {w}`, where the published set has more than one word.

A resulting set equal to the published one is skipped. Duplicates are scored once, and a replacement label takes precedence.

| | decisions | real-class | catch-all |
|---|---|---|---|
| LoveDA | 60 (32 replace, 25 add, 3 remove) | 52 | 8 |
| Potsdam | 22 (11 replace, 11 add) | 20 | 2 |

**What is measured for each decision:**

- `ΔE`, the change in exclusivity. The statistic is unchanged from `vocab_labelfree.py`: mean winner-minus-runner-up over all sampled pixels, 8192 px/tile, seed 0.
- `Δcoverage`, as a control.
- `ΔmIoU` (full) at the published τ, with no per-class τ and no scale.

**Scoring rules:**

- A decision is **scorable** if `|ΔmIoU| ≥ 0.2`.
- Exclusivity **agrees** if `sign(ΔE) = sign(ΔmIoU)`.
- Significance uses a one-sided binomial sign test against 50%.
- Labels are read only for scoring.

**The Potsdam pool**, chosen now:

| class | words |
|---|---|
| road | `road`, `impervious surface`, `pavement`, `parking lot` |
| building | `building`, `roof`, `house` |
| grass | `grass`, `low vegetation`, `lawn` |
| tree | `tree`, `trees`, `shrub` |
| car | `car`, `vehicle` |
| clutter | `clutter`, `background` |

It includes the official class names and both ConInfer prompt choices (`road,parking lot`, `clutter,background`).

## Caches

| dataset | cache | τ | status |
|---|---|---|---|
| LoveDA | `~/outputs/loveda_words/cache` (36 words, stride 4) | 0.5 | exists. Its pairwise decisions have **not** been computed: the earlier run did a greedy search only |
| Potsdam | `~/outputs/potsdam_words/cache` (17 words, stride 4) | 0.1 | **GPU pass after this commit** |

## Gates

- **G0.** On the pixel sample, the gated references reproduce their recorded `eval.py` mIoU within 0.3:
  - LoveDA `published` 47.38;
  - Potsdam `published` 57.83 and `lowveg` 55.12.
- The Potsdam word cache's own full-resolution `_gates.json` must also match those numbers within 0.15. If it does not, composition by max is not exact on Potsdam and nothing is read.

## Predictions

| | prediction |
|---|---|
| **P1** ⭐ *kill line* | LoveDA, real-class scorable decisions: agreement **≥ 70%** and sign-test **p < 0.05**, with **≥ 8** scorable |
| **P2** | LoveDA catch-all decisions: agreement **≤ 50%** (the known failure, predicted) |
| **P3** | LoveDA real-class: exclusivity agreement ≥ coverage agreement **+ 15 points** |
| **P4** ⭐ *out of sample* | Potsdam real-class scorable decisions: agreement **≥ 70%**, p < 0.05, with **≥ 5** scorable |
| **P4b** | Potsdam `grass → low vegetation`: **ΔE < 0** (label −2.71) |
| P5 | LoveDA Spearman(ΔE, ΔmIoU) over scorable real-class decisions **≥ 0.5** |
| **P6** | a one-step label-free vocabulary keeps mIoU **≥ published − 0.3** on each dataset. For each real class, take the decision with the largest ΔE, if ΔE > 0; the catch-all is never changed |

An underpowered P1 or P4 (too few scorable decisions) counts as **not passed**.

Point estimates:
- P1: about 75% real-class agreement.
- P2: about 40%.
- P4: about 70%.
- P6: about published + 0.5 on LoveDA.

## Branches

| outcome | what we do |
|---|---|
| G0 fails | Stop. It is a bug or the wrong cache. |
| **P1 fails** | ⛔ **The pairwise check is closed too.** The earlier 4/4 is reported as small-sample luck. No other statistic, bar, sample, decision family or class split is tried. |
| P1 holds, P4 fails | LoveDA-only. No claim beyond "it agreed on one dataset". |
| **P1 and P4 hold** | It is a label-free **prompt audit**: it flags harmful single-word choices in a released vocabulary. That becomes one paper subsection. Next, under a separate pre-registration, it is applied to an MLLM-generated candidate pool and compared with ProC-SAM3's constraint-based selection. |
| P6 fails, P1/P4 hold | An audit, **not** a selector: report the check, never the one-step vocabulary. |

⛔ **Not allowed after seeing a result:**

- changing the statistic, the 0.2 bar, the pixel sample, the decision families, or the real/catch-all split;
- dropping a decision or a word from either pool;
- re-running Potsdam with a different pool.

## Known limits, stated now

- **A weak replacement word can raise E by ceding contested pixels.** If the new word fires below τ, its pixels go to whichever neighbour was competing, and that neighbour now wins by a wide margin. The synthetic test reproduces this: `tree → wood` gives ΔE +0.19 against ΔmIoU −0.42. This is the most likely failure on real classes, and it looks like the catch-all failure seen from the other side.
- **Not independent decisions.** Several decisions share a class and its words, so the sign-test p is optimistic. It is reported as descriptive, not as a confirmatory p.
- **Transductive** and **sampled**, as in the earlier pre-registration. G0 checks the sample.
- **One reference point.** Each decision is judged relative to the published vocabulary only.

---

## Outcome — 3 Oct 2026: ⛔ CLOSED (P1 failed)

**LoveDA:**
- G0 ✅ (47.37).
- **P1 ⛔: 16/28 = 57%, p 0.286.**
- P2 vacuous: 0 catch-all decisions were scorable.
- P3 ⛔: 57% vs coverage 82%.
- P5 ⛔: +0.309.
- P6 ⛔: −7.67.

The failure is the pre-stated ceding mode on real classes (`barren` 0/6).

**Potsdam:** gates pass. **P4 ⛔ 7/18 = 39%, p 0.88.** P4b ✅. P6 ⛔ −1.40. Full record: `VOCAB_PAIRWISE_RESULTS.md`.
