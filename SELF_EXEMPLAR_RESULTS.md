# Self-exemplar prompting (Potsdam, grass/tree): the closure fires, and lever 2 absorbs it

**28 Sep 2026.** Pre-registered in `prereg/predict_self_exemplar.md` (`f75bf86`). Setup: 300
held-out Potsdam tiles, 5 folds, paired comparisons, both levers refit for every arm.

## The instrument works

| gate | result |
|---|---|
| G0: our forward pass reproduces the pipeline | max \|Δ\| **0.0** |
| G1: exemplars change SAM 3's scores | mean \|E1 − T\| **0.039**, on 296 of 300 tiles |
| G2: tiles that get a tree or grass exemplar | **78%** |

## The result: a gain before the levers, gone after them

| E1 − T | mean | sd | folds + | catch-all-excluded |
|---|---|---|---|---|
| A (no lever) | **+2.12** | 2.54 | 4/5 | +2.64 |
| B (+ per-class τ) | **+2.72** | 2.19 | 5/5 | +2.87 |
| **C (+ scale, the method)** | **−0.40** | 2.27 | 1/5 | −1.41 |
| E2 (with negatives) at C | −5.94 | 3.04 | 0/5 | −6.60 |

- **Pair AUC, tree vs grass: T 0.874, E1 0.867, E2 0.829.** The exemplars add **no evidence that
  separates the pair**.
- `tree` recall at C falls, 71.3 → 68.8.
- The only real class that gains is `clutter` (14.70 → 19.56).

| | prediction | |
|---|---|---|
| S1 | C(E1) − C(T) ≥ +1.0, gated | ⛔ FAILS (−0.40) |
| S2 | pair AUC +0.03 | ⛔ FAILS (−0.007) |
| S3 | negatives hurt (E2 < E1) | ✅ −5.94, matching arXiv 2604.05433 |
| S4 | gain larger before the levers than after | ✅ +2.12 at A vs −0.40 at C |
| S5 | `tree` recall rises | ⛔ FAILS |

**Closure fires.** Per the pre-registration: no retuning, and no Vaihingen run.

## What it means

Box exemplars shift **how strongly each class fires**. That is the same kind of change a per-class
scale makes, so lever 2 absorbs it completely. They do not make grass and tree more separable: the
pair AUC is unchanged.

This is the **fifth substitution** with lever 2, after TTA, UAVid's one-word fix, DLRSD `court`
and the fitted vocabulary. Every input SAM 3 accepts (words, views, boxes) moves the per-class
*level* of the scores, and the scale already sets that level. **The remaining grass/tree error needs
evidence from outside SAM 3's prompt-conditioned heads.**
