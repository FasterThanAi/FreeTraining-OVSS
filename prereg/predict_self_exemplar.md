# Pre-registration: can SAM 3 prompt itself with its own confident regions?

**Committed 27 Sep 2026, before any exemplar-prompted forward pass has been run.** The screen
script `scripts/self_exemplar_screen.py` is committed with this file. `git log` is the timestamp.

## Why

After both levers, the remaining error on Potsdam is mostly a **wrong class**, not a discard
(`ERROR_CEILINGS_RESULTS.md`):

- 12.8% of real pixels are in the wrong class, against 4.2% discarded.
- One pair, `grass↔tree`, carries a peeking ceiling of **+7.96 mIoU**.

**The decision side is exhausted.** SAM 3's own scores separate that pair at AUC **0.834**, and
lever 2's fitted ratio sits within **0.006** of the best any ratio rule can reach. Any further gain
needs **new evidence**. Adding views (TTA) was new evidence of a weak kind (the same pixels again),
and lever 2 absorbed it.

SAM 3 has an input channel this project has never used: **box exemplars**
(`Sam3Processor.add_geometric_prompt(box, label)`, verified present in the vendored copy).
Exemplars taken from *the same image* carry that image's own appearance of the class, including its
sensor, season and illumination. A fixed word, and a per-dataset scale, cannot carry that.

Priors from the literature, stated so they cannot be used selectively:

- arXiv 2607.09583: visual prompts align with overhead geometry, text prompts carry ground-level
  bias. That favours this idea.
- arXiv 2604.05433: SAM 3's own confident predictions help as positive references, while
  **negative** exemplars degraded few-shot segmentation. That argues against the negative arm.

## Design, fixed here

**Data.**

- Potsdam, **300 tiles** drawn at random (seed 0) from the tiles *not* among the 200 calibration
  stems of the recorded deployment (`results/explainer/potsdam.json`).
- Everything the rule needs comes from those 200 calibration tiles (`results/explainer/potsdam.npz`):
  - `w`, `tau_C`;
  - `H_cal_w`, the calibration histogram under the fitted scale.
- No screen tile's label is used to build a prompt.

**Arms.** All three share one image encoding per tile.

| arm | prompt per class |
|---|---|
| **T** | text only: the pipeline as published |
| **E1** | text **+ up to 3 positive box exemplars** of that class, from pass T of the same image |
| **E2** | E1 **+ the positive boxes of that class's most-confused partner, as NEGATIVE exemplars** |

**Seed rule. Label-free at inference; the thresholds come from calibration only.**

1. Pass T. Apply the deployed rule: argmax of `w·s`, then keep a pixel if its raw score ≥ `tau_C`.
2. For each class c, compute `s90_c` from `H_cal_w`: the lowest score bin at which pixels predicted c
   are at least **90% precise**, scored cumulatively from the top. A class that never reaches 90%
   precision gets no exemplars.
3. The seed mask is pixels predicted c with raw score ≥ `s90_c`. Take its 8-connected components
   and drop any below **0.1%** of the tile. Keep the **3 largest**.
4. Each kept component gives one box:
   - its bounding box, if that covers ≤ **5%** of the image;
   - otherwise, a square of **5%** of the image area centred on the component's most interior
     pixel (the maximum of its distance transform). That lets "stuff" classes get an exemplar
     rather than a box around half the tile.
5. E2 only. Class c's partner is the real class p ≠ c with the largest `H_cal_w` confusion
   `c→p + p→c`. Its boxes are c's negatives.

**Evaluation.** Each arm writes a cache in the project's format (`logits`, `gt`, stride 2). Then,
on the same five folds for every arm:

- τ and w are refit exactly as in `argmax_reorder.py` (same grid, objective `real`, fast τ fit);
- rungs A (published τ), B (per-class τ) and C (+ scale) are scored **exactly** on the held-out
  fold.

**All comparisons between arms are paired, fold by fold.**

## Gates, checked first

| gate | pass condition | if it fails |
|---|---|---|
| **G0** | arm T reproduces `model.predict`'s `seg_logits` on the first 5 tiles, max \|Δ\| ≤ 1e-3 | the reimplementation is wrong; stop |
| **G1** | E1 changes the score maps at all: mean \|E1 − T\| > 1e-4 on the tiles that received exemplars | ⭐ **a finding in itself**: SAM 3's semantic and presence outputs ignore box exemplars; the idea is closed |
| **G2** | at least 60% of tiles give ≥ 1 exemplar to `tree` or `grass` | the seed rule is too strict to test the idea; reported, not retuned |

## Predictions

| | prediction | branch |
|---|---|---|
| **S1** ⭐ | **C(E1) − C(T) ≥ +1.0 mIoU**, paired, mean − 2·sd > 0 and 5/5 folds. That is the gain **on top of both levers**. | fails → the closure below |
| **S2** | pair AUC (`tree` vs `grass`, all pixels of those two true classes, score ratio) rises by **≥ +0.03** under E1 | if S1 passes and S2 fails, the gain is not on the pair it was designed for; report where it is |
| **S3** | **E2 < E1** at rung C (negatives hurt, as in arXiv 2604.05433) | if E2 > E1, negatives help in this setting, contradicting the prior |
| **S4** | the gain is larger before the levers than after: A(E1) − A(T) > C(E1) − C(T). This is partial absorption, as with TTA. | if not, the exemplars and the levers are independent |
| **S5** | `tree`'s recall at rung C rises under E1 (`tree` is Potsdam's starved class, recall ~39% at A) | report the per-class table either way |

My honest prior on S1: about **40%**. The mechanism is sound, but two things could break it. SAM 3
was trained with exemplars on *objects*, and TTA's extra evidence was absorbed by lever 2.

## Closure

If S1 fails, self-exemplar prompting is **not a result on Potsdam**. Then:

- no retuning of the 90% seed rule, the box sizes, K or the area floor;
- no alternative seed definitions;
- no second dataset under this file.

**If S1 passes**, Vaihingen gets the same script and the same rule, **unchanged**, under a short
addendum written before it runs. Its starved class is `grass`, the mirror of Potsdam. Replication
there is what would make this a method.

## Cost

- Arm T is one text forward per class.
- E1 and E2 add at most 3 or 6 grounding forwards per class. The image encoding is shared, so these
  are cheaper than full passes.
- Estimate: under an hour of GPU for 300 tiles, and ~2 GB of cache at stride 2.
