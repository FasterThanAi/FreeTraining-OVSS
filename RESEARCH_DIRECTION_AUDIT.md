# Next contribution: evidence or calibration? A controlled audit of SAM 3 methods for open-vocabulary remote-sensing segmentation

**3 Oct 2026. A proposal: nothing here has been run.**

The question was where a strong, field-level contribution remains, inside or outside SAM 3. The search covered the 2026 literature. Sources are listed at the end.

## 1. What the field looks like now (2026)

Methods that run SAM 3 on remote-sensing open-vocabulary segmentation, with each one's published numbers:

| method | supervision it actually uses | LoveDA | Potsdam | gain claimed over |
|---|---|---|---|---|
| SegEarth-OV3 (our baseline) | per-dataset τ, hand-written vocabulary | 47.4 | 57.8 | — |
| **ProC-SAM3** (2606.21863) | prompt pool built by an MLLM (Qwen3-VL-8B), per-dataset config | **46.1** | **58.8** | avg +3.9 over "best training-free" |
| **ConceptBank** (2602.06333) | **support masks: either ground truth or pseudo-masks** | +13.8 | — | **vanilla SAM 3** (avg 39.1), *not* SegEarth-OV3 |
| CoCo-SAM3 (2604.19648) | label-free inter-class calibration, synonym fusion | ? | ? | 8 benchmarks |
| ActiveSAM (2606.16996) | presence preview, class pruning | — | — | +1.4 |
| TMPA (CVPR 2026) | LLM descriptions + entropy test-time adaptation | — | — | CLIP methods |
| **ours** | ~200 labelled tiles, 2N numbers | **+2.32** | **+6.22** | SegEarth-OV3, 5-fold, verified with `eval.py` |

Observations from the literature:

- **The baselines are not the same.** ConceptBank's +13 is measured against vanilla SAM 3. ProC-SAM3's headline is measured against "the best training-free method". On the two datasets ProC-SAM3 shares with SegEarth-OV3 under its published configuration, it gives **−1.3 and +1.0**.
- **The supervision is not disclosed on a common scale.** ConceptBank's best mode uses ground-truth support masks. ProC-SAM3 still tunes a per-dataset configuration. SegEarth-OV's own paper says *"slight class rename tricks are used for all methods"*.
- **Every one of these methods changes the words or the decision rule.** Our project has measured that these two levers can stand in for each other:
  - one word versus a fitted scale on UAVid: 63.55 against 63.62;
  - fitted words versus the fitted scale on LoveDA: 49.02 against 49.03;
  - test-time augmentation is absorbed by the scale.
- **Nobody has decomposed a method's gain** into: vocabulary, threshold, catch-all repair, and genuine land-cover improvement. We have every instrument needed to do that:
  - catch-all-excluded mIoU;
  - per-class oracle bounds;
  - word caches;
  - pixel accuracy;
  - the threshold law;
  - verified `eval.py` chains on six caches.

## 2. The proposed contribution

> **Under one protocol, on the same tiles, with the supervision budget disclosed: how much of each 2026 SAM 3 method's gain is new evidence, and how much is calibration in disguise?**

The test that makes this a contribution rather than a leaderboard is **absorption**. Re-measure each method's gain after both methods (baseline and challenger) receive the same ~200-tile calibration (our two levers).

- **A method that adds evidence keeps its gain after calibration.** Example: TTA survives the per-class threshold.
- **A method that only re-shapes the decision loses it.** Example: TTA is absorbed by the per-class scale.

We have already observed this distinction three times. Here it becomes a measurement that can be applied to anyone's method.

**What a reader gets, whichever way the results fall:**

| result | what the paper says |
|---|---|
| the gains are absorbed | the 2026 improvements are mostly calibration, and the supervision behind them is undisclosed. That is a benchmark-integrity finding, and it comes with a protocol to fix it |
| the gains survive | which methods add real evidence, quantified, plus a cheap calibration layer that composes with them |
| mixed | a taxonomy (evidence vs decision), with every method placed on it by measurement |

**Why it is strong:**
- It is field-level: it changes how people report results.
- It is falsifiable and pre-registerable.
- It cannot be scooped by a better model, because it measures methods rather than competing with them.
- It reuses everything we have built.

**Why it is ours:** nobody else holds a verified instrument chain like ours across six datasets.

## 3. The prediction to commit before any run

- **Prompt-side methods (ProC-SAM3, CoCo-SAM3 synonym fusion):** most of their gain over SegEarth-OV3 is absorbed once both receive lever 2. This follows from the measured words-for-scale substitution.
- **Methods that add evidence** (more views, a second feature source) keep their gain after lever 1, and keep part of it after lever 2.
- **ConceptBank in ground-truth mode** is a few-shot method. It must be compared at an equal label budget, against our levers plus our prototype head (`PROTO_HEAD_RESULTS.md`), not against a zero-label baseline.

## 4. Gates, in order. Each one stops the line if it fails

1. **Reproduce first.** ProC-SAM3 LoveDA **46.1** and Potsdam **58.8**, within 0.5, on our tiles.
   - Use a **separate conda env, cloned from `segov3`, never `segov3` itself.**
   - ⚠️ Their issue #3 reports missing prompt-pool files for OEM and Potsdam.
2. **Observation-only cache.** Wrap their `predict()` the way `coninfer_cache.py` did. The instrumented mIoU must equal the uninstrumented mIoU.
3. **Ceiling check (CPU, before any claim).** Compute the method's gain over SegEarth-OV3 on identical held-out tiles, in both metrics. If |gain| < 0.5 on both datasets, there is nothing to decompose, and that becomes the finding.
4. Run the absorption arms using the existing `argmax_reorder.py` and `tau_cv.py`.

⛔ **ConceptBank requires torch 2.9 and mmcv built from source.** Both are impossible on this machine (see `WEEK1_RESULTS.md` §2). It is included only if its pre-built concept banks run under torch 2.4. Otherwise it is cited, with the supervision issue stated.
⚠️ CoCo-SAM3: no public code was found.

## 5. Cost

| step | cost |
|---|---|
| clone the env and the repository, check the assets | half a day |
| reproduction gate | one GPU pass per dataset (LoveDA ~25–40 min) |
| cache | one more pass per dataset |
| absorption arms | CPU only, existing scripts |

That is about 1–2 weeks to a result on LoveDA, Potsdam and Vaihingen, well inside the 1 Jan freeze.

## Sources

- SegEarth-OV3 2512.08730
- ProC-SAM3 2606.21863 · github.com/YanghuiSong/ProC-SAM3
- ConceptBank 2602.06333 · github.com/PGSmall/ConceptBank
- CoCo-SAM3 2604.19648
- ActiveSAM 2606.16996
- TMPA (CVPR 2026)
- OVRSISBench 2604.15652
- OVEarth-Bench 2607.27278
- SatOV 2609.22834
- DINO Soars 2605.03175
- Promptable Concept Segmentation from Above 2607.09583

## 6. First look at the ProC-SAM3 repository (3 Oct)

- ✅ **Prompt pools ship for all 8 datasets**, including Potsdam and OEM.
- ⚠️ **The file name does not match the config.**
  - `cfg_loveda.py` loads `cfg_loveda_pgrf_max_expanded_prompt_pool_hybrid_strict.pkl`.
  - The repository ships `cfg_loveda_expanded_prompt_pool_hybrid_strict.pkl`.
  - The same mismatch exists for Potsdam.
  - Whether the shipped pool is the one behind the published 46.1 is **unknown**. The reproduction gate will tell us.
- ⭐ **ProC-SAM3 runs LoveDA at a different operating point** from SegEarth-OV3:
  - `prob_thd` **0.1** (SegEarth-OV3 uses 0.5);
  - `confidence_threshold` (SAM 3's decoder threshold) **0.4** (SegEarth-OV3 uses 0.5).
  - SegEarth-OV3 at τ = 0.1 scores **41.83** (WEEK1 §7.2). So ProC-SAM3's 46.1 is +4.3 over SegEarth-OV3 *at the same τ*, and −1.3 at each method's own τ.
  - This is the "hidden operating point" the audit exists to separate. It belongs in the decomposition, not in a headline.
- `data_root` is an absolute path on the authors' machine (`/data/public/...`) and must be overridden.
