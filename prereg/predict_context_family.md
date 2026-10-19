# Pre-registration: is the context gain a property of the protocol across four pipelines?

**Committed 19 Oct 2026, BEFORE any ConInfer or ProC-SAM3 frame of this experiment was run.** Code
`scripts/context_spill.py` (`--backend procsam3`, `--ref-cache`, `family`), runner
`scripts/run_spill_family.sh`, synthetic gate `scripts/test_context_spill.py`.

## 0. Why

`prereg/predict_spillover_clip.md` found the context gain generic across two pipelines (SAM 3 +4.49,
SegEarth-OV +4.53 real-class mIoU, tile alone → real window) and the spillover hazard specific to SAM 3.
Two pipelines is thin for a protocol claim. This adds the two 2026 challengers this project already
reproduces, on the same 154 Potsdam tiles and the same surrounds:

| pipeline | backbone | frame-level component | already measured here |
|---|---|---|---|
| SAM 3 (SegEarth-OV3) | SAM 3 | presence gate + global attention | ✅ |
| SegEarth-OV | CLIP ViT-B/16 | none (224 windows, [CLS] bias subtraction) | ✅ |
| **ConInfer** | CLIP + DINOv3 | **a GMM fitted over the whole input** | new |
| **ProC-SAM3** | SAM 3 | presence gate + global attention | new |

Each new pipeline runs from its own clone and environment with its published Potsdam config
(ProC-SAM3 with its shipped prompt pool frozen, as in `AUDIT_PROCSAM3_RESULTS.md`).

## 1. Design (fixed)

- **Tiles, surrounds and arms:** identical to the CLIP contrast. Every 2nd tile of the Potsdam pilot
  sample (154 tiles, 14 source images); the pilot's own surrounds; arms `spill` (flat `f`, and `H<k>`/`L<k>`
  for 5 classes), `a` (tile alone), `c` (real 1024 window). Labels from the same files (`dirs`).
- **Statistics:** context gain `c − a` and content gain `c − f`, real-class mIoU; spillover S_k as in the
  pilot; delete-one-source-image jackknife t intervals.
- **G0, new: is it the same model?** Arm `a` is the published protocol, so it must reproduce each pipeline's
  recorded Potsdam cache on the same tiles: pooled real-class mIoU within **0.5** of the cache's thresholded
  prediction on those tiles. The runner's smoke step also reports pixel agreement on 3 tiles. ConInfer's
  per-scene GMM is randomly initialised, so pixel agreement is reported, not gated, except as an
  **operational stop**: below 80% agreement on any of the 3 tiles the runner stops before the long runs,
  because that means a wrong config or model, not noise. This stop decides nothing that is scored.
  Reference caches: SAM 3 `~/outputs/potsdam_full/cache`, ConInfer `~/outputs/coninfer_potsdam_full/cache`,
  ProC-SAM3 `~/outputs/procsam3_potsdam/cache`. SegEarth-OV has no stored prediction cache (its fair-eval
  caches are histogram-only), so its G0 is not scored; it was already scored under its own pre-registration.

## 2. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| G | each pipeline's own decision rule reproduces its prediction | ≤ 1e-4 px | high |
| G3 | identical labels across pipelines | 0 tiles differ | high |
| G0 | arm `a` reproduces each new pipeline's recorded cache | \|Δ real-class mIoU\| ≤ 0.5 | high |
| ⭐ **F1** | the context gain is positive in **all four** pipelines | `c − a` > 0 with jackknife CI > 0, each pipeline | moderate |
| **F2** | and of similar size | max − min of the four `c − a` ≤ 3.0 | low–moderate |
| **F3** | ProC-SAM3 spills like SAM 3 | grass AND building S_k ≥ +0.25 pp with CI > 0 | moderate |
| **F4** | ConInfer spills grass (its GMM is fitted over the whole frame) | grass S_k ≥ +0.25 pp with CI > 0 | low |

F2's reasoning: the two measured pipelines differ by 0.04, but ConInfer already models context inside the
tile, so it may gain less from outside it.

## 3. Branches

| outcome | reading |
|---|---|
| any gate ⛔ | the failing pipeline is not read |
| **F1 ✅** | the protocol claim holds across four pipelines and two backbone families: tile-isolated evaluation understates all of them |
| F1 ✅ F2 ⛔ | it understates all of them, by pipeline-dependent amounts; report the spread |
| F1 ⛔ | the claim narrows to the pipelines where it holds, named |
| **F3 ✅** | the hazard replicates in a second SAM 3 pipeline: it belongs to the frame-level concept segmenter, not to SegEarth-OV3's implementation |
| F3 ⛔ | the hazard is SegEarth-OV3-specific; say so |
| F4 ✅ | a non-SAM frame-level component (a per-scene GMM) also spills: the hazard tracks frame-level evidence, not the presence gate |
| F4 ⛔ | consistent with "local evidence does not spill"; not evidence on its own |

⛔ **Not allowed after seeing data:** changing a pipeline's config, the tiles, arms, surrounds or bars;
dropping a pipeline to rescue F1/F2; adding a fifth pipeline to rescue a branch.

## 4. Cost and command

ConInfer 154 tiles × 13 frames (DINOv3 ViT-L + CLIP); ProC-SAM3 154 × 13 at ~6× SAM 3's cost. Expect
**4–8 h** in total; both runs are resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_spill_family.sh > ~/logs/spill_family.log 2>&1 &
bash scripts/spill_status.sh family
```

## Amendment A1 — 19 Oct 2026, before any experiment frame of ConInfer or ProC-SAM3 was scored

**What was found.** The runner's same-model stop (§1) fired on ConInfer: run alone, tile
`2_13_1024_1536_1536_2048` agreed with the recorded cache on 76.33% of pixels. `scripts/coninfer_determinism.py`
(`7521b84`) separated the explanations on 3 tiles:

| | 2_13_1024_1536 | 4_13_4608_0 | 5_15_2560_0 | mean |
|---|---|---|---|---|
| unseeded repeat | 100.00% | 100.00% | 100.00% | 100.00% |
| seeded repeat | 100.00% | 100.00% | 100.00% | 100.00% |
| tile alone vs cache | 76.33% | 78.96% | 80.91% | 78.74% |
| ⭐ tile in its recorded batch of 8 vs cache | **99.99%** | **97.18%** | **99.98%** | **99.05%** |

ConInfer is deterministic, and **its prediction for a tile depends on which other tiles share its batch**
(its GMM, `gmm_fitting` at `ConInfer_segmentor.py:263`, is fitted over the batch). The cache was made by
the runner's test loop in batches of 8 in sorted file order. So G0 as written (arm `a` vs that cache) fails for
the correct model and config, and cannot test what it was written to test. ProC-SAM3 is not affected: alone it
agrees with its cache on 100.00 / 99.93 / 100.00%.

**What changes.**
1. Every arm of every pipeline stays one frame per forward pass, as already for SAM 3 and SegEarth-OV. For
   ConInfer, arm `a` is therefore the tile genuinely alone, which is the tile-isolated protocol F1 is about.
2. **New arm `ab`, ConInfer only:** the tile inside the batch its cache was made with (8 tiles, sorted order).
   **ConInfer's G0 is read on `ab` vs the cache**, same bar (|Δ real-class mIoU| ≤ 0.5). The runner's smoke stop
   also uses `ab` for ConInfer and only reports the alone agreement. ProC-SAM3's G0 is unchanged.
3. **Descriptive, not scored:** ConInfer's batch effect `ab − a`, real-class mIoU, jackknife interval. It is not
   read as context: batch-mates in sorted order are mostly tiles of the same source image, but they are not the
   window, and the batch size is a dataloader setting, not a design choice of the method.

**What does not change:** tiles, surrounds, arms `f`/`H`/`L`/`a`/`c`, every statistic and bar, F1–F4 and the
branch table. No outcome had been seen.

⚠️ **A reproducibility consequence for work outside this experiment, recorded here first.** Every ConInfer
number in this project was made at batch 8 (`CONINFER_RESULTS.md`: "8 instead of 50, for one 16 GB card"), so
those comparisons are internally consistent but describe ConInfer at batch 8 in sorted order. Their published
numbers would then be at batch 50, which is an **untested** candidate for the −2.34 LoveDA / −12.05 OEM
reproduction gap.

## Outcome — scored 19 Oct 2026 (results `results/spill/potsdam_family.{md,json}`)

| | | |
|---|---|---|
| G / G3 / G0 | 0 px all four · 0 tiles · ProC-SAM3 Δ −0.04, ConInfer (on `ab`) Δ +0.04 | ✅ |
| F1 | +4.49 / +4.53 / +5.31 / +2.75, every CI > 0 | ✅ |
| F2 | spread 2.56 | ✅ |
| F3 | ProC-SAM3 grass +8.45, building +4.21 | ✅ |
| F4 | ConInfer grass −7.01 [−9.85, −4.16] | ⛔ |

⚠️ **The F4 ⛔ branch ("consistent with local evidence not spilling") does not fit what happened**: ConInfer's
S_k is significantly **negative** for all five classes (a contrast effect). The table above is scored as written;
the reading is recorded as unanticipated and post hoc in `SPILLOVER_RESULTS.md` §8.
