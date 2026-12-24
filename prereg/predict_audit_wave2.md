# Pre-registration: audit wave 2 — two more 2026 methods under equal calibration

**Written 28 Oct 2026, before any cache for these methods exists.** This file is committed before the
first run; `git log` is the timestamp. It extends the absorption audit (`AUDIT_PROCSAM3_RESULTS.md`,
`AUDIT_CONINFER_RESULTS.md`, four pairs so far, no land-cover lead surviving) to methods released after
that audit was designed. Nothing below may be edited after a result is seen; corrections go in a dated
amendment at the end.

## 1. Why these two, and which were excluded

Searched 28 Oct 2026 for 2025–26 training-free remote-sensing OVSS methods with public code.

| method | code | used? | reason |
|---|---|---|---|
| **CPR-SAM3** (Chen et al., unpublished manuscript, repo `Libai247/CPR-SAM3`, commit `9ab2f54`, 27 Oct 2026) | ✅ inference + configs for Vaihingen, Potsdam, LoveDA, OpenEarthMap | ✅ | SAM 3 lineage, built on SegEarth-OV3 (pinned commit `87e5cc1`); claims +2.17 / +2.30 / +2.22 / +3.13 mIoU over it |
| **RSCLIP** (Wang et al., IEEE JSTARS 2026, repo `wangshanwen001/RSCLIP`, commit `4953fce`) | ✅ configs + vocabularies for LoveDA, Potsdam, Vaihingen, UDD5 | ✅ | CLIP lineage, built on SegEarth-OV; logged 38.02 / 47.4 / 28.91 |
| ReAttnCLIP (CVPR 2026) | ⛔ none found | ⛔ | |
| DR-Seg (arXiv 2604.02010) | ⛔ none found | ⛔ | |
| ReSeg-CLIP (BMVC-W 2025, `aemrhb/ReSeg-CLIP`) | ⚠️ code, no dataset configs or vocabularies | ⛔ | we would have to choose its vocabulary, which is the hidden choice this audit is about |
| CAFe-DINO / DINO Soars (CVPR-W 2026) | ✅ | ⛔ | fine-tuned on COCO-Stuff; not training-free |
| ProC-SAM3, ConInfer | | already audited | |

### Facts read from the code before any run (not results)

1. **RSCLIP's released `configs/base_config.py` sets `model_type='SegEarth'`.** Its segmentor file is
   SegEarth-OV's, byte for byte apart from the class name, and its method lives in a new
   `model_type == 'RSCLIP'` branch of `open_clip/transformer.py`. Run as shipped, the release evaluates
   SegEarth-OV. Its own log (`work_logs/results.txt`) says `MODEL: RSCLIP`, so we run
   `model.model_type=RSCLIP`.
2. **RSCLIP's prompts equal SegEarth-OV's on Potsdam and Vaihingen; on LoveDA one line differs**:
   `water` → `water,river` (an arity change, `WEEK3 §7b`).
3. **CPR-SAM3 emits labels, not scores** (`cpr_sam3/model.py` deletes `seg_logits`: *"The inherited
   logits score the baseline, not the reconciled output"*). Per-class τ and scale cannot be fitted on it.
4. **CPR-SAM3 fixes a different output family per dataset** (Vaihingen `direct_vote`, Potsdam
   `presence_vote`, LoveDA `schema_route`, OEM `direct_raw`). Its own docs say these *"come from the
   research visualization configs"* and are *"not a validated universal routing policy"*.
5. **CPR-SAM3's prototype bank is built from the evaluation images in its README** (*"a transductive
   setting"*, in its own words); which images produced the manuscript numbers is not recorded.
6. CPR-SAM3 needs DINOv3 **ViT-L/16 LVD-1689M**, not the SAT-493M checkpoint ConInfer uses.

## 2. Data, tiles and draws

The same tiles behind every recorded number: the SegEarth-OV-3 configs' val splits (LoveDA 1669,
Potsdam 2016, Vaihingen 398 + 344 train for calibration, OEM 384, UAVid 70 val + 200 train, DLRSD 2100).
Draws are those of `scripts/fair_eval.py`: calib 200, seeds 0, 1, 2, its split rule per dataset (LoveDA
`--group-block 100`, Potsdam `--group-re ^(\d+_\d+)_`, Vaihingen calibrated on train, UAVid on train
without augmented copies, DLRSD stratified by category). OEM (no fair-eval row yet): calib 200, scene-
disjoint by region, region = file stem without its trailing `_<n>`. Grid stride 2 (UAVid 4).
Scene unit for intervals: Potsdam source image, Vaihingen area `(area\d+)(?=_)`, LoveDA id // 100,
UAVid flight, DLRSD category, OEM region.

**Metric: land-cover mIoU** (catch-all excluded) on each draw's evaluation tiles, mean over the three
draws; full mIoU reported beside it. Paired differences carry a delete-one-scene jackknife t interval,
per draw, combined with the conservative mean-of-SEs rule of `eqcal compare`.

**"A lead survives"** = Δ ≥ +0.5 land cover **and** the 95% scene interval excludes 0.

## 3. RSCLIP against SegEarth-OV

Both through the unchanged fair-eval protocol (both expose scores): rungs A, B, C.
Arms: `RSCLIP` (its config, `model_type=RSCLIP`), and on LoveDA only `RSCLIP-ovvocab` (identical, with
SegEarth-OV's `cls_loveda.txt`), which separates the method from the one-word vocabulary change.
Primary datasets: LoveDA, Potsdam, Vaihingen (its shipped configs). Secondary: UAVid, DLRSD, with
SegEarth-OV's own configs and vocabularies (RSCLIP ships none for them).

Gates:
- **G0-R** RSCLIP rung A, all tiles, within ±1.0 of its log (38.02 / 47.4 / 28.91). Failing it, the arm is
  reported as "our run of their code" beside the log, as ConInfer's was.
- **G1** the cache wrapper's rule check: 0 px differ.
- **G3** identical tiles and ground truth to the recorded SegEarth-OV runs (`fair_compare` refuses
  otherwise).

Predictions:
- **R1 ⭐** RSCLIP − SegEarth-OV at rung C does not survive (Δ < +0.5 or interval spans 0) on ≥ 2 of the
  3 primary datasets.
- **R2** at rung A (published thresholds) |RSCLIP − SegEarth-OV| ≤ 1.5 on all 3 primary datasets.
- **R3** on LoveDA, at rung A, RSCLIP − RSCLIP-ovvocab ≥ +0.3: part of the LoveDA difference is the word.
- **R4** RSCLIP's lever-1 gain (B − A) is within ±1.0 of SegEarth-OV's on each primary dataset.

## 4. CPR-SAM3 against SegEarth-OV3

CPR-SAM3 is run with its own code and prompts, on our tiles, in a separate conda env (never `segov3`).
Per tile we store, at the grid stride, its eight `evidence_max_<route>` maps (the eight output families)
and its `official` map (SegEarth-OV3's own prediction inside CPR), plus ground truth.

Arms:
- **CPR-pub** its published family for the dataset, prototype bank from the evaluation images (README).
- **CPR-cal** its family chosen per draw on that draw's 200 calibration tiles (objective: land-cover mIoU),
  same bank. This is the one choice CPR exposes; the 200 labels buy that choice, and nothing else.
- **CPR-disj / CPR-trans** (transduction): evaluation scenes split into halves H1/H2 (sorted scene ids,
  alternating). Banks from ≤ 64 images of each half, sampled exactly as `build_prototypes.py` samples
  (sorted, uniform linspace). On H2 tiles: `trans` = bank(H2), `disj` = bank(H1); and the mirror on H1.
  Published family, all tiles, no labels.

Comparison rows (the baseline is the recorded SegEarth-OV3 fair-eval cache, re-scored by `eqcal`, which
reproduces it exactly, `results/eqcal/check.md`):
- vs SegEarth-OV3 **A** (published τ, no labels): does CPR's claimed lead reproduce on our tiles?
- vs SegEarth-OV3 **C** (both levers, the same 200 labels).

⚠️ **Equal labels, not equal levers.** The baseline spends its 200 labels on 2N parameters; CPR can spend
them only on its family. That asymmetry is a property of CPR's design (it emits labels), and it is
reported as such, not hidden.

Datasets: primary Vaihingen, Potsdam, LoveDA; secondary OpenEarthMap (384 tiles, underpowered, `WEEK3`).

Gates:
- **G0-C** CPR's `official` map scores within ±0.05 full mIoU of SegEarth-OV3 rung A on all tiles, and
  agrees on ≥ 99.5% of labelled grid pixels. (Their pinned SegEarth-OV3 must be ours.)
- **G1-C** CPR's final `pred_sem_seg` equals its stored family map on every pixel.
- **G2-C** CPR-pub full mIoU on all tiles against the manuscript (62.93 / 60.15 / 49.59 / 47.23): ±1.0 is
  "reproduced", otherwise reported beside it as our run.
- **G3-C** ground truth identical to the SegEarth-OV3 cache on every tile's grid (hash).

Predictions:
- **K0** CPR-pub − SegEarth-OV3 A ≥ +1.0 land cover on ≥ 2 of 3 primary datasets (the claimed lead
  reproduces at the published point).
- **K1 ⭐** CPR-cal − SegEarth-OV3 C does not survive on ≥ 2 of 3 primary datasets.
- **K2** CPR-pub − SegEarth-OV3 C does not survive on ≥ 2 of 3 primary datasets.
- **K3** CPR-cal − CPR-pub ≤ +0.3 on ≥ 2 of 3 (the published family is at least as good as what the
  calibration tiles choose). ⚠️ Holding is *consistent with* a family chosen on evaluation labels and
  does not show it.
- **K4** transduction: |CPR-trans − CPR-disj| < 0.5 land cover on ≥ 2 of 3 (the bank's source matters
  little when both halves come from one distribution).

## 5. The field-level statement this wave decides

Across the **6 primary pairs** (RSCLIP × 3, CPR-cal × 3):

- **H ⭐** at most 2 of 6 keep a surviving land-cover lead under equal calibration.

| outcome | what is written |
|---|---|
| H holds | "Of six recent methods across ten method–dataset pairs, none / k keep a resolved land-cover lead once the baseline gets the same 200 labels": absorption is the norm, not two anecdotes. |
| H fails, ≥ 3 of 6 survive | the audit narrows: equal calibration still matters for ranking, but these methods are real progress. Both are reported with their per-class tables; no reframing of the four earlier pairs. |
| a method's gate fails | its rows are reported as "our run of their code", and H is scored on the rest only if ≥ 4 pairs remain. |

Every number is reported in both metrics with its per-class table. No dataset, arm, threshold or family is
added after a result is seen.

## 6. Running it (workstation)

`scripts/run_audit_wave2.sh` (written next): RSCLIP through `run_fair_eval.sh` in the `coninfer` env;
CPR-SAM3 in its own env cloned from nothing we use; a one-tile timing smoke test first; then the scorer
`scripts/audit_wave2.py`, which writes `results/audit_wave2/` and the scorecard.

## 7. Amendments

### A1 (16 Nov 2026): CPR-SAM3 part re-started; its stop diagnosed; OpenEarthMap scope; arm E added

Written before any CPR-SAM3 prediction, map or score exists. Nothing in §1–§6 is changed.

**Status.** RSCLIP (§3) was scored 30–31 Oct (R1–R4 ✅, `results/audit_wave2/SCORECARD.md`). For CPR-SAM3 the
published-setting prototype banks were built on 31 Oct (64 evaluation images each, no annotation read), and the
three-tile smoke test then stopped on all three datasets with `ModuleNotFoundError: segearthov3_segmentor`
before any tile was predicted (`~/outputs/wave2/cpr_*_smoke.log`).

**Root cause: our code, not CPR's.** `scripts/cpr_cache.py` imported
`cpr_sam3.research.cross_expert_trajectory_consensus.segmentor` *before* calling `setup()`, and it is
`setup()` → `cpr_sam3.runtime.initialize()` that puts the pinned SegEarth-OV3 checkout on `sys.path`. CPR's
own `tools/eval.py` imports after `setup()`. Fix: the import moves below `setup()`; a `--check-imports` mode
(setup and imports, no model built, no GPU memory) joins the self-tests. No design change.

**Version.** CPR-SAM3's remote HEAD is now `906c511` (28 Oct); `git diff --stat 9ab2f54 906c511` is one line
of `README.md`. The pinned `9ab2f54` is run. SegEarth-OV3 stays at `87e5cc1`.

**Where and when.** Branch `fable/research` (worktree), outputs `~/outputs/wave2`, results
`results/audit_wave2/`. The runner (`scripts/run_cpr_audit.sh`) waits until the revision GPU queue and the
T10 re-open have both ended (one GPU job at a time). Smoke test: 10 tiles per dataset. From its s/tile the
runner estimates the whole part (every CPR pass below); **if the estimate exceeds 24 GPU-hours, or the
projected cache size exceeds the free disk minus 5 GB, it stops and the user is asked** (CLAUDE.md).

**OpenEarthMap (secondary, §4).** No SegEarth-OV3 cache of OEM with full score stacks exists
(`~/outputs/oem_tau0.1/cache` holds the top-1 and top-2 scores only), so rung C cannot be computed there.
OEM gets: G0-C against rung A recomputed from that cache (top-1 class, below τ = 0.1 to the catch-all;
checked to equal the cache's own final map on every labelled pixel, else OEM stops), G2-C (manuscript
47.23), G3-C, and under the §2 OEM split (calib 200, region = stem without its trailing `_<n>`, seeds 0–2):
CPR-pub − A, CPR-cal − A, CPR-cal − CPR-pub, and transduction. OEM enters none of K0–K4 or H (as written:
primary datasets only). Its rows are descriptive.

**Arm E (new): CPR-SAM3 against the equal-label analysis on the same tiles.** On Stage B's evaluation tiles
(300 per draw, draws 0–2; Vaihingen, Potsdam, LoveDA), CPR-pub (zero target labels; its bank from evaluation
images, as published) is compared with the published SegEarth-OV3 (P_A) and with the fused model of the
equal-label analysis (Stage C `FS`: published SAM 3 fused with a SegFormer-B2 trained on n labelled tiles)
at every budget of the label curve present when scoring runs (5, 25, 200 from Stage C; 10, 15, 50, 100
from the revision queue's part G1). Land-cover mIoU; intervals are the equal-label paper's own
(draw-paired scene bootstrap, draws averaged: `revision_cpu.boot_terms`).

- **Gate G-E.** On every tile, CPR's labelled-pixel count equals the Stage B confusion's (same pixels), and
  |land(CPR `official`) − land(P_A)| ≤ 0.10 on every draw. Failing it, E is not scored until its cause is found.
- Records that set the bars (land cover, mean of three draws, these tiles): FS(25) − P_A = Vaihingen +6.38,
  Potsdam +10.56, LoveDA +4.73; FS(5) − P_A = +2.87, +4.77, −3.19. CPR-SAM3's manuscript claims +2.17 /
  +2.30 / +2.22 *full* mIoU over SegEarth-OV3 (other tiles, other metric).
- **E1 ⭐** FS(25) − CPR-pub > 0 with the interval above 0 on ≥ 2 of 3.
- **E2** FS(5) − CPR-pub > 0 with the interval above 0 on ≥ 2 of 3 (expected on Potsdam and Vaihingen, not
  LoveDA).
- **E3 (descriptive)** the price of CPR-SAM3 in labelled tiles: per dataset, the smallest budget n at which
  FS(n) − CPR-pub has its interval above 0; and CPR-pub − P_A on these tiles.

| outcome | what is written |
|---|---|
| E1 holds | a released zero-label method on the same frozen SAM 3 stays below the fused model at 25 labelled tiles; its price in labelled tiles is reported (E3) |
| E1 fails | CPR-SAM3 matches or beats 25 labelled tiles on that dataset; the equal-label paper reports it beside its own arms with the per-class table and restates its claims against it |
| G0-C, G-E or G1-C fails | the cause is found first (CLAUDE.md §1); until then CPR rows are "our run of their code" and are not scored against the record |

Every failure of a gate or prediction gets a root cause (our code vs their code vs data) before it is closed.

## Amendment A2 — CPR smoke stop of 20 Nov 2026 (before any CPR score)

**What stopped.** `scripts/run_cpr_audit.sh` reached the 10-tile smoke test (20 Nov 09:30) and it failed on 4 of 4
datasets with `RuntimeError: Deterministic behavior was enabled ... uses CuBLAS` in SAM 3's text encoder
(`text_encoder_ve.py`, `pooled @ self.text_projection`). No CPR map was cached; banks were built.

**Cause: environment version, carried by our wrapper.** CPR's `tools/eval.py` (and our wrapper, which copies it) sets
`cfg.randomness = dict(seed=0, deterministic=True)`, so mmengine calls `torch.use_deterministic_algorithms(True)`.
The authors ran torch 2.10+cu128; our `cprsam3` env has torch 2.4.1+cu121, where cuBLAS then needs
`CUBLAS_WORKSPACE_CONFIG`, and mmseg's `IoUMetric` (`torch.histc` on CUDA) has no deterministic kernel. Our
`--check-imports` ran no GPU forward, so it could not catch this; the smoke test did, as designed.

**Change (wrapper only; no method, family, bank or gate changes).** `scripts/cpr_cache.py` sets
`CUBLAS_WORKSPACE_CONFIG=:4096:8` before torch starts (cuBLAS deterministic, which CPR's setting asks for) and, after
the runner is built, `torch.use_deterministic_algorithms(True, warn_only=True)`. Check on GPU (Vaihingen, 2 tiles):
the only op that warns is `_histc_cuda` in the metric (3 calls per tile; integer pixel counts, exact in any order);
no model op warns; G1-C 0 of 466,974 labelled px differ; 4.94 s/tile, peak 5.3 GB. The runner is relaunched
unchanged; its smoke test and the 24 GPU-hour budget stop apply as before.
