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

(none)
