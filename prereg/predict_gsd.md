# Pre-registration: does ground sampling distance decide which training-free pipeline wins?

**Committed 25 Oct 2026, BEFORE any degraded tile was run through any pipeline.** Code `scripts/gsd.py`
(`make`, `export`, `check-g0`, `score`), runner `scripts/run_gsd.sh`, synthetic gate `scripts/test_gsd.py`
(`GSD-SYNTH PASS`: identity at k = 1, a declining gap scored ✅, a flat one ⛔, G0 and G-t catch changed inputs).

## 0. Why

SAM 3 (SegEarth-OV3) beats the CLIP lineage by 10 to 39 land-cover mIoU on every aerial benchmark in this
project (5 to 30 cm GSD; `prereg/predict_realistic_eval.md`, rung A: LoveDA 47.68 vs SegEarth-OV 38.17,
Potsdam 65.98 vs 53.38, Vaihingen 71.62 vs 32.51). Yet SegEarth-OV3's own table has it **losing** to
SegEarth-OV on GID, 4 m satellite imagery (42.2 vs 46.3, `BASELINE_NUMBERS.md`), the only such reversal, and
nobody has explained it. GID ships no vocabulary file, so we cannot run it. The crop experiments point at
scale: context helped SAM 3 where it moved the tile toward native resolution and not where it pushed it
below native (`SPILLOVER_RESULTS.md` §12). Benchmarks fix one GSD each, so across datasets GSD is
confounded with region, sensor and labels. This experiment changes GSD alone, on the same scenes.

## 1. Design (fixed)

- **Degradation.** Each tile is reduced by an integer factor k with area averaging (`cv2.INTER_AREA`) and
  brought back to its own size with bilinear interpolation (`cv2.INTER_LINEAR`), written as a new file with
  the same name. The pixel grid, file names and ground truth are unchanged; only information content falls.
  k = 1 links the original files (no re-encoding). Every pipeline resizes its input internally anyway
  (SAM 3 to 1008, the CLIP pipelines to 448), so the native-size file is what each pipeline already accepts.
  - ⚠️ This simulates a coarser sensor by resampling; real sensors also differ in MTF, noise and spectral
    response. Stated as a limit, not corrected for.
- **Levels and effective GSD.** LoveDA k = 1, 2, 4, 8, 16 (0.3 → 0.6, 1.2, 2.4, **4.8 m**: GID's regime);
  Potsdam k = 1, 2, 4, 8 (5 → 10, 20, 40 cm); Vaihingen k = 1, 2, 4 (9 → 18, 36 cm).
- **Tiles.** Stage 1: every 2nd tile of LoveDA val (835 of 1,669) and of Potsdam val (1,008 of 2,016), in
  sorted order, the same tiles at every level and for every pipeline. Stage 2: all 398 Vaihingen val tiles,
  with the 344 train tiles degraded identically for calibration.
- **Pipelines.** SegEarth-OV3 (SAM 3), SegEarth-OV (CLIP + SimFeatUp, the audit's implementation and its
  pure-torch AdaptiveConv) and ConInfer (CLIP + DINOv3, batch 8 as every recorded ConInfer number), each with
  its published configuration, vocabulary and threshold. ⚠️ ConInfer is batch-transductive, and thinning
  changes its batch-mates relative to the recorded runs; it is the same at every level here.
  ⛔ ProC-SAM3 is not run (about 6× SAM 3's inference cost).
- **Scoring.** Native ground truth at every level, on the fair-eval grid (every 2nd pixel). Land cover =
  real-class mIoU (catch-all excluded); full mIoU beside it.
  - **Rung A** (each pipeline at its published threshold): all subset tiles; intervals by a delete-one-scene
    jackknife with a t interval (scenes: LoveDA id blocks of 100, Potsdam source images, Vaihingen areas).
  - **Rungs B and C** (per-class τ; + per-class scale, fitted on 200 tiles): `fair_eval.py` unchanged,
    3 draws, split seeds 0–2, LoveDA `--group-block 100`, Potsdam `--group-re ^(\d+_\d+)_`, Vaihingen
    calibrated on its train split.
- **The gap.** gap(k) = SAM 3 land-cover mIoU − SegEarth-OV land-cover mIoU at the same k.

## 2. Gates (any ⛔ → no prediction is read)

| | gate | bar |
|---|---|---|
| G-synth | `test_gsd.py` | GSD-SYNTH PASS |
| G0 | SAM 3 at k = 1 against its recorded cache (`loveda_full_all`, `potsdam_full`, `vaihingen_full`) on the same tiles, full mIoU | ± 0.10; checked before any coarse level runs |
| G-t | identical tiles, ground-truth hashes and classes at every level and pipeline | exact |
| G-cache | each cache's mIoU equals the pipeline's own evaluator mIoU (`fair_eval.py --expect`) | ± 0.15 |
| G-rule | the CLIP caches' rule check (`coninfer_cache.py`) | ≤ 1e-4 of pixels |

SegEarth-OV at k = 1 is compared with its recorded cache where one is on disk; reported, not a gate.

## 3. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **G1** | SAM 3's lead over SegEarth-OV shrinks with GSD, on LoveDA **and** Potsdam | rung A: each coarsening step raises the gap by at most +0.5, gap(native) − gap(coarsest) ≥ 3.0, and the jackknife 95% CI of that change lies below 0 | moderate |
| ⭐ **G2** | at 4.8 m on LoveDA the lead is gone | rung A gap(k = 16) ≤ 0 (point estimate) | **low** |
| G3 | the shrinkage holds under equal calibration | rung C (mean of 3 draws): gap(native) − gap(coarsest) ≥ 2.0, on LoveDA and Potsdam | moderate |
| G4 | per-class thresholds still pay for SAM 3 at every GSD | B − A (land cover, mean of draws) > 0 at every level, LoveDA and Potsdam | moderate–high |
| G1v | Vaihingen replicates the direction | rung A gap(4) − gap(1) with jackknife CI below 0 | moderate |

Reasoning, stated now. SAM 3 is a high-resolution concept segmenter (1008² input, 288² semantic head) whose
advantage is boundary and small-object quality; coarsening removes exactly that, while CLIP's 448 input
with 224 windows already sees little detail. GID's reversal suggests the crossing lies near 4 m. G2 is low
confidence because GID differs from LoveDA in sensor, region and vocabulary too.

Descriptive, not predictions: ConInfer's gap to SAM 3 and to SegEarth-OV per level; per-class IoU per level;
full mIoU; lever-2 gain C − B per level; the GSD at which the gap crosses 0, by linear interpolation, if it
does.

## 4. Branches (`gsd.py score` prints the one that applies)

| outcome | reading |
|---|---|
| any gate ⛔ | not read; fix and re-run with the bars unchanged |
| G1 ✅ on both, G2 ✅ | which backbone family leads is set by GSD; at satellite GSD the CLIP pipeline matches or passes SAM 3 on the same scenes (GID's reversal reproduced under control) |
| G1 ✅ on both, G2 ⛔ | SAM 3's lead shrinks with GSD but survives at 4.8 m; GID's reversal is not explained by resolution alone |
| G1 ✅ on one dataset | report per dataset; no general GSD claim |
| G1 ⛔ on both | SAM 3's lead does not depend on GSD; the scale reading of the crop result is bounded, and GID's reversal is not resolution |
| G3 ⛔ with G1 ✅ | the shrinkage is a threshold effect at the published operating point, absorbed by equal calibration; say so beside G1 |

⛔ **Not allowed after seeing data:** changing the factors, the degradation, the tiles, the thinning, the
pipelines, the scene units or the bars; adding a level; promoting a descriptive quantity to a finding.
An operational fault (a crash, a wrong path) may be fixed by a dated amendment committed before any frame of
the affected run is read.

**Changes from the plan described in chat before this commit (none of it run):** scoring against downsampled
ground truth is dropped (native ground truth only, so every level scores the same pixels); ProC-SAM3 is
dropped for cost; the scale × area factorial on Potsdam is deferred to its own pre-registration.

**Amendment A1 (25 Oct, operational fault, before any frame was read).** The first launch stopped at
LoveDA k = 1 before SAM 3 ran: `measure_discard_rate.py` refuses an image directory outside the config's
`data_root` (its guard against running one dataset's vocabulary on another's imagery), and the degraded
tiles live under `~/outputs/gsd/`. Fix: a `--derived-manifest` flag that accepts such a directory only if
the `gsd.py make` manifest beside it records source dirs under that `data_root` and names these exact
`img/` and `ann/` dirs; the runner passes it. No design choice, tile, level or bar changes.

## 5. Cost and command

About 10,400 tile-runs per pipeline (LoveDA 835 × 5, Potsdam 1,008 × 4, Vaihingen 742 × 3). At the recorded
speeds (SegEarth-OV ≈ 4 s/tile with the pure-torch AdaptiveConv, SAM 3 ≈ 0.85 s, ConInfer well under 1 s)
that is ≈ 12 h SegEarth-OV + 2.5 h SAM 3 + ≈ 1 h ConInfer, plus `fair_eval.py` fits on CPU: **≈ 16–20 h**,
resumable. Caches are deleted after each JSON; degraded images after each level.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_gsd.sh > ~/logs/gsd.log 2>&1 &
tail -f ~/logs/gsd.log
# stage 1 only:  DATASETS=loveda,potsdam nohup bash scripts/run_gsd.sh > ~/logs/gsd.log 2>&1 &
```

## 6. Outcome — scored 27 Oct (`results/gsd/gsd.md`)

**Amendment A2 (27 Oct, made AFTER the run was scored, stated as such).** The first scoring printed G-t ⛔ on
Potsdam and Vaihingen ("classes differ"). Cause: SAM 3's cache records its prompt words (`road`, `grass`) and the
CLIP caches the dataset's names (`impervious_surface`, `low_vegetation`) for the same six labels in the same
order. Tiles, ground-truth hashes, class count and catch-all index are identical at every level and pipeline
(checked file by file). G-t now compares class count and catch-all index; the ground-truth hash pins the labels.
No number changed, no bar moved. ⚠️ The LoveDA scorecard and every per-pipeline line in the run log were seen
before this fix, so the fix is a scorer correction made with outcomes known.

**Gates.** G-synth ✅; G0 ✅ on all three (LoveDA 47.14 vs 47.14, Potsdam 57.99 vs 57.99, Vaihingen 60.75 vs
60.75); G-t ✅ (after A2); G-cache ✅ in all 36 runs (largest gap 0.01); G-rule ✅.

| | prediction | measured | |
|---|---|---|---|
| ⭐ G1 | lead shrinks with GSD, LoveDA **and** Potsdam | LoveDA gap A **+9.33 → +2.81**, change −6.52 [−7.89, −5.15]; ⛔ Potsdam **+12.37 → +22.20**, change **+9.83** [+7.34, +12.31] | ⛔ (one dataset) |
| ⭐ G2 | lead gone at 4.8 m on LoveDA | +2.81 [+1.19, +4.43] | ⛔ |
| G3 | shrinkage holds under equal calibration | LoveDA gap C **+5.78 → +5.96** (flat); Potsdam +13.90 → +21.47 | ⛔ |
| G4 | SAM 3 lever 1 > 0 at every GSD | LoveDA +1.28 … +6.15; Potsdam +0.56 … +2.75 | ✅ |
| G1v | Vaihingen gap falls, CI < 0 | +39.20 → +38.79, change −0.41 [−2.75, +1.93] | ⛔ |

**Branches that apply.** "G1 ✅ on one dataset → report per dataset; no general GSD claim", and on LoveDA
"G3 ⛔ with G1 ✅ → the shrinkage is a threshold effect at the published operating point, absorbed by equal
calibration". With G2 ⛔: **GID's reversal is not explained by resolution alone.**

**What the data support.**
1. ⛔ **Coarser GSD does not erode SAM 3's lead over the CLIP pipelines once both are calibrated on the same 200
   tiles**: flat on LoveDA (+5.78 → +5.96 from 0.3 to 4.8 m), growing on Potsdam (+13.90 → +21.47) and Vaihingen
   (+28.95 → +33.95). At 4.8 m on LoveDA scenes, calibrated SAM 3 still leads by ~6.
2. ⭐ **LoveDA's apparent shrinkage at the published thresholds (−6.52, CI < 0) is the threshold, not the
   backbone.** A comparison at published operating points across resolutions confounds GSD with how mis-set each
   pipeline's threshold becomes.
3. Descriptive, post hoc, NOT a prediction: SAM 3's lever-1 gain (B − A) grows with GSD on all three datasets
   (LoveDA +1.28 → +6.15, Potsdam +0.56 → +2.75, Vaihingen +2.16 → +5.13), while SegEarth-OV's is flat or falls
   (LoveDA +4.37 → +4.07, Potsdam +2.57 → +1.49, Vaihingen +6.35 → +3.96). SAM 3's published τ goes off-level as
   the imagery coarsens, consistent with the threshold law's "a threshold is a per-class calibration of a score
   distribution". ConInfer degrades fastest everywhere (LoveDA 38.72 → 15.58 at rung A). ⚠️ Simulated resampling,
   one CLIP baseline for the gap, 835 / 1008 / 398 tiles.

## 7. Prior art check (25 Oct, after the commit; changes no design choice)

⚠️ **Search-snippet level only.** arxiv.org, alphaxiv, Hugging Face and Semantic Scholar are blocked from the
working container, so no full text was read. Re-check the closest items below against their PDFs before writing.

| work | what it does with resolution | overlap with this experiment |
|---|---|---|
| GEO-Bench-2 (arXiv 2511.15658) | ⚠️ **GSD ablation**: coarsens val/test images of datasets under 10 m, train kept native, a subset of models, effect sizes per dataset | closest prior art on the *method* (coarsen the same scenes). Fine-tuned geospatial foundation models, not training-free OVSS; no CLIP-vs-SAM ranking, no GID question. **Cite it.** |
| Scale-MAE (ICCV 2023), Cross-Scale MAE (2024) | kNN / segmentation at several downsampled GSDs | pre-training papers; frozen-encoder probes, not zero-shot pipelines |
| RSPDBench (arXiv 2609.23427), REOBench (2505.16793) | robustness to physically grounded product defects / synthetic corruptions | robustness benchmarks; whether either includes a GSD sweep for OVSS pipelines is unverified |
| Osco et al. 2023 (2306.16623); Rafaeli et al. 2024 (2408.06970) | SAM / SAM 2 across UAV-to-satellite resolutions | prompt-type effects, no controlled sweep on the same scenes, no CLIP pipeline |
| Dabaja & Celik 2026 (2607.09583) | SAM 3 zero/one-shot on AID, DIOR, iSAID; snippets say resolution limits | no controlled GSD sweep visible in snippets; unverified |
| SegEarth-OV, SegEarth-OV3, OVRSISBench, ConInfer, ReAttnCLIP, DR-Seg, ReSeg-CLIP | none visible in abstracts | no paper found explaining SegEarth-OV3's GID reversal |

**Reading.** Coarsening the same scenes is not new as a method (GEO-Bench-2 does it). What was not found:
a GSD sweep across training-free open-vocabulary pipelines, whether it reorders backbone families, and a
controlled test of the GID reversal. The claim must be stated that narrowly.
