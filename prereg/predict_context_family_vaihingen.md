# Pre-registration: the four-pipeline context family on Vaihingen

**Committed 19 Oct 2026, BEFORE any Vaihingen frame of ConInfer, ProC-SAM3 or SegEarth-OV was run, and before
SAM 3's Vaihingen tile-alone / real-window arms on these tiles were run.** Code `scripts/context_spill.py`,
runner `scripts/run_spill_family.sh vaihingen`, synthetic gate `scripts/test_context_spill.py`.

## 0. Why

The Potsdam family (`prereg/predict_context_family.md`, scored 19 Oct, `SPILLOVER_RESULTS.md` §8) found the context
gain c − a in all four pipelines (+2.75 to +5.31), the spillover hazard in both SAM 3 pipelines, and two things the
pre-registration did not predict: ConInfer's surround effect is a **contrast** (S_k < 0 for every class), and
ConInfer depends on its batch-mates (+6.18 mIoU in its recorded batch of 8 against alone). All of that is one
dataset, 154 tiles from 14 source images. Vaihingen is the replication: a different sensor (IRRG, 9 cm), a different
city, and prompts byte-identical to Potsdam's for SAM 3 and SegEarth-OV.

## 1. Design (fixed)

- **Tiles and surrounds:** exactly those of the Vaihingen SAM 3 spillover run (`prereg/predict_spillover_vaihingen.md`
  + its A1): val **and** train, 207 interior tiles from 33 source images, all of them (no thinning), the same seed,
  window, donor grid, `--top`, `--low` and fallback. Arms `spill` (f, H<k>, L<k>), `a`, `c`; ConInfer also `ab`.
  SAM 3's spill arms are the 18 Oct run, reused; its `a` and `c` arms are run now on the same tiles.
- **Pipelines and configs:** each pipeline's published Vaihingen config, from its own clone and environment
  (ProC-SAM3 with its shipped prompt pool frozen). One frame per forward pass for every arm except ConInfer's `ab`.
- **Statistics:** as on Potsdam: real-class mIoU; context gain c − a, content gain c − f; S_k; delete-one-source-image
  jackknife t intervals (df 32).
- **G0 references (new for Vaihingen, because no recorded ConInfer or ProC-SAM3 Vaihingen cache exists):** before any
  experiment frame, each pipeline's own evaluation code (`coninfer_cache.py`, the mmengine test loop at batch 8;
  `procsam3_cache.py`, their `eval.py`) caches the **val** split with the published config, only the dataset paths
  pointed at the same tile dir. G0 is read on the sampled tiles that reference holds (val tiles only), requiring at
  least 20: ConInfer on `ab` (A1 of the Potsdam pre-registration), ProC-SAM3 on `a`. Both references must pass their
  scripts' own rule check. The runner's smoke stop (< 80% pixel agreement on up to 3 tiles) applies as on Potsdam.

## 2. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| G | each pipeline's own decision rule reproduces its prediction | ≤ 1e-4 px | high |
| G3 | identical labels across pipelines | 0 tiles differ | high |
| G0 | arm a (ConInfer: ab) reproduces each new pipeline's reference on its val tiles | \|Δ real-class mIoU\| ≤ 0.5, ≥ 20 tiles | high |
| ⭐ **VF1** | the context gain is positive in all four pipelines | c − a > 0 with CI > 0, each | moderate |
| VF2 | and of similar size | max − min of the four c − a ≤ 3.0 | low–moderate |
| ⭐ **VF3** | ProC-SAM3 spills like SAM 3 | grass AND building S_k ≥ +0.25 pp, CI > 0 | moderate |
| ⭐ **VF4** | ConInfer's contrast replicates | S_k < 0 with CI < 0 for ≥ 3 of the 5 classes | moderate |
| VF5 | SegEarth-OV does not spill | no class with S_k ≥ +0.25 pp and CI > 0 | moderate |
| VF6 | ConInfer's batch effect replicates | ab − a > 0 with CI > 0 | moderate |

Reasoning, stated now: SAM 3's own Vaihingen effects were 3–8× smaller than Potsdam's (grass +1.03, building +1.49),
so VF3's bar is the same small one. Road and building contrasts are weakened by the Vaihingen fallback (poor
surrounds 8.5% / 10.5%), which works against VF4; that is why VF4 asks for 3 of 5, not 5 of 5. VF4 and VF6 are
predictions from Potsdam observations that were not pre-registered there; this is their first test.

`family` scores G, G3, G0, VF1 (its F1), VF2 (F2) and VF3 (F3) directly. VF4, VF5 and VF6 are read off the same report
(the S_k table and the batch-dependence table) by the rules above; its F4 line (grass ≥ +0.25) is the Potsdam
prediction and is not one of these.

## 3. Branches

| outcome | reading |
|---|---|
| any gate ⛔ | the failing pipeline is not read |
| **VF1 ✅** | the protocol claim holds on two datasets and two sensors, four pipelines each |
| VF1 ⛔ | the four-pipeline claim is Potsdam-only; Vaihingen is reported pipeline by pipeline |
| **VF3 ✅** | the hazard replicates in the second SAM 3 pipeline on a second sensor |
| VF3 ⛔ | ProC-SAM3's hazard is Potsdam-only (say so; SAM 3's own replicated) |
| **VF4 ✅** | ConInfer's contrast is a property of the pipeline, not of Potsdam: frame-level evidence changes the tile's labels in both families, in opposite directions |
| VF4 ⛔ | the contrast stays a one-dataset observation |
| VF5 ⛔ | the "local evidence does not spill" reading of SegEarth-OV is Potsdam-only |
| VF6 ✅ / ⛔ | the batch dependence is / is not general; reported either way |

⛔ **Not allowed after seeing data:** changing a config, the tiles, splits, arms, surrounds or bars; thinning or
dropping a pipeline; re-running a reference cache with different settings.

## 4. Cost and command

SegEarth-OV dominates: 207 tiles × 13 frames at ~1.9 min per tile (Potsdam run: 154 tiles in 286 min) ≈ **6.5 h**.
ProC-SAM3 ≈ 2 h, the ProC-SAM3 reference ≈ 0.5–1 h, ConInfer ≈ 0.5 h, SAM 3 ≈ 0.2 h. **About 10 h; run it overnight.**
Every step is resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_spill_family.sh vaihingen > ~/logs/spill_family_vaihingen.log 2>&1 &
bash scripts/spill_status.sh family vaihingen
```

## Amendment A1 — 19 Oct 2026, before any experiment frame (only the ConInfer G0 reference had been cached)

ProC-SAM3's released `configs/cfg_vaihingen.py` sets
`expanded_prompt_pool_path='./prompt_pools/cfg_vaihingen_pgrf_max_expanded_prompt_pool_hybrid_strict.pkl'`, a file the
repository does not ship. Its `prompt_pools/` holds `cfg_vaihingen_expanded_prompt_pool_hybrid_strict.pkl` (no
`pgrf_max`); the same mismatch exists for every dataset, Potsdam included. Their `eval.py` would regenerate the pool
with Qwen3-VL, which is not the published method, so the frozen check stopped the reference run. **Fix:**
`scripts/make_procsam3_local_cfg.sh vaihingen` writes `cfg_vaihingen_local.py`, identical to the released config
except that one path, pointing at the shipped Vaihingen pool (its sha256 is printed and recorded in the cache's
`_meta.json`). This is what §1 already specifies ("its shipped prompt pool frozen"); no prediction, bar, tile, arm
or other setting changes. The ConInfer reference (val, batch 8: mIoU 28.43, rule check 0 px) is kept.

## Outcome — scored 20 Oct 2026 (`SPILLOVER_RESULTS.md` §9)

G ✅ G3 ✅ G0 ✅ (113 val tiles) · **VF1 ⛔** (SegEarth-OV c − a −3.57) · VF2 ⛔ (7.09) · **VF3 ⛔** (ProC-SAM3 grass
+0.42, CI spans 0; building +1.00 ✓) · **VF4 ✅** (4 of 5) · VF5 ⛔ (grass +0.47) · **VF6 ✅** (+1.93). Branches as
written in §3; nothing re-run or re-specified. The run's first printout used the Potsdam F-lines by mistake (scorer
bug, fixed: `family --scorecard vaihingen`); the numbers are identical.
