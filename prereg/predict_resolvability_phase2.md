# Pre-registration — benchmark resolvability, phase 2 (the CLIP lineage)

**Committed 17 Oct 2026, BEFORE any phase-2 re-cache exists.** Phase 1 (`prereg/predict_resolvability.md`,
results `RESOLVABILITY_RESULTS.md`) could not measure the CLIP lineage because `run_fair_eval.sh`
deleted those caches after scoring. Phase 1's branch table requires this pre-registration before
they are regenerated.

## 0. What is new, and what is not

**Already known** (phase 1, so NOT evidence here): DEFF of SegEarth-OV3 on all five datasets; the
three 2026 audit cells (SegEarth-OV3 → ProC-SAM3 on LoveDA and Potsdam, SegEarth-OV → ConInfer on
Potsdam); the three backbone-generation cells.
**New evidence**: every step inside the CLIP lineage (MaskCLIP → SCLIP → GEM → ClearCLIP → NACLIP →
SegEarth-OV), SegEarth-OV → ConInfer on LoveDA, every UAVid and Vaihingen cell, and ranking
stability on datasets with ≥ 5 methods.

## 1. Instrument

`coninfer_cache.py --hist-only --cache-stride <fair-eval grid>`: each tile's (gt, pred, 200-bin conf)
histogram from float16-rounded scores, plus a ground-truth hash, ~40 KB/tile. Same config, data
paths and `--cfg-options` as `run_fair_eval.sh` (copied verbatim into `run_resolve_phase2.sh`).
✅ **Equivalence asserted before commit**: a hist-only cache gives the full-cache path's per-tile
confusions and ground-truth hashes **exactly** (`test_resolve.py`, `hist_equivalence`).

## 2. Gates

| | | on failure |
|---|---|---|
| **G1** | phase-1 synthetic gate + hist-only equivalence | nothing runs |
| **G4** | each re-cached method's all-tile full mIoU within **0.05** of its recorded fair-eval `full_A_all_tiles` (inference is deterministic) | **that method is dropped and reported**; it cannot void the methods whose caches survived |
| G0, G2, G3 | as phase 1 | as phase 1 |
| rule check | `coninfer_cache.py`'s own: model prediction vs thresholded argmax differ on < 0.01% of pixels | that re-cache is discarded |

## 3. Scoring

The phase-1 predictions **P1–P7 and K are re-scored unchanged** on the completed set (same metric,
units, interval, step list, bars, seed). Phase 2 adds:

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **P2b** | the headline on NEW cells only | **≥ 1/3** of the step cells phase 1 did not measure are unresolved at the scene unit (needs ≥ 6 cells) | moderate |
| **P8** | pairing cancels scene variance when two methods share one CLIP ViT-B/16 and differ only in attention | median paired DEFF over MaskCLIP→SCLIP→GEM→ClearCLIP→NACLIP steps **≤ 3** on **≥ 2** of Potsdam / Vaihingen / UAVid (true scene units) | **low** — motivated by one phase-1 contrast (SAM 3 variants 0.8–2.4 vs SegEarth-OV→ConInfer 6.1), so it is a hypothesis, not a replication |

**P2b is the claim a paper would make**; P2 is reported but no longer quoted as the headline, since
its phase-1 cells are already known.

## 4. Branches, fixed now

| outcome | reading |
|---|---|
| **P2b ✅** | a third or more of the CLIP lineage's published steps are not resolved for new scenes → ⭐ write direction B up: per-benchmark MDE, scenes needed, a reporting protocol |
| P2b ⛔, P1 ✅ | the lineage's steps are large enough to resolve despite DEFF 3–8 → B narrows to a reporting recommendation (single-method intervals, UAVid's ±6.5) |
| P2b unscorable (< 6 new cells after G4) | report what exists; no headline |
| P8 ✅ / ⛔ | reported either way; it says whether a benchmark's adequacy depends on how related the compared methods are |

⛔ **Not allowed after seeing data:** changing any phase-1 setting, the step list, the bars, or
dropping a re-cache that passes G4.

## 5. How to run

```bash
cd ~/FreeTraining-OVSS && git pull && conda activate coninfer
UAVID_VAL_IMG=<val img dir> UAVID_VAL_ANN=<val ann dir> \
  nohup bash scripts/run_resolve_phase2.sh > ~/logs/resolve2.log 2>&1 &
# GPU, estimated 8–15 h; results in results/resolve_phase2/SCORECARD.md
```
