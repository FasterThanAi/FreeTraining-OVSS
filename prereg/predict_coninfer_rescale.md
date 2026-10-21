# Pre-registration: ConInfer's context gain at the tile's own resolution

**Committed 21 Oct 2026, BEFORE any frame of this run.** Code `scripts/context_spill.py` (`run --resize-factor auto`,
`rescale --scorecard coninfer`), runner `scripts/run_coninfer_rescale.sh`, synthetic gate `scripts/test_context_spill.py`.

## 0. Why

`prereg/predict_clip_rescale.md` (scored 21 Oct, `SPILLOVER_RESULTS.md` §10) showed that SegEarth-OV's fixed 448 px
input halves the tile inside a 1024 window, and that this, not context, caused its Vaihingen loss. ConInfer's
published configs also resize every input to exactly **448 × 448** (`keep_ratio=False`), so its recorded context gains
(Potsdam c − a +5.31, Vaihingen +3.52) and flat-surround costs (f − a −3.07, −7.96) were measured with the tile at
half its tile-alone scale too. This is the one open caveat on the claim "at matched resolution the real
neighbourhood helps all four pipelines on both datasets".

## 1. Design (fixed)

- **Pipeline:** ConInfer, its published `configs_ConInfer` Vaihingen / Potsdam configs from its own clone, one change
  only: `Resize(scale=(448, 448), keep_ratio=False)` becomes `Resize(scale_factor=F, keep_ratio=False)` with
  **F = 448 / 512 = 0.875** (`--resize-factor auto`; the factor is refused if the resize would change a tile's aspect
  ratio). A 512 tile → 448 × 448 exactly as published; a 1024 frame → 896 × 896.
- **Tiles and frames:** exactly those of the recorded ConInfer family runs (`~/outputs/spill_{vaihingen,potsdam}_coninfer`):
  Vaihingen 207 tiles (val + train), Potsdam 154 (val, every 2nd sampled tile). Arms **a**, **f**, **c**, each frame one
  forward pass alone (as in the recorded run's a, f, c). No `ab`, no spillover arms.
- **Statistics:** real-class mIoU, delete-one-source-image jackknife t intervals, tile by tile against the recorded run.

## 2. Gates (any ⛔ → nothing is read for that dataset)

| | gate | bar |
|---|---|---|
| G | own decision rule reproduces each prediction | ≤ 1e-4 px |
| ⭐ **G-a** | arm a identical to the recorded run, every tile, every confusion cell | 0 tiles differ |
| G-t | the same tiles in both runs | identical |

## 3. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **Q1** | Vaihingen: at matched resolution the real window helps | c_rs − a > 0, CI > 0 | moderate–high |
| ⭐ **Q2** | Potsdam: the same | c_rs − a > 0, CI > 0 | moderate–high |
| Q3 | Vaihingen: part of the flat-surround cost was resolution | f_rs − f_448 > 0, CI > 0 | moderate |
| Q4 | Vaihingen: most of it was | f_rs − a ≥ −2.0 (point) | low |

Reasoning, stated now: ConInfer's recorded c − f was large on both datasets (+8.38, +11.48), so the real neighbourhood
carries information even at half scale. Its flat-surround cost is much larger than SegEarth-OV's (−7.96 against −4.96
on Vaihingen), and ConInfer fits a GMM over each whole input, which a flat surround dominates; so I expect resolution
to explain only part of it (Q3 likely, Q4 unlikely). **Descriptive, no prediction:** c_rs − c_448 on each dataset —
for SegEarth-OV it went opposite ways on the two datasets.

## 4. Branches

| outcome | reading |
|---|---|
| **Q1 ✅ and Q2 ✅** | ConInfer's context gain holds at matched resolution on both datasets. With §10, the real neighbourhood helps all four pipelines on both datasets at matched scale. |
| Q1 or Q2 ⛔ | on that dataset ConInfer's recorded gain owed to the coarser view; the four-pipeline claim narrows to the cells that hold |
| Q3 ✅, Q4 ⛔ | resolution is part of ConInfer's flat-surround cost, the rest is not (consistent with, not evidence for, the whole-frame GMM) |
| Q3 ⛔ | resolution is not ConInfer's flat-surround cost |

⛔ **Not allowed after seeing data:** another factor, other tiles, arms or datasets, a batch arm, dropping a dataset.

## 5. Cost and command

ConInfer is fast (the recorded Vaihingen run, 14 frames × 207 tiles at 448, took 20 min). Here only f and c are new,
at 896 px: estimate **30–60 min for both datasets**. Resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_coninfer_rescale.sh > ~/logs/coninfer_rescale.log 2>&1 &
bash scripts/spill_status.sh rescale coninfer
```
