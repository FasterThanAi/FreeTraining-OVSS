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

## A1. Amendment, 21 Oct 2026 — committed after the smoke test crashed, BEFORE any experiment frame

The first launch stopped in the smoke test on the 1024 frame, inside ConInfer's own `predict()`:
`clip_logit.view(B*P, C)` → `shape '[784, 6]' is invalid for input of size 18816`. Cause, read from
`ConInfer_segmentor.py`: ConInfer's DINOv3 branch does not take mmseg's tensor. It re-opens each frame from disk
(`get_dino_inputs`) and resizes it with its own fixed `transforms.Resize((448, 448))`, while the CLIP branch takes the
test pipeline's input. Its GMM pairs CLIP and DINO patches one to one, so at 896 px the CLIP grid is 56 × 56 = 3136
patches and the DINO grid 28 × 28 = 784. **The design in §1 was incomplete: "one change only" left ConInfer with two
resizes, and only one was changed.**

**Fix (the second resize gets the same factor):** `context_spill.py run --resize-factor` now also replaces the single
`Resize` in `model.dino_transform` by a resize of the frame by the same F = 0.875, calling the same torchvision
function with the same interpolation and antialias. A 512 tile → 448 × 448 exactly as published (synthetic test:
bit-identical tensor); a 1024 frame → 896 × 896, so both grids are 56 × 56. It refuses if the DINO resize differs from
the test pipeline's, and is a no-op for a model without a DINO branch (SegEarth-OV's §10 run is unaffected).

Nothing else changes: same tiles, arms, gates, predictions, bars and branches. ⭐ **G-a is what proves the fix
reproduces the published tile input** (arm a must equal the recorded run on every tile), and the runner checks it on
the first 3 tiles before the long run. ⚠️ A DINOv3 ViT-L/16 at 896 px sees 4× the patches it was run at here; that is
the point of the test (the tile keeps its scale), and it is stated beside the result.

## 5. Cost and command

ConInfer is fast (the recorded Vaihingen run, 14 frames × 207 tiles at 448, took 20 min). Here only f and c are new,
at 896 px: estimate **30–60 min for both datasets**. Resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_coninfer_rescale.sh > ~/logs/coninfer_rescale.log 2>&1 &
bash scripts/spill_status.sh rescale coninfer
```

## Outcome — scored 21 Oct 2026 (`SPILLOVER_RESULTS.md` §11)

G ✅ G-a ✅ (0 tiles differ, both datasets) G-t ✅ · **Q1 ⛔** (Vaihingen c_rs − a −7.70 [−9.95, −5.46]) · **Q2 ⛔**
(Potsdam −4.90 [−8.80, −1.00]) · Q3 ⛔ (f_rs − f_448 −5.45) · Q4 ⛔ (f_rs − a −13.41). Branches fire: on both datasets
ConInfer's recorded context gain owed to the coarser view, and the claim narrows; resolution is not ConInfer's
flat-surround cost. Descriptive, not predicted: c_rs − f_rs +5.70 / +12.07 (CI > 0), and every 896 arm is far below its
448 counterpart, the flat one too (see §11 for the post-hoc reading, which is not a finding).
