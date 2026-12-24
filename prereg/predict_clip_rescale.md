# Pre-registration: is SegEarth-OV's Vaihingen context loss resolution or context?

**Committed 20 Oct 2026, BEFORE any frame of this run.** Code `scripts/context_spill.py` (`run --resize-factor`,
`rescale`), runner `scripts/run_clip_rescale.sh`, synthetic gate `scripts/test_context_spill.py`.

## 0. Why

On Vaihingen the deployed real window *lowered* SegEarth-OV's real-class mIoU: c − a **−3.57** [−4.33, −2.81]
(`SPILLOVER_RESULTS.md` §9, VF1 ⛔). Its flat-surround arm already cost f − a **−4.96**, against −0.27 for SAM 3.
SegEarth-OV's published configs resize every input to 448 px (keep ratio) before 224-px sliding windows, so the
512 tile alone is seen at 0.875 of native and the 1024 window at **0.4375**: the window arms halve the tile's
resolution. That explanation was written down after seeing the data and has not been tested. This run tests it.

## 1. Design (fixed)

- **Pipeline and config:** SegEarth-OV, its published `cfg_vaihingen.py` / `cfg_potsdam.py` from its own clone, one
  change only: the test pipeline's `Resize(scale=(448, 448), keep_ratio=True)` becomes
  `Resize(scale_factor=F, keep_ratio=True)` with **F = 448 / 512 = 0.875**, computed by `--resize-factor auto` from
  the config's own scale and the tile size (mmcv's keep-ratio rule). A 512 tile is then resized to 448 exactly as
  published; a 1024 frame to 896, so **the tile keeps its tile-alone resolution inside every frame**. Sliding
  window 224/112, prompts, τ and everything else unchanged.
- **Tiles and frames:** exactly those of the recorded SegEarth-OV runs, same seed, window and order:
  Vaihingen 207 interior tiles (val + train, every tile), Potsdam 154 (val, every 2nd sampled tile). Arms **a**
  (tile alone), **f** (tile on a flat surround of the source image's mean colour) and **c** (the tile's real 1024
  window). No spillover arms.
- **Compared against:** the recorded runs `~/outputs/spill_{vaihingen,potsdam}_clip` (arms a, f, c at the published
  448 resize), tile by tile. Real-class mIoU; delete-one-source-image jackknife t intervals (df 32 Vaihingen, 13
  Potsdam).

## 2. Gates

| | gate | bar |
|---|---|---|
| G | own decision rule reproduces each prediction | ≤ 1e-4 px |
| ⭐ **G-a** | arm a of this run equals the recorded run's arm a, **every tile, every confusion cell** (proves F reproduces the published resize on the tile; implies identical labels) | 0 tiles differ |
| G-t | the same tiles in both runs | identical stem sets |

Any gate ⛔ → nothing below is read for that dataset.

## 3. Predictions (rs = resized by F; 448 = the recorded run)

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **R1** | Vaihingen: at matched resolution the real window helps | c_rs − a > 0, CI > 0 | moderate |
| R2 | Vaihingen: rescaling recovers the window's loss | c_rs − c_448 > 0, CI > 0 | moderate–high |
| R3 | Vaihingen: most of the flat-surround cost was resolution | f_rs − a ≥ −1.0 (point) | moderate |
| R4 | Potsdam: the gain holds at matched resolution | c_rs − a > 0, CI > 0 | moderate–high |
| R5 | Potsdam: `car`, which lost −5.92 IoU in the window, recovers | IoU_car(c_rs) > IoU_car(c_448) (point) | moderate |

Reasoning, stated now: Vaihingen's c − f at 448 was already +1.39 with CI > 0, so the real neighbourhood carries
information even at half resolution; if the f − a cost is resolution, removing it should leave a positive c − a.
Cars are the smallest objects, so they should be the class most hurt by halving and most helped by restoring it.

## 4. Branches

| outcome | reading |
|---|---|
| **R1 ✅ and R3 ✅** | Vaihingen's loss was the window protocol halving SegEarth-OV's resolution, not context. At matched resolution the real neighbourhood helps all four pipelines on both datasets; VF1's failure is restated with this cause (VF1 itself stays ⛔ as scored). |
| R1 ⛔, R3 ✅ | resolution explains the flat-surround cost, but the real neighbourhood still does not help SegEarth-OV on Vaihingen: the protocol claim stays per pipeline |
| R3 ⛔ | resolution is not the explanation; something else in SegEarth-OV degrades on a larger frame (more windows, frame-level normalisation). Report as unexplained |
| R4 ⛔ | at matched resolution the Potsdam gain does not hold either: the recorded Potsdam c − a (+4.53) owed part of its size to the rescale, and the claim narrows |
| R2 ⛔ with R1 ✅ | not possible unless c_448 was already above a; report as found |

⛔ **Not allowed after seeing data:** another factor, other datasets or pipelines, other tiles or arms, dropping
Potsdam. A different factor or a SAM 3 rescale would be a new pre-registration.

## 5. Cost and command

Only f and c are new 1024 frames, now at 896 px (about 4× the pixels of a 448 frame; SegEarth-OV's pure-torch
SimFeatUp dominates). Estimate **2–4 h Vaihingen, 1.5–3 h Potsdam**. Resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_clip_rescale.sh > ~/logs/clip_rescale.log 2>&1 &
bash scripts/spill_status.sh rescale
```

## Outcome — scored 21 Oct 2026 (`SPILLOVER_RESULTS.md` §10)

G ✅ G-a ✅ (0 tiles differ, both datasets) G-t ✅ · **R1 ✅** (+0.61 [+0.22, +1.00]) · R2 ✅ (+4.18) · R3 ✅ (−0.68) ·
**R4 ✅** (+1.76 [+0.98, +2.54]) · R5 ✅ (car 54.28 vs 45.71). Branch R1 ✅ R3 ✅ fires. Not predicted: on Potsdam the
published-resize window beats the matched one (c_rs − c_448 −2.77 [−4.70, −0.84]); reported as found.
