# Pre-registration: does SAM 3 gain from context on LoveDA, a benchmark that ships no orthophoto?

**Committed 22 Oct 2026, BEFORE any LoveDA context frame was run.** Code `scripts/context_spill.py` (`run --layout`,
`context`), runner `scripts/run_context_loveda.sh`, synthetic gate `scripts/test_context_spill.py` (`layout_check`).
The layout is `results/context_check/loveda_map.json` (sha256 `6b0440d4268a…`, committed `f71bc4f`).

## 0. Why

Every context result so far (`CONTEXT_PADDING_RESULTS.md`, `SPILLOVER_RESULTS.md` §7–§11) is on Potsdam and Vaihingen,
whose tile names carry their place in the orthophoto. A reviewer can fairly say those are two crops of the same kind
of product, one sensor family, one country. LoveDA is a different benchmark: 0.3 m, Chinese cities and countryside,
the largest catch-all in the project (36% of ground truth), and **no released layout**. `context_dataset_check.py
jigsaw` put its val tiles back together by edge matching (`results/context_check/loveda.md`): 91.7% of val tiles in a
complete 2×2 block, 0 conflicting squares in 3,361, controls at precision 1.000 on LoveDA quadrants and on Potsdam.
This experiment asks whether the context findings survive on it, for SAM 3 (SegEarth-OV3, the project's baseline).

## 1. Design (fixed)

- **Tiles.** Only `target` (val) tiles of the layout are placed, so **every context pixel comes from the val split**
  (the one false val–train link found by the check cannot enter). A tile is eligible iff its centred 2048 window is
  covered by placed val tiles with no hole and no shift, which is a complete 3×3 val neighbourhood:
  **1,236 of the 1,669 val tiles**, in 4 components (525 / 252 / 238 / 221 tiles; 763 rural, 473 urban by id). All
  eligible tiles are run; none is sampled out. Both runs below use exactly these tiles (`--eligible-window 2048`).
- **Pipeline.** SAM 3 with the published `cfg_loveda.py` (τ = 0.5, `confidence_threshold` 0.5), the instrumented
  reference segmentor, one frame per forward pass.
- **Arms.** a = the 1024 tile alone (the published protocol); f = the tile centred on a flat frame of its component's
  mean colour; c = the tile's real window. Only the tile's own pixels are scored.
  - **Run 1 (primary): window 2048** (2× the tile, the ratio used on Potsdam and Vaihingen), arms a, f, c.
  - **Run 2 (secondary): window 1536**, arms f, c, same tiles.
- **Resolution, stated now.** SAM 3 resizes every input to 1008. The tile alone is seen at 0.98× native; inside a
  2048 window at 0.49×, inside a 1536 window at 0.66×. On Potsdam/Vaihingen the same 2× window took the tile from
  ~2× upsampled to ~1×; here it goes from ~1× to ~0.5×, a regime no earlier run has seen. f − a prices that.
- **Metric.** Real-class mIoU (catch-all `background` excluded) is primary; full mIoU is reported beside it.
- **Intervals.** Delete-one-cluster jackknife t intervals. LoveDA ships no scene ids and the layout's components are
  only 4, so the cluster is a **spatial block of 4×4 tiles inside a component** (~1.2 km; 102 blocks). Sensitivity
  at 2×2 (332 blocks), 8×8 (30) and whole components (4) is printed beside it. ⚠️ Spatial correlation beyond 1.2 km is
  not captured, so the primary interval may be anti-conservative; L5 (component sign agreement) is there for that.

## 2. Gates (any ⛔ → no prediction is read)

| | gate | bar |
|---|---|---|
| layout | the run's layout sha256 equals the map's; every scored tile placed | exact |
| complete | every eligible tile scored | 1,236 of 1,236 |
| G | SAM 3's own decision rule reproduces its prediction (both runs) | ≤ 1e-4 of pixels |
| G-t | run 2 scores the same tiles with identical labels | exact |
| G0 | arm a against the recorded LoveDA SAM 3 cache on the same tiles | \|Δ real-class mIoU\| ≤ 0.5 |
| centre | every real window's centre is byte-identical to the tile (asserted per tile; a violation stops the run) | exact |

## 3. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **L1** | the real neighbourhood beats a neutral surround (content gain) | c − f > 0 with CI > 0, window 2048 | moderate–high |
| ⭐ **L2** | the deployed 2048 window beats the tile alone (context gain) | c − a > 0 with CI > 0 | **low** |
| L3 | the 1536 window beats the tile alone | c₁₅₃₆ − a > 0 with CI > 0 | low–moderate |
| L4 | the flat 2048 surround costs (resolution alone) | f − a < 0 with CI < 0 | moderate–high |
| L5 | the content gain is not one region's | c − f > 0 in at least 3 of the 4 components | moderate |

Reasoning, stated now. c − f was positive with CI > 0 in all 8 pipeline × dataset cells on Potsdam/Vaihingen (post
hoc there; a prediction here). The context gain c − a needs the neighbourhood to outweigh halving the tile's scale
below native, which Potsdam/Vaihingen never tested, hence L2's low confidence; the 1536 window halves it less but
holds less context. L2 and L3 are **two pre-registered windows, both reported; neither replaces the other** and the
better one is not promoted to the headline.

Descriptive, not predictions: per-class IoU per arm; the inner region (≥ 128 px from the tile edge) against the
whole tile; rural vs urban (ids ≤ 3513 rural, from the val split's two disjoint id ranges, 992 + 677); full mIoU.

## 4. Branches (`context_spill.py context` prints the one that applies)

| outcome | reading |
|---|---|
| any gate ⛔ | not read; fix and re-run, the bars unchanged |
| L1 ⛔ | the real neighbourhood's content gain does not reach LoveDA: it is Potsdam/Vaihingen-only for SAM 3 |
| L1 ✅ and (L2 ✅ or L3 ✅) | tile isolation understates SAM 3 on a third benchmark, one that ships no orthophoto; both windows reported |
| L1 ✅, L2 ⛔ and L3 ⛔ | the neighbourhood carries information but a window that contains it costs more resolution than it returns; reported as a content gain only, not as a protocol gain |
| L4 ⛔ | resolution is not what a flat surround costs here; read with L2 |
| L5 ⛔ | the content gain is regional; say so beside L1 |

⛔ **Not allowed after seeing data:** changing the window sizes, the eligibility rule, the tiles, the layout, the
cluster unit or the bars; adding a third window; dropping a component; promoting a descriptive split to a finding.
An operational fault (a crash, a wrong path) may be fixed by a dated amendment committed before any experiment frame
of the affected run is read, as with A1 of `predict_coninfer_rescale.md`.

## 5. Cost and command

Run 1: 1,236 tiles × 3 frames; run 2: 1,236 × 2 frames. ~2.5 GPU h on the workstation, resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_context_loveda.sh > ~/logs/ctx_loveda.log 2>&1 &
tail -f ~/logs/ctx_loveda.log
```

## 6. Outcome

**Scored 22 Oct 2026** (`a0733e7`, `results/spill/loveda_context.{md,json}`). All gates ✅: layout sha matches,
1,236 of 1,236 tiles, G 0 px on both runs, G-t identical tiles and labels, **G0 47.80 vs 47.80** on all 1,236 tiles.

| | prediction | measured (real-class mIoU, 4×4-block jackknife) | |
|---|---|---|---|
| ⭐ L1 | c − f > 0, CI > 0 (2048) | **+2.19** [+0.94, +3.44] | ✅ |
| ⭐ L2 | c − a > 0, CI > 0 (2048) | +0.67 [−0.76, +2.09] | ⛔ |
| L3 | c₁₅₃₆ − a > 0, CI > 0 | +0.93 [−0.16, +2.02] | ⛔ |
| L4 | f − a < 0, CI < 0 (2048) | **−1.52** [−2.34, −0.71] | ✅ |
| L5 | c − f > 0 in ≥ 3 of 4 components | **4 of 4** (+1.98, +0.44, +3.10, +2.65) | ✅ |

**Branch fired: L1 ✅, L2 ⛔, L3 ⛔ → on LoveDA the neighbourhood carries information, but a window that contains it
costs SAM 3 about as much resolution as it returns. Reported as a content gain, not as a protocol gain.**

⛔ Not allowed and not done: L3's interval excludes 0 at 2×2 blocks ([+0.09, +1.77]); the cluster unit was fixed at
4×4 and L3 stays ⛔. ⛔ **Full mIoU (reported beside, as fixed in §1): c − a −2.26 [−3.98, −0.54], c₁₅₃₆ − a −0.98
[−2.25, +0.29]** — the catch-all's IoU falls 47.52 → 27.68 inside the 2048 window, so on the benchmark's own metric
the deployed window is worse than the tile alone. Interpretation in `SPILLOVER_RESULTS.md` §12.
