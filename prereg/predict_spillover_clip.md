# Pre-registration: are context gain and spillover specific to SAM 3? A CLIP contrast on Potsdam

**Committed 18 Oct 2026, BEFORE any frame of this experiment was run.** Code `scripts/context_spill.py`
(`--backend mmseg`, `--arms`, `--thin`, `dirs`, `compare`), runner `scripts/run_spill_clip.sh`, synthetic gate
`scripts/test_context_spill.py`.

## 0. Why

Two results now depend on SAM 3 seeing the whole frame:
- **Context gain.** The real neighbourhood adds +4.25 (Potsdam) and +2.82 (Vaihingen) mIoU with no labels
  (`CONTEXT_PADDING_RESULTS.md`).
- **Spillover.** A misleading surround paints classes that are not there; the class pattern replicated
  across two sensors (`SPILLOVER_RESULTS.md`).

The context paper wants to say these are properties of **frame-level concept segmenters** (a presence
gate and global attention over the whole input). That claim needs a contrast: a pipeline that classifies
local windows and has no frame-level gate.

**SegEarth-OV** (CLIP ViT-B/16 + SimFeatUp, the strongest published CLIP method here, and SegEarth-OV3's
predecessor) is that contrast. It is run from its own clone, with its published Potsdam config and
vocabulary.

⚠️ **Not a controlled backbone comparison.**
- The two pipelines differ in more than the gate: backbone, resolution, windowing, and 3 of 6 prompt
  lines (`ARGMAX_SCALING_RESULTS.md`).
- The question is narrower and still useful: **does the published CLIP pipeline show the same two
  effects?**

## 1. Design (fixed)

**Tiles.** Every 2nd tile of the Potsdam pilot's 308-tile sample: **154 tiles, all 14 source images**.

**Surrounds.** Exactly the pilot's, because they are drawn with each tile's index in the full sample.
The synthetic gate checks this.

**Arms, per tile:**
- the pilot's 11 frames: flat `f`, and `H<k>` / `L<k>` for 5 classes;
- `a`, the tile alone;
- `c`, its real 1024 window.

SAM 3 contributes its recorded pilot frames plus a new `a,c` run on the same 154 tiles. Labels are read
from the same files for both pipelines (`dirs`; checked tile by tile, G3).

**Statistics.**
- Spillover S_k as in the pilot.
- **Context content gain** = real-class mIoU(c) − mIoU(f). Both arms show the model the same 1024
  frame, so any resize in either pipeline treats them identically. f − a (scale alone) is reported
  beside it.
- Paired SAM 3 − CLIP differences, with a delete-one-source-image jackknife t interval.

**Class indices.** Potsdam index 1 = building, index 2 = grass (low vegetation), as in the labels. Each
pipeline keeps its published word for them.

## 2. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| G | each pipeline's own decision rule reproduces its prediction | ≤ 1e-4 px | high |
| G3 | both pipelines are scored on identical labels | 0 tiles differ | high |
| ⭐ **C1** | CLIP spills much less | for grass AND building: CLIP S_k < ½ SAM 3's, and paired CI of (SAM 3 − CLIP) > 0 | moderate |
| ⭐ **C2** | CLIP gains much less from real context | CLIP (c − f) < ½ SAM 3's, SAM 3's ≥ +2.0, paired CI > 0 | moderate |
| C3 | CLIP spills the OTHER way on average | mean CLIP S_k over the 5 classes ≤ 0 | low |

C3's reasoning: SegEarth-OV subtracts each window's [CLS] token from its patch features ("global bias
subtraction"). A grass-rich window therefore has a grass-like bias, and subtracting it would push grass
*down*: contrast rather than assimilation. Stated in advance, and not relied on.

## 3. Branches

| outcome | reading |
|---|---|
| G or G3 ⛔ | nothing is read |
| **C1 ✅ C2 ✅** | both effects are specific to SAM 3 among the two pipelines. The context paper states them as properties of frame-level concept segmenters, with SegEarth-OV as the contrast |
| C1 ✅ C2 ⛔ | CLIP gains from context too but does not spill: the gain is generic, the hazard is SAM 3's |
| C1 ⛔ C2 ✅ | CLIP spills too but gains less: the hazard is generic, the gain is SAM 3's |
| C1 ⛔ C2 ⛔ | both effects are generic. The claim becomes a protocol claim about every pipeline: what surrounds a tile changes its labels, and tile-isolated benchmarks hide it |

Every branch is a writable result; none ends the paper.

⛔ **Not allowed after seeing data:**
- changing the CLIP method, its config, the thinning, the arms or the bars;
- adding a second CLIP method to rescue a branch.

## 4. Cost and command

- **SAM 3 `a,c`:** 154 tiles × 2 frames, about 5 min.
- **SegEarth-OV:** 154 tiles × 13 frames.
  - Its SimFeatUp runs on a pure-torch fallback (~4 s per 512 tile).
  - Expect **2–9 h**, depending on whether its config resizes the 1024 frame. The log prints the
    config's pipeline and the time per 10 tiles.
  - The run is resumable.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && nohup bash scripts/run_spill_clip.sh > ~/logs/spill_clip.log 2>&1 &
bash scripts/spill_status.sh clip
```
