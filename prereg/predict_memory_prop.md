# Pre-registration: map-scale label propagation through SAM 3's tracker memory, phase 0 (the room)

**Written 30 Nov 2026, before `scripts/memory_prop.py run` has touched a GPU or produced any score.** The commit hash
is the timestamp. User's go-ahead 30 Nov ("start with the work go ahead ... let the result tell it"). Prior art read
first: `docs/PRIOR_ART_MEMORY.md`. No expectation about the outcome is written here; the bars below decide.

## 1. Why

Every label use measured so far goes through SAM 3's image path (text prompts, scores, prompt or weight tuning).
SAM 3 also ships a tracker: a memory bank of past frames' features and masks, against which a new frame is matched
(`sam3/model/sam3_tracking_predictor.py`; weights in the same `sam3.pt`, all 464 vision and every tracker key load,
checked on CPU 30 Nov). An orthophoto is continuous: a path of crops that overlap by half a tile behaves like a video
with small motion, and a labelled tile can be the conditioning frame whose ground-truth masks are carried along the
path. Measured facts that make this worth a ceiling test:
- labels from another region make every use worse than zero labels (G3; fine-tune region run R1): the useful
  information in a label is local, and propagation only uses a label near where it was made;
- labels spread over many tiles beat labels concentrated on few (point budget P4);
- at 5 LoveDA tiles every label use is below published SAM 3; propagation fits nothing;
- the weights stay frozen, so classes nobody labelled keep the published model's answer (fine-tuning cost them up to
  −18.41 IoU, F6).

**Why and why not (each choice).**

| choice | why | alternative not taken, and its status |
|---|---|---|
| overlapping path (stride half a tile) | the tracker matches the same object across frames (FSSAM); with overlap the next frame contains the same ground | a direct jump anchor → target: run as control J (measured here) |
| frozen tracker, released weights | no training, no fitting on evaluation tiles; isolates what the memory carries | adapters as in SANSA / MESAM / ViTA-SAM: training, not a phase-0 question (untested) |
| fallback to the published decision where the tracker claims nothing (arm TP) | the tracker can only carry classes present in the anchor; elsewhere the zero-label model is the honest default | tracker alone (arm T): reported, descriptive |
| targets 1, 2, 3 tiles away, no pixel shared with the anchor | scores only what was propagated, never the conditioning frame itself | scoring the whole path: would count copied anchor pixels (rejected) |
| Potsdam, Vaihingen, LoveDA | the three datasets with a spatial layout (orthophotos; LoveDA reassembled, `results/context_check/loveda_map.json`) | UAVid (frames sampled from video, no dense overlap) and DLRSD (isolated images): not applicable (argued) |
| one tile anchors per area, seeded | a ceiling of what one labelled tile carries nearby | in-area label protocol at 5 / 25 tiles against FT / FTS: phase 1, only if phase 0 passes |

## 2. Closed results that could predict failure

1. Cross-tile attention K3 ⛔ (7 Nov): another image's tokens did as well as the true neighbours. **What is different:**
   that was label-free context entering the image encoder; here labelled masks enter the tracker's memory, and the
   control D (an anchor from another area) tests exactly this.
2. Tsai et al. (arXiv 2604.05433, read 30 Nov): frozen SAM 3's pseudo-video with a disjoint support image "failed to
   produce meaningful results". **What is different:** our frames overlap (the same ground continues); their
   condition is our control D.
3. MapCtx phases 0–1 (6 Nov): choosing between tile and context views could not be learned. Different mechanism
   (no labels, a learned arbiter); listed for completeness.

Two results bear on it; the pre-registration names what is different (overlap; labelled masks in memory), as the
rule requires.

## 3. Design

- **Data:** evaluated split of Potsdam, Vaihingen (tile boxes from the file names, canvases pasted per orthophoto as
  in `context_pad.py`) and LoveDA (layout components, `LayoutCanvas`). Window = the dataset's tile size (512, 512,
  1024 px), stride s = half a window.
- **Anchors:** per area (orthophoto or layout component), up to 4 dataset tiles chosen at random (seed 0) among tiles
  for which at least one direction has a covered path to distance 3; at most 60 anchors per dataset.
- **Paths:** for each anchor and each of the four directions (E, S, W, N) whose full path is covered: frames at
  offsets t·s, t = 0..6. Frame 0 is the anchor, with one tracked object per class whose ground truth covers ≥ 0.1% of
  the anchor (catch-all included; ignore pixels in no mask). Targets: frames 2, 4, 6 (d = 1, 2, 3 tiles away; no
  pixel shared with the anchor).
- **Tracker:** `build_tracker(apply_temporal_disambiguation=False, with_backbone=True)`, weights from `sam3.pt`
  (tracker keys and the detector's vision backbone), as released; frames resized to 1008, mean/std 0.5 as in
  `io_utils.load_video_frames`; bf16 autocast, no grad. Decision on a frame: argmax of the per-class mask logits;
  a pixel is **claimed** if the largest logit > 0.
- **Arms on each target:**
  - **P**: published SegEarth-OV3 on the target window (the recorded pipeline and threshold).
  - **TP** (primary): the path's propagated decision on claimed pixels, P elsewhere.
  - **T**: the path's decision, unclaimed pixels unlabelled (descriptive).
  - **J** (jump control): frames [anchor, target] only; TP rule.
  - **D** (disjoint control): frames [an anchor of another area (seeded), target]; that anchor's classes and masks;
    TP rule.
- **Metric:** land-cover mIoU (catch-all excluded) from confusion matrices pooled over targets; full mIoU also
  reported. Intervals: 95% bootstrap over areas (1000 resamples), paired by target.

## 4. Gates (a failed gate stops the run; root cause before anything closes)

| gate | check |
|---|---|
| G-load | tracker built and loaded: 0 missing, 0 unexpected keys |
| G-geom | consecutive frames overlap exactly s px; targets share no pixel with the anchor; every frame fully covered |
| G-pub | P through the canvas crop equals P on the tile file (decision agreement ≥ 0.9999 on the first 5 anchors), and the ground-truth crop equals the tile's ground truth exactly |
| G-self | on frame 0 the tracker's decision reproduces the anchor's ground truth: land-cover mIoU ≥ 95 pooled over the anchors (checks object id ↔ class mapping, resizing, argmax) |
| G-cpu | `memory_prop.py selftest` passes: synthetic canvases (pasted and layout) whose colour encodes position, an oracle tracker that decodes it (TP must then be exact), a dead tracker (TP must equal P), a shifted tracker (TP must break), frame offsets for all four directions, the claim rule, the fallback, seeded selection and donors, and the scorecard arithmetic. Mutation check 30 Nov: six injected bugs (a direction sign, inverted fallback, claim threshold, a target overlapping the anchor, object index used as class id, ground truth from the wrong frame) each make it fail |

## 5. Predictions (fixed now)

| id | prediction | bar |
|---|---|---|
| Q1 ⭐ | one labelled tile carries usable labels one tile away: TP − P at d = 1, land-cover | ≥ +1.0 with interval above 0, on ≥ 2 of 3 datasets |
| Q2 | the overlap matters: TP(path) − J at d = 1 | > 0 with interval above 0, on ≥ 2 of 3 |
| Q3 | the place matters: TP(path) − D at d = 1 | > 0 with interval above 0, on ≥ 2 of 3 |
| Q4 | it reaches three tiles: TP − P at d = 3 | > 0 with interval above 0, on ≥ 2 of 3 |
| Q5 | safety: TP − P at d = 1, land-cover and full | not below −1.0 on any dataset |

Descriptive (no verdict): T alone; claimed share; per-class IoU; the decay over d; the share of target pixels whose
class is absent from the anchor; seconds per frame and peak memory.

## 6. Branches (fixed now)

- **Q1 ✅:** phase 1 gets its own pre-registration: an in-area label protocol (labelled tiles drawn inside the evaluated
  area, evaluation on the rest) at 5 and 25 tiles, propagation from all labelled tiles against FT and FTS retrained on
  the same tiles, and fused with them. Its GPU budget is estimated first; more than a day needs the user's approval.
- **Q1 ⛔:** no phase 1. Before closing, the root-cause check of the rules (gates, code review, logs); then the
  result is reported as a measured negative about SAM 3's tracker on maps, with Q2–Q4 and the decay curve kept as
  descriptive findings.
- Q2 ⛔ with Q1 ✅: the gain is not from the overlapping path; phase 1 then uses the cheaper jump form.

## 7. Budget and run

GPU, ~3 h estimated (three datasets; ≤ 60 anchors × 4 directions × 19 tracked frames (path 7, J and D 2 × 3 each); P on ≤ 720 windows); the runner stops
and prints ASK_USER at 8 h. One GPU job at a time (waits for any compute process). Results in
`results/memory_prop/`, log `~/logs/memory_prop.log`, outputs `~/fable_outputs/memory_prop/`.

    nohup bash scripts/run_memory_prop.sh > ~/logs/memory_prop.log 2>&1 &
