# eqcal — report a training-free segmenter under equal calibration

Training-free open-vocabulary segmenters are ranked by one mIoU number, produced at a confidence
threshold that each method tuned on labelled target tiles and does not count as supervision.
`eqcal` reports that number beside **the same kind of labels spent per class**, and with
**scenes, not tiles, as the statistical unit**, so a reader can see whether a gap between two
methods survives. It needs only the per-class scores a pipeline already computes. numpy only; no
model, no GPU.

It is the evaluation instrument of *What the Leaderboard Does Not Report: A Pre-Registered Audit
of Training-Free Open-Vocabulary Segmentation in Remote Sensing* (Kumar et al.), and reproduces the
paper's equal-calibration numbers exactly (`tests/test_against_fair_eval.py`).

## What it computes

For each of several calibration draws (default: 3 draws of 200 labelled tiles):

| rung | decision |
|---|---|
| **A** | the published rule: `argmax_c score_c`, then the catch-all where the winning score `< τ` |
| **B** | one threshold per class, fitted on the calibration tiles (exact: the objective separates by class) |
| **C** | B plus one scale per class before the argmax, fitted on the same tiles |

Everything is scored exactly on every evaluation pixel. Fits maximise mIoU over the real classes,
so a catch-all class cannot be bought. With scene ids, calibration takes whole scenes and no
evaluation scene contributed a calibration tile.

The report card also gives:
- the catch-all's share of the labels and of the metric (full mIoU beside land-cover mIoU);
- what each lever does to the pixels the published rule discarded (recovered, of which correct,
  newly discarded);
- one method's score with tiles and with scenes as the unit (jackknife), and the design effect;
- the fitted thresholds and scales per class, flagging scales on the search boundary;
- a checklist of the choices a paper should state beside the number: the labelled tiles behind
  the published threshold, the vocabulary (hashed), the crop/context protocol, the batch for
  transductive methods, the statistical unit, and the ground sampling distance.

`eqcal compare` pairs methods run on identical tiles and draws (it refuses otherwise) and reports
both orders, Kendall τ between them, and each paired gap at the published thresholds and under
equal calibration with scene-unit intervals, flagging gaps that do not survive calibration.

## Install and check

```bash
pip install ./tools/eqcal          # or: cd tools/eqcal && python -m eqcal ...
python -m eqcal selftest           # synthetic checks, about a minute
```

## 1. Write your method's scores

One directory per (method, dataset). For each tile, the per-class scores your pipeline takes its
argmax over (after any gating it applies), in [0, 1], and the ground truth:

```python
from eqcal import save_tile, save_meta

for name, image, gt in dataset:                    # gt: class index per pixel, 255 = unlabelled
    scores = my_pipeline.class_scores(image)       # (C, H, W), what your argmax runs over
    save_tile('runs/tiles/mymethod_loveda', name, scores, gt)

save_meta('runs/tiles/mymethod_loveda', classes=CLASSES, tau=0.5,     # your published threshold
          catch_all='background',                  # or None if the label set has no catch-all
          method='MyMethod', dataset='LoveDA')
```

Keep the scene id in the tile name (e.g. `<scene>_<tile>`), so draws and intervals can use it.
For large tiles, write scores on a coarser grid and pass `stride=k` to `save_meta`; score every
method on the same grid with `--grid-stride`. Caches written by the paper's scripts
(`measure_discard_rate.py --cache-full`, `coninfer_cache.py --cache-full`) are read directly.

## 2. Report

```bash
python -m eqcal report --tiles runs/tiles/mymethod_loveda --out runs/mymethod_loveda \
    --scene-block 100 --vocab configs/cls_loveda.txt --gsd "0.3 m" --protocol "tile alone, 1024 px"
```

Writes `runs/mymethod_loveda.{md,json,npz}`. Scene options: `--scene-re '^(\w+)_'` (group 1 of a
regex), `--scene-block N` (numeric id // N), or `--stratify-re` when a scene holds classes found
nowhere else (scene-disjoint draws would leave those classes with no calibration pixels). Use
`--cal-tiles` for a separate labelled split (e.g. train) and `--exclude-re` to drop augmented copies.

## 3. Compare

```bash
python -m eqcal compare runs/baseline_loveda.json runs/mymethod_loveda.json --out runs/cmp_loveda
```

Run every method with the same `--calib`, `--seeds` and scene option; the tile names and ground
truth must match.

## How it was verified

- `python -m eqcal selftest`: the threshold fit equals brute force, the pixel rule equals the histogram, t
  quantiles, scene-disjoint draws, the design effect, a dataset with no catch-all, and refusal of mismatched draws.
- `tests/test_against_fair_eval.py`: identical to the paper's `scripts/fair_eval.py` on synthetic caches, for
  random, scene-disjoint and separate-split calibration.
- `tests/check_recorded.py` on nine recorded runs (SAM 3 on five datasets, ConInfer and ProC-SAM3 on two each):
  identical draws, per-class IoU at every rung, thresholds and scales on all nine (`results/eqcal/check.md`).
  On four runs the rung-C pixel-recovery counts differ from the record by at most 34 pixels; `fair_eval.py`
  re-run today differs from its record identically, and eqcal equals it exactly.

## What it assumes, and what it does not do

- The decision is "argmax, then catch-all below one threshold". Pipelines with another final rule
  need their scores exported at the point where that rule is applied.
- Calibration uses labels. It is the same kind of labelled budget the published threshold already
  uses, made explicit and spent per class; nothing is trained. The numbers say what a fixed,
  reported budget buys, not what a method does with no labels.
- Fitted parameters are calibrations of one method's score distributions on one dataset; they do
  not transfer across pipelines, sensors or regions.
- The scale search is coordinate ascent on a log grid (a heuristic); the threshold fit is exact.
- Scene-unit intervals need scene ids. Without them tiles are treated as independent and the
  report says so.
- The rung-C interval in `compare` uses the mean of per-draw standard errors, which is conservative.

## Files

| | |
|---|---|
| `eqcal/core.py` | decision rule, histograms, confusion, IoU, both levers |
| `eqcal/protocol.py` | draws and rungs A/B/C for one method |
| `eqcal/stats.py` | cluster jackknife, t intervals, Kendall τ |
| `eqcal/report.py`, `eqcal/compare.py` | report cards |
| `eqcal/tiles.py` | tile format, writer, reader |
| `eqcal/selftest.py` | synthetic checks |
| `tests/test_against_fair_eval.py` | exact agreement with the paper's `scripts/fair_eval.py` |
