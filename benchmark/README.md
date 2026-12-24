# The equal-label benchmark

A protocol for comparing ways to use a few labelled tiles with an open-vocabulary segmenter in remote sensing.
Every method gets the **same labelled tiles** (5, 25 or 200, nested), is scored on the **same evaluation tiles**,
and is compared with the recorded arms by a **scene-bootstrap interval** (draw-paired). Pre-registration and design:
`paper_equal/`, `docs/DECISIONS.md`. Release of this folder outside the project is the authors' decision.

## What is here

| file | content |
|---|---|
| `splits/<dataset>.json` | classes (in score order), the catch-all class (or none), land-cover classes, the published threshold, the scoring grid stride, and for draws 0-2: the 200-tile labelled pool `cal200`, its nested subsets `n5` and `n25`, all evaluation tiles `ev`, the 300 scored tiles `ev300` (UAVid: all 70 frames), and the scene of each scored tile |
| `arms/arms_<dataset>_d<draw>.npz` | 25 labelled tiles: per-tile confusion matrices (`ev300` order) of every recorded arm (rows = true class, columns = predicted class, + one unscored sink column where there is no catch-all): P_A, P_C, SS, FS, L_B, FT, FTE, FTS, FTES, LR, LRS, FSA on the five datasets; P_A, P_C, SS, FS, L_B, FT, FTS, LR on OpenEarthMap |
| `arms/arms_<dataset>_d<draw>_n5.npz`, `_n200.npz` | the same at 5 and 200 tiles for the arms recorded there (P_A, P_C, SS, FS, L_B, FT, LR, CB; FTS at 200 only), five datasets; P_A, P_C, FT, LR at 5 tiles on OpenEarthMap |
| `arms_clip/arms_<dataset>_d<draw>[_n5|_n200].npz` | the same tiles with **CLIP** (SegEarth-OV) as the base model: P_A, P_C, L_B, FT, LR at 5, 25 and 200 tiles; FS, FTS, LRS at 25. Use `score --arms benchmark/arms_clip`. The network alone (SS) does not depend on the base model and is in `arms/`. Export and check: `scripts/bench_export_clip.py` |
| `BASELINES.md` | the arms' land-cover mIoU per budget, generated from `arms/` by `scripts/bench_score.py baselines` |
| `../scripts/bench_score.py` | export, scoring, and the two reproduction gates below |

**Coverage, exactly:** five datasets (LoveDA, Potsdam, Vaihingen, UAVid, DLRSD) at 5, 25 and 200 tiles, and
OpenEarthMap at 25 tiles and, for four arms, at 5. LoRA exists at 5, 25 and 200 tiles; the deeper fine-tune, the fused LoRA and deeper
arms and the example-image arm at 25 tiles only; the fused fine-tune at 25 and 200; ConceptBank (CB, its released
code with banks built from the labelled tiles) at 5, 25 and 200 tiles on LoveDA, Potsdam and Vaihingen only. Nothing
else is promised.

Datasets are not redistributed. Tile names are those of the official releases as prepared by SegEarth-OV-3's
configs (LoveDA, ISPRS Potsdam and Vaihingen, DLRSD, OpenEarthMap) and UAVid's `img_dir`/`ann_dir` layout (validation
frames for evaluation, training frames as the labelled pool). Vaihingen's and OpenEarthMap's labelled pools come from their
training splits (OpenEarthMap: 400 sampled training tiles); the other three draw pool and evaluation tiles from one
split without overlap (`fair_eval.py`, digests in the split files).

## Protocol

- **Labels:** a method may use the labels of `n5`, `n25` or `cal200` of a draw, and nothing else from the target
  dataset. Unlabelled images of the pool are allowed and must be reported.
- **Prediction:** one map per `ev300` tile at the label's full resolution; class index in the split file's order,
  255 = no class. No class goes to the catch-all class where the dataset has one (LoveDA and UAVid `background`,
  Potsdam and Vaihingen `clutter`); DLRSD has none, so such pixels are an unscored sink (a miss for their true class).
- **Score:** every `grid_stride`-th pixel in each axis of the official label, pixels with a label only. Land-cover
  mIoU = mean IoU over `land_cover` (catch-all excluded); full mIoU over all classes. Report both, mean of draws 0-2.
- **Comparison:** `score --arms` gives the difference to every recorded arm with a 95 % scene-bootstrap interval,
  draw-paired (scenes: LoveDA blocks of the reassembled layout, Potsdam and Vaihingen areas, UAVid sequences;
  DLRSD tiles). Potsdam, Vaihingen and UAVid have few scenes; their intervals are wide.

## Reproduction gates (run on the authors' workstation, 4 Dec 2026; OpenEarthMap 12 Dec 2026)

- `gtcheck`: official label files, read with the rule of the records' caches, equal the records' labels on 10 of 10
  evaluation and 10 of 10 pool tiles of every dataset (UAVid's and OpenEarthMap's raw 0 is a class, so their labels are
  shifted by one).
- `repcheck`: the published SegEarth-OV3 label maps, scored by `bench_score.py`, reproduce the recorded zero-label
  arm P_A within 0.05 land-cover mIoU on all six datasets (OpenEarthMap 46.47 vs 46.46).

## Use

    python scripts/bench_score.py score --dataset potsdam --pred-dir MY_PREDICTIONS --arms benchmark/arms [--budget n5|n25|n200]

