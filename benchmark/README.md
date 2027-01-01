# The equal-label benchmark

A protocol for comparing ways to use a few labelled tiles with an open-vocabulary segmenter in remote sensing.
Every method gets the **same labelled tiles** (5, 25 or 200, nested), is scored on the **same evaluation tiles**,
and is compared with the recorded arms by a **scene-bootstrap interval** (draw-paired). Pre-registration and design:
`prereg/`, `results/`.

**No image, label map, model weight or score map is included.** The package has tile identifiers, splits, per-tile confusion matrices (counts),
settings and code. Get the images and labels from their owners, under their licences.

## Start here

    python evaluate.py check                                          # every recorded value and every file (NumPy only, under a minute)
    python evaluate.py compare --dataset loveda --a LR --b FT          # two recorded uses, with the interval
    python evaluate.py unlabelled                                     # the cost to classes nobody labelled, and the repair
    python evaluate.py score --dataset potsdam --pred-dir PRED --label-dir LABELS      # your method (also needs Pillow)

`evaluate.py` is the scorer to use. `bench_score.py` (in `code/scripts/`) is the project's own version, which reads the authors' folders; both give the same numbers.

## What is here

| file | content |
|---|---|
| `splits/<dataset>.json` | classes (in score order), the catch-all class (or none), land-cover classes, the published threshold, the scoring grid stride, and for draws 0-2: the 200-tile labelled pool `cal200`, its nested subsets `n5` and `n25`, all evaluation tiles `ev`, the 300 scored tiles `ev300` (UAVid: all 70 frames), and the scene of each scored tile |
| `arms/arms_<dataset>_d<draw>.npz` | 25 labelled tiles: per-tile confusion matrices (`ev300` order) of every recorded arm (rows = true class, columns = predicted class, + one unscored sink column where there is no catch-all): P_A, P_C, SS, FS, L_B, FT, FTE, FTS, FTES, LR, LRS, FSA on the five datasets; P_A, P_C, SS, FS, L_B, FT, FTS, LR on OpenEarthMap |
| `arms/arms_<dataset>_d<draw>_n5.npz`, `_n200.npz` | the same at 5 and 200 tiles for the arms recorded there (P_A, P_C, SS, FS, L_B, FT, LR, CB; FTS at 200 only), five datasets; P_A, P_C, FT, LR at 5 tiles on OpenEarthMap |
| `arms_clip/arms_<dataset>_d<draw>[_n5|_n200].npz` | the same tiles with **CLIP** (SegEarth-OV) as the base model: P_A, P_C, L_B, FT, LR at 5, 25 and 200 tiles; FS, FTS, LRS at 25. Use `score --arms benchmark/arms_clip`. The network alone (SS) does not depend on the base model and is in `arms/`. Export and check: `scripts/bench_export_clip.py` |
| `unlabelled/<dataset>_p<choice>_<FT or LR>.npz` | 25 tiles, draw 0, a third of the classes never labelled (three choices), three training runs: per-tile confusions of the zero-label model (`zero`: thresholds of the labelled classes fitted; `zero_published`: published), the adapted model and the same model with deferral; `U` = the never-labelled classes |
| `RUN_SETTINGS.json` | per run: the uses it feeds, seed, steps and the fitted thresholds, scales and fusion weights that the run recorded |
| `prereg/`, `prereg/INDEX.md` | the pre-registrations named in the paper, with the commit and date of each |
| `results/` | scorecards and records (`.md`, `.json`) the paper's numbers are generated from |
| `code/` | training, scoring and number-generating scripts, configuration files, the instrumented segmentor |
| `BASELINES.json`, `UNLABELLED.json`, `CHECKSUMS.sha256` | reference values and file hashes that `evaluate.py check` compares |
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
  dataset. Unlabelled images of the pool are allowed and must be reported. Labels used to choose settings (development labels) must be reported too.
- **Our own exceptions:** the learning rates of the CLIP arms (`arms_clip/`: L_B, FT, LR, FTS, LRS) were chosen on 30 further labelled pool tiles per dataset, so those
  arms are equal in training labels only. The small network (SS, and inside FS, FTS, FTES, LRS) was preferred to a smaller one after earlier experiments with up to
  200 labelled tiles on LoveDA, Potsdam and Vaihingen.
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

    python evaluate.py score --dataset potsdam --pred-dir PRED --label-dir LABELS [--budget n5|n25|n200] [--draw 0|1|2] [--base sam3|clip]

`PRED/d0`, `PRED/d1`, `PRED/d2` hold the maps of the models trained on draws 0, 1 and 2. `LABELS` is the evaluation label folder: `LoveDA/ann_dir/val`, `Potsdam/ann_dir/val`,
`Vaihingen/ann_dir/val`, `DLRSD/ann_dir/val`, `OpenEarthMap/val/labels` (as SegEarth-OV-3's configs expect them; 0 = no label, class i stored as i + 1, except
OpenEarthMap) and UAVid's `ann_dir/val` (raw 0 is a class). Single-channel index images, not colour maps.

## Repeating the runs

The recorded tables and intervals can be recomputed from this package alone. Repeating the training needs the datasets, the public SAM 3 and SegEarth-OV-3 releases and a 16 GB
GPU. The scripts in `code/` are the ones we ran (`run_sam3_finetune.sh`, `run_sam3ft_lora.sh`, `run_prompt_stageb.sh`, `run_prompt_stagec.sh`, `run_held.sh`, `run_oem_confirm.sh`,
`run_clip_base.sh`); their paths are those of our workstation and must be changed. Training on a GPU is not bit-for-bit repeatable: two runs with the same seed differ
(the paper reports by how much).

