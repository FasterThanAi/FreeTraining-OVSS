# Pre-registration: how long does a labelled tile take? A timed labelling study with two annotators

**Written 4 Dec 2026, before any tile is labelled.** The commit hash is the timestamp. User's request 4 Dec ("do all
fixes from 1 to 7", item 5); annotators: the user and a teammate (user's answer, 4 Dec). `docs/SUBMISSION_PLAN.md`
step 6.

## 1. Why

The equal-label paper counts labels in tiles and says "we measured no annotation time" (Limitations). A reviewer will
ask what 25 tiles cost a person, because a tile differs by a factor of 15 in pixels across our datasets (LoveDA 1.05 M,
DLRSD 0.07 M). The point-budget result (3,000-10,000 labelled points reach 90 % of the dense calibration gain) also
needs a time per point to be compared with tiles. This study measures both, on the tiles our runs actually used, and
how well a person's labels agree with the benchmark's (the convention a fine-tune learns).

| choice | why | alternative not taken, and its status |
|---|---|---|
| tiles: draw 0's 25 labelled tiles of the recorded fine-tune (`F_<ds>_d0_n25.npz`, meta `cal`), permuted with seed 2026; dense: the first 2 (LoveDA, Potsdam, Vaihingen), 3 (DLRSD), 1 (UAVid); points: the next 1 per dataset | the tiles whose labels the paper prices; 10 dense tiles per annotator (the user's "about 10"); UAVid frames are 8.3 M pixels, so one frame | random tiles of the whole split: not the priced tiles |
| both annotators label the same tiles; A goes through the datasets in the order LoveDA, Potsdam, Vaihingen, UAVid, DLRSD, B in the reverse order | inter-annotator spread and a learning-order control | different tiles per annotator: no agreement measure |
| dense labelling: polygons with the benchmark's class names, painted in drawing order (a later polygon covers an earlier one), then one "fill the rest" class; zoom and pan allowed; no brush, no automatic tool | the common manual protocol; a tool with SAM-assisted masks would measure that tool, not labelling | SAM-assisted labelling: not run (it would use the model under test) |
| point labelling: 50 points per tile, placed uniformly at random among the benchmark's labelled pixels (seed 2026), shown one at a time with the tile, the annotator picks the class | the point-budget study's unit (simulated from dense masks there) | – |
| timer: active time only; the clock pauses on the pause button and after 120 s without input (the idle time is logged and removed) | breaks are not labelling time | wall time: logged too, reported second |
| instructions: the class names of each benchmark and its own one-line class definitions where it publishes them (UAVid); a 5-minute practice on one LoveDA tile not in the study, not timed | the same information a user of the method has | detailed guidelines: they would encode the benchmark's convention |
| agreement: an annotator's mask against the benchmark label on the cache grid of the recorded runs, mIoU over land-cover classes present; and annotator vs annotator | what a fine-tune on a person's labels would learn, versus the benchmark's convention | – |

## 2. Closed results that bear on it

Nothing closed predicts the times; the study is a measurement. The convention test (`paper_equal/main.tex`, "Labels
also carry the benchmark's convention") predicts that agreement with the benchmark is well below 100 on classes with
soft boundaries (LoveDA `barren`, Potsdam/Vaihingen `clutter`, UAVid `vegetation` vs `tree`).

## 3. Gates

- **G-self:** `scripts/label_time.py selftest` (rasterising, fill order, idle removal, scoring on synthetic tasks
  equal to the label = mIoU 100, point accuracy, hours per budget).
- **G-tiles:** the prepared tiles are the ones the rule above names (the prepare step prints them and checks them
  against `F_<ds>_d0_n25.npz`); every exported task names its tile and annotator.
- **G-complete:** a dataset is scored only if both annotators finished its tiles; otherwise it is reported as missing.

## 4. Predictions

| id | prediction |
|---|---|
| T1 | tiles are not a unit of effort: the mean active minutes per dense tile differ by more than 5× between the slowest and the fastest dataset |
| T2 | points are cheap: the mean active seconds per point × 1,000 is below the mean active time of 5 dense LoveDA tiles |
| T3 | a person does not reproduce the benchmark: dense agreement with the benchmark is below 80 mIoU (land-cover) on ≥ 3 of 5 datasets, for both annotators |

Descriptive, in the paper whatever the predictions say: minutes per tile and per megapixel by dataset (both annotators,
range); the label curve's budgets 5 / 25 / 200 in person-hours; points per hour and the hours for 1,000 / 3,000 /
10,000 points; point accuracy against the benchmark; annotator − annotator agreement.

Limitations fixed now: two annotators, who are authors, not professional labellers; one tool; 10 dense tiles each.
The numbers are an order of magnitude, not a market price.

## 5. Files

Tool `tools/label_timer/index.html` (offline, one file, no network; tiles are never uploaded), `scripts/label_time.py`
(`selftest`, `prepare`, `score`), study folder `~/label_study/` (images converted to PNG, `session_A.json`,
`session_B.json`, `README.txt`), exports `~/label_study/exports/`, results `results/label_time/SUMMARY.md`,
`label_time.json`.
