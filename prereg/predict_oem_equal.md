# Pre-registration: OpenEarthMap as a sixth dataset for the equal-label comparison at 25 tiles

**Written 4 Dec 2026, before any OpenEarthMap cache, record or unit of this study exists.** The commit hash is the
timestamp. User's request 4 Dec ("do all fixes from 1 to 7", item 7; GPU queue approved; `docs/SUBMISSION_PLAN.md`
step 4). Queued after FSS-SAM3.

## 1. Why

The paper's five benchmarks have few evaluation scenes on Potsdam (12), Vaihingen (17) and UAVid (7), so intervals
are wide there, and a reviewer can ask whether the ranking of the uses holds on a dataset with many regions.
OpenEarthMap (Xia et al., WACV 2023) covers many regions across continents at 0.25-0.5 m, with eight land-cover classes. Its validation
split (384 tiles here, the anchor in `CLAUDE.md` §4: published 42.9, ours 44.16) and its training split (2,303
labelled tiles on disk) give an evaluation set and a labelled pool from the same distribution. The question is
whether the paper's ordering at 25 tiles, FTS > FT > FS > P_C, holds on a sixth dataset with many scenes.

| choice | why | alternative not taken, and its status |
|---|---|---|
| evaluation tiles: the 384 validation tiles, cached with the published pipeline (`cfg_openearthmap.py`, τ 0.1), `--cache-full --cache-stride 2` (as LoveDA, also 1024-px tiles) | the anchor already reproduced 44.16 on these tiles; G-A ties the new cache to it | the test split: no labels on disk |
| labelled pool: 400 training tiles sampled once (`--sample 400 --seed 0`), cached the same way; each draw's 200-tile calibration set and its nested 25 come from them (`fair_eval.py`, separate calibration cache, as Vaihingen and UAVid) | the evaluated distribution (G3: labels must come from it); 400 keeps the cache inside the free disk (~4 GB in all, estimated) | all 2,303 tiles: ~9 GB of cache (rejected for disk) |
| scene unit for intervals: the region in the file name, rule `^(.+)_\d+$` (`aachen_11` → `aachen`, `buenos_aires_3` → `buenos_aires`); 75 regions, each in both splits (checked 4 Dec) | OpenEarthMap's regions are separate places; this is the dataset's natural cluster | tile-level intervals: overstate precision (our DEFF finding) |
| classes: SegEarth-OV3's released vocabulary (`cls_openearthmap.txt`), `background` as the catch-all, land-cover = the eight real classes | the published protocol, as for LoveDA | – |
| arms at 25 tiles, three draws, EV300 (all evaluation tiles if fewer): P_A, P_C (Stage B), L_B (learned words, Stage B), SS and FS (Stage C), FT (`sam3_finetune.py`), FTS (`sam3ft_fuse.py`), the recorded scripts; a wrapper (`scripts/oem_equal.py`) adds the dataset to the in-process lists and its scene rule and applies the two substitutions below in-process; no shared file is edited | the recorded code paths, so the sixth dataset is scored exactly as the five | FTE, FTES, LoRA, FSS on this dataset: not run (budget); the core ordering is the claim |
| Stage B's units: only n = 25 is trained; the other budgets and the unseen unit U are skipped by one substituted line (`if tag not in KEEP: continue`), so n25 keeps its unit index and its training seed follows the five datasets' convention | Stage B is needed for P_C, L_B and the tile checks of the later stages; the other units are not used here | training all units: ~2 h more for nothing scored |
| OpenEarthMap tiles have mixed sizes (val: 275 at 1024², 71 at 1000², 26 at 650², 12 others; train likewise). The recorded student loop stacks crops of `min(512, H, W)` pixels into one batch, so mixed sizes cannot be stacked (no earlier dataset mixed sizes). Substitution: a crop smaller than 512 is padded to 512 (image zeros, label ignored), as mmsegmentation pads to the crop size | the standard fix; with every tile ≥ 512 the substituted loop is the recorded one bit for bit (gate G-pad) | dropping the 109 non-1024 evaluation tiles: changes the published protocol and the anchor (rejected); batch 1: changes BatchNorm statistics of the recipe (rejected) |
| labels: OpenEarthMap's 0 ("unknown") is SegEarth-OV3's `background` class in the published protocol (`reduce_zero_label=False`) and is kept so; it is the catch-all and is excluded from land-cover mIoU | the published protocol and the anchor | – |

## 2. Closed results that could predict failure

1. **LoveDA, the other 1024-px land-cover benchmark, is where fusion and fine-tuning gain least, and where labels from
   one region failed** (G3, R-run). OpenEarthMap's evaluation tiles come from the same regions as its training tiles,
   so G3's failure mode (regional domain shift) should not apply. LoveDA's small gains predict small margins here.
2. **FS − FT was below zero on 5 of 5 at 25 tiles** (F1 ⛔), which predicts O3 holds.
3. **Threshold fits on 25 random tiles end below the published setting on 27 % of LoveDA subsets** (tile selection
   S2), which predicts P_C may be close to P_A here.
None predicts the ordering to fail as a whole. The run answers a named reviewer concern, so it is run.

## 3. Gates (hard stops)

- **G-cache:** the caching run's full-resolution mIoU on all 384 evaluation tiles (`discard_summary.md`, from the
  confusion matrix) is 44.16 ± 0.05; the fair record's grid gate passes (`fair_eval.py --expect 44.16`, its tolerance
  0.15); the calibration cache holds 400 tiles with labels.
- **G-pad:** CPU self-test: on tiles all ≥ the crop, the substituted student loop gives the recorded loop's weights
  bit for bit; on mixed sizes it runs and padded pixels carry the ignore label. **G-sub′:** each substitution applies
  exactly once.
- **G-A/B/C, G-lev, G-init, G-sub, G-restore, G-rep′:** every gate of the unchanged scripts (Stage B, Stage C, FT,
  FTS) applies as on the five datasets.
- **G-scene:** the scene rule matches every evaluation tile, and the 300 evaluation tiles of each draw span ≥ 20
  regions (else the intervals are reported as tile-level and say so).
- **G-disk:** ≥ 3 GB free before each cache and before Stage C.
- **Budget:** the runner stops at 24 h.

## 4. Predictions (land-cover mIoU, mean of three draws, 95 % region-bootstrap interval, draw-paired)

| id | | prediction |
|---|---|---|
| O1 | ⭐ | the fine-tune beats the tuned decision rule: FT − P_C > 0 with interval > 0 |
| O2 | | the fine-tuned and fused arm beats the frozen fused model: FTS − FS > 0 with interval > 0 |
| O3 | | the fine-tune beats the frozen fused model: FT − FS > 0 with interval > 0 |
| O4 | | the frozen fused model beats the tuned decision rule: FS − P_C > 0 with interval > 0 |
| O5 | | the network adds to the fine-tune: FTS − FT > 0 with interval > 0 |

Consequence: the paper's main table gains a sixth column; each failed prediction is reported as failed, and the
recommendation is restated if O1 or O2 fails ("on five of six datasets").

## 5. Files

`scripts/oem_equal.py` (wrapper, `selftest`, `card`), runner `scripts/run_oem_equal.sh`, log `~/logs/oem_equal.log`,
caches `~/outputs/openearthmap_full/`, `~/outputs/openearthmap_train_full/`, record
`results/fair/openearthmap_SegEarth-OV3.json`, units under `~/fable_outputs/oem/{promptb,promptc,sam3ft}` (the
record folders are not written), results `results/oem_equal/SCORECARD.md`, `oem_equal.json`.
