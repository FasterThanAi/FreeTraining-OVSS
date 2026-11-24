# Pre-registration: fine-tuned SAM 3 with labels from one LoveDA region

Written 24 Nov 2026, before any run. Requested by the user on 24 Nov ("Fine-tuning with labels from one LoveDA region",
after the 200-tile fused fine-tune). Follows `prereg/predict_revision_gpu.md` part G3 (scored 15 Nov, `d9291f7`:
X1 ⛔ X2 ⛔ X3 ✅) and `prereg/predict_sam3_finetune.md` (P1).
Script `scripts/sam3ft_region.py`; runner `scripts/run_sam3ft_region.sh`; results `results/sam3ft/` (`*_region*`).

## 1. Why

G3 put the labelled tiles (pool 200, subset 25) in one connected region of the reassembled LoveDA layout and
evaluated on the other regions. Every arm on the frozen model lost to zero labels at 25 tiles: tuned −1.61, network
alone −20.32, fused −3.41 (land-cover). The paper therefore recommends "label tiles of the area to be mapped", but
that was measured for frozen SAM 3 only (`docs/DECISIONS.md` B6, open item 3). Fine-tuned SAM 3 is now the strongest
use of 25 in-distribution tiles after the fused fine-tune (P1, A1). A reviewer can ask whether it also transfers
across regions better than the frozen arms. The paper needs to know whether to extend the recommendation to
fine-tuning, or to say that fine-tuning is the safe choice when labels come from elsewhere.

**Why not the other way:**
- *Other datasets as the "other region"*: cross-dataset transfer is closed by the combiner (X1 ⛔ 0 of 5) and the
  cross-dataset student; G3 is the within-dataset version and the only one with a region layout (LoveDA's
  reassembled map, `results/context_check/loveda_map.json`). Potsdam's 200 calibration tiles come from 2 scenes.
- *Fused fine-tune (FTS) in regions*: the fused arm's loss came from the network (SS −20.32); FTS adds the same
  network. Not run (cost; stated as a limit). FT is the arm whose behaviour out of region is unknown.
- *n = 5*: G3 scored 25 and 200; the same budgets keep the arms paired on the same tiles.
- *A new region split*: G3's regions, subsets and evaluation tiles are reused exactly, so every recorded arm (P_A,
  P_C, SS, FS) is paired with FT on the same tiles.

**Closed results that predict failure of "fine-tuning transfers":**
1. G3: every frozen-model arm, including the tuned levers (no network), loses to zero labels from one region.
2. The image-aware combiner and the cross-dataset student: what is learned on other images does not carry.
3. G3 descriptive (`region_domain.json`): regions are all-rural or all-urban; 52-74% of evaluation tiles are the other
   domain, and the network "learns the labelled region's look".
These predict that FT also fails to beat zero labels (R2, R3 are written in that direction). **What is different:**
FT keeps both encoders frozen and starts from SAM 3's decoder, so it may lose less than a network trained from
ImageNet weights (R1).

## 2. Design (LoveDA, region draws d = 0, 1, 2 = the three largest regions; n = 25 and 200)

- Tiles: `label_curve.region_sel(d)` and `label_curve.subset('region', S, n)`, exactly G3's (labelled tiles from the
  region; 300 evaluation tiles outside it).
- FT: P1's recipe and objective, unit `n<n>`'s steps (250 / 1000), seed 9700 + 100 d + {25: 0, 200: 1}. τ refitted
  on the same n region tiles (Stage B's histogram fit), as P1. Also scored at the published τ (FT_A).
- Recorded arms on the same evaluation tiles (G3's `R_loveda_d<d>_n<n>.npz`): P_A (zero labels), P_C (tuned), SS
  (network alone), FS (fused).
- Reference (random split, phase P1, other tiles, so not paired): FT − P_A at 25 on LoveDA's recorded draws.

## 3. Gates (hard stops)

- **G-init / G-restore**: as P1.
- **G-sub**: labelled tiles equal G3's lever fit (`levR_loveda_d<d>.json`); evaluation tiles equal G3's units.
- **G-reg**: no evaluation tile lies in the labelled region (`region_sel` checks it).
- **G-loss**, **G-gt**: as P1.

## 4. Predictions (land-cover mIoU, mean of three regions, scene-bootstrap intervals, region-paired)

| id | prediction | bar |
|---|---|---|
| R1 ⭐ | Fine-tuning is safer than fusion out of region: FT − FS at 25 > 0 with interval > 0 | 25 tiles |
| R2 | Fine-tuning does not rescue labels from another region at 25: FT − P_A < +1.0 (estimate) | 25 tiles |
| R3 | Nor at 200: FT − P_A < +1.0 (estimate) | 200 tiles |
| R4 | The region costs the fine-tune: FT − P_A (regions, 25) below FT − P_A (random split, P1, 25) | descriptive pair |

Full mIoU is reported for every difference. R2 and R3 together are "the recommendation to label the mapped area
holds for fine-tuning too".

## 5. Branches

- **R2 ✅ and R3 ✅**: the recommendation extends to fine-tuning; DECISIONS B6 becomes "measured (frozen and FT)".
- **R2 ⛔ (FT gains ≥ 1.0 from another region)**: fine-tuning transfers where the frozen arms did not; the paper says
  so with the per-class table and the domain split, and B6 is rewritten.
- **R1 ✅**: out of region, fine-tuning is the safe arm and the network is the risk; a sentence in Sec. V-C.

## 6. Cost

Per region: 250 + 1000 steps (~1.35 s/step) and 25 + 200 calibration plus 2 × 300 evaluation passes (~0.9 s/tile):
about 45-50 min; about 2.5-3 GPU-hours. Runs after the 200-tile fused fine-tune.

## 7. Limits stated now

- One dataset (LoveDA), three regions, one fine-tune seed per cell; FTS not run in regions.
- R4 compares gains over each tile set's own zero-label arm, on different evaluation tiles (no paired interval).

No arm, fit, gate, bar or seed is changed after the run. A failed prediction is reported as failed.
