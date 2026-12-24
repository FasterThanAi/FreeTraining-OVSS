# Pre-registration: concentrated versus dispersed labelled tiles (WP GEO of docs/TGRS_PLAN.md)

**Written 17 Dec 2026, before any selection is scored; the user's instruction 17 Dec.** Final review priority 3: "At
the same label budget, what is lost by concentrating annotations geographically rather than spreading them over
representative source areas?" Not "labels must come from the area being mapped".

## Design (fixed now)
- **Dataset: Vaihingen**, chosen on metadata: its training pool has 344 tiles in 16 areas, its evaluation areas are
  separate (17 validation areas); Potsdam's pool per draw comes from 2 orthophotos only.
- **Budget 24 tiles:** tiles per training area are 30 (area13), 24 (areas 1, 3, 11, 15, 26, 28, 30), 20, 16 or 15;
  only one area holds 25, so 24 is the largest budget that can be concentrated in several areas.
- **Selections** (`scripts/geo_sampling.py`, seeded rules, seed 20261217): concentrated = the 24 tiles of one area,
  4 source areas drawn from the 8 areas with ≥ 24 tiles (area13: a seeded 24 of its 30); dispersed = one tile per area
  (16) plus one more in 8 seeded areas, 4 repetitions. No evaluation tile is a training tile.
- **Evaluation:** draw 0's 300 validation tiles, fixed; reported pooled and per validation area.
- **Arms:** P_A (published), P_C (scales + thresholds on the selection; Stage B's fit on a per-tile seeded 40,000-pixel
  sample, because the recorded sample does not cover every tile), FS (published scores fused with networks trained on
  the selection's halves, alpha refitted), FT, LR (recorded recipes, 250 steps, seed rules of draw 0).
- **Code:** a tile-list override (`SB_SUBSET_FILE`; G-override: tiles in the pool, no repeats); Stage B/C comparison
  gates are logged as not applicable only under the override; FS from `sam3ft_fuse` with `SAM3FT_FUSE_FS_ONLY=1`
  (no fine-tuned halves). Built during the GPU queue in a separate worktree; defaults unchanged.

| choice | why | alternative not taken |
|---|---|---|
| Vaihingen | 16 training areas, separate evaluation areas | Potsdam (2 orthophotos per draw) |
| 24 tiles | largest budget concentrable in ≥ 4 areas | 25 (one area only); 20 (further from the paper's budget) |
| P_A, P_C, FS, FT, LR | the review's compact arm set; FTS/FTES optional | the six-way adapted ranking (not the question) |
| class coverage reported, no coverage-matched diagnostic | the matched version needs ground truth outside the budget (oracle) | an oracle coverage-matched arm (deferred) |

**Closed results that bear on it:** LoveDA one-region labels (G3 ⛔ X1-X2): no arm beat zero labels, but LoveDA's
regions are all-rural or all-urban; Vaihingen's areas are one town, so a smaller effect is expected.

## Statistics
Δ_sampling = mean over the 4 dispersed selections − mean over the 4 concentrated, land-cover mIoU. Interval: 1000
resamples of validation areas (Stage B's weights, the same for every arm and selection) with the selections resampled
within each group.

## Predictions
| id | | prediction |
|---|---|---|
| G1 | ⭐ | FT: dispersed − concentrated > 0 with interval > 0 |
| G2 | | the sampling effect is larger for FT than for thresholds + scales (interval of the difference > 0) |
| G3 | | concentrated FT beats the published reference (interval > 0) for ≥ 3 of 4 source areas |
| G4 | | LR: dispersed − concentrated > 0 with interval > 0 |

**Consequence.** The paper's recommendation becomes "the value of a fixed label budget depends on how representative
its sampling is" if G1 holds, with G2 saying whether adaptation is more sensitive than calibration; if G1 fails, the
LoveDA warning is stated as a domain shift (rural/urban) and not a general sampling rule. Runner
`scripts/run_geo_sampling.sh`, results `results/geo/`.
