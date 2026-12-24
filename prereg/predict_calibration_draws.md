# Prices with calibration-draw uncertainty, and LoveDA with spatial units — pre-registration (2 Nov 2026)

**Why.** Two points of the second external review (ChatGPT v2):
- concern 1: the price intervals resample evaluation scenes given three fixed calibration draws, so they omit
  the uncertainty of which tiles were labelled;
- concern 3: LoveDA's "scenes" are blocks of 100 consecutive ids.

`prereg/predict_loveda_blocks.md`, scored today (`results/loveda_blocks/check.md`), found:
- the ids are **not** spatial: 12% of adjacent val tiles share an id block, against 6% under random blocks;
- 36% of evaluation tiles touch a calibration tile, the same as a random 200-tile split.

So every LoveDA calibration draw so far is in effect a random tile split, and every LoveDA "scene-unit" interval
uses a non-spatial unit. This pre-registration fixes both before any number is computed. It is CPU only and
reuses the recorded caches.

## Arms

| arm | datasets | calibration draws | bootstrap |
|---|---|---|---|
| **N** (nested) | all five, ConInfer at batch 50 on LoveDA and Potsdam (as in Table II) | **10** per dataset: seeds 0–2 are the recorded draws (digests and V1 gates checked), seeds 3–9 are new draws with the same rule | 400 resamples; each resample draws 10 calibration draws with replacement AND resamples evaluation scenes within each |
| **S-block** | LoveDA | 10 new draws, group-disjoint over **4×4-tile blocks of the reassembled layout** (`results/loveda_blocks/scene_map_block4.json`) | nested, scenes = the same 4×4 blocks |
| **S-comp** | LoveDA | 10 new draws, group-disjoint over **reassembled components** (11 hold val tiles; calibration from the first components drawn, the rest of a partly used component excluded from evaluation) | nested, scenes = 4×4 blocks |
| **R** (resolvability) | LoveDA | none (rung A, all tiles) | delete-one jackknife over the 4×4 blocks, as `resolve_test.py` |

Tiles the reassembly could not place (5 of 1669) are their own block and component. Scene rules are otherwise
as recorded (Potsdam source image, Vaihingen area, UAVid flight, DLRSD image). Everything else, including the
grid, the 20 subsets per n, lever 1, `--objective real` and the LEV definition, is exactly
`prereg/predict_label_value*.md` and `prereg/predict_price_robustness.md`.

## Predictions

Reference values (Table II, 3 draws, conditional bootstrap):
- 17 of 22 positive steps ≤ 200 tiles;
- median 5 over the reachable steps, 9 over all 22 (97.5th percentile 29);
- the newer method ahead at equal budget on 19 of 22.

| | prediction | bar |
|---|---|---|
| ⭐ **N1** | the headline survives calibration-draw uncertainty: arm N, pooled median over all 22 positive steps | point ≤ 15 and nested 97.5th pct ≤ 50 |
| N2 | prices are stable with more draws: steps ≤ 200 under arm N | ≥ 15 of 22 |
| N3 | nested intervals are wider than conditional ones | median ratio of interval widths (nested / conditional, finite intervals) ≥ 1.2 |
| N4 | the equal-budget gap survives: newer ahead at n = 200 with nested interval > 0 | ≥ 15 of 22 |
| ⭐ **S1** | LoveDA prices do not depend on the leaky split: under S-block, LoveDA's positive steps ≤ 200 | ≥ 4 of 5, and median of the reachable ≤ 2 × the arm-N LoveDA median |
| S2 | same under S-comp (region-disjoint calibration) | ≥ 3 of 5 ≤ 200 |
| S3 | LoveDA DEFF of SegEarth-OV3 under 4×4 spatial blocks | ≥ 2 |
| S4 | LoveDA steps significant at the tile unit but not at the spatial-block unit, against the id-block count | differs by ≤ 2 |

## Branches

- **N1 ✅** → the paper's price intervals are replaced by nested ones; the headline wording stands.
- **N1 ⛔** → the headline is restated as conditional on the draws, with the nested numbers beside it.
- **S1 ✅** → LoveDA prices stand; the split is described as tile-random (id blocks are not spatial), with S-block
  as the spatially disjoint check.
- **S1 ⛔** → LoveDA prices in Table II are replaced by S-block prices, and the leak is reported as a finding:
  a random tile split makes labels look cheaper.
- **S3 / S4** → LoveDA's DEFF and resolvability numbers are replaced by the spatial-block ones whatever they are.
  The id-block numbers are kept only as a recorded sensitivity row.

Runner `scripts/run_calibration_draws.sh`, scorer `scripts/calib_draws_score.py`, results `results/calib_draws/`.

## Amendment A1 (2 Nov, before any arm was run): LoveDA pair intervals

The LoveDA equal-calibration pair intervals (`results/b50_trainsplit/pair_loveda_*`, `results/audit_wave2/rsclip_loveda*`)
also used id blocks as the scene unit. Their per-tile runs are in the repository (`results/audit_wave2/runs/loveda_*`),
so they are re-scored with `audit_wave2.py pair --stats-scene-map results/loveda_blocks/scene_map_block4.json`. Only
the unit changes. The draws stay the recorded ones and are still tile-random. Output `results/calib_draws/pairs_loveda/`.

| | prediction | bar |
|---|---|---|
| P1 | every LoveDA pair keeps its rung-C verdict (resolved / not resolved, wave-2 rule) under spatial blocks | 4 of 4 pairs |

## Amendment A2 (2 Nov, after scoring): two missing inputs, no setting changed

LoveDA's ConInfer caches (batch 50 and batch 8) had been deleted before the run, so arm N, S-block and S-comp priced
4 of LoveDA's 5 positive steps and arm R could not re-score the batch-8 ConInfer step.
- **R / S4:** that step is re-scored from the stored eqcal runs (`results/audit_wave2/runs/loveda_*.npz`, per-tile
  rung-A confusions) by `scripts/resolve_from_runs.py`, gated on reproducing the recorded id-block cell exactly.
- **N, S-block, S-comp:** ConInfer at batch 50 is re-cached histogram-only (`scripts/run_calib_draws_coninfer.sh`),
  gated on the recorded 39.79 and on label_value's V1 gate for the three recorded draws; the three LoveDA arms are
  re-run with exactly the settings above. The bars and branches stay as written; S1 and S2 are re-scored on 5 steps.

## Amendment A3 (3 Nov, before the run): convergence of arm N at 2,000 resamples

Third external review (ChatGPT v3, D.2): 400 resamples give coarse 95% tails. `scripts/stat_checks.py` bounds the
Monte Carlo error from the stored 400 (3 of 22 endpoints could change side of the budget; pooled-median 97.5th
percentile 21–30). Arm N is re-run with `--boot 2000` and nothing else changed (`scripts/run_boot2000.sh`, output
`results/calib_draws_b2000/`; the 400-resample files stay as they are). The point prices do not depend on B.

| | prediction | bar |
|---|---|---|
| B1 | every point price is identical to arm N at 400 | 22 of 22 |
| B2 | each interval endpoint at 2000 lies inside the stat_checks range of its 400-resample endpoint | ≥ 40 of 44 endpoints |
| B3 | the headline is unchanged: pooled-median 97.5th percentile ≤ 50, ahead at equal budget | ≤ 50; 19 of 22 |

Branch: B1–B3 ✅ → the paper's intervals stay at 400, with the 2000-resample check reported beside them; B2 ⛔ →
the 2000-resample intervals replace the 400 ones in Table II and every derived count is re-read.
