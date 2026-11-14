# Pre-registration: revision analyses on stored results (CPU) — leakage, abstention, intervals, label effort

Written 14 Nov 2026, before any of these numbers was computed. Branch `fable/research`. CPU only; no model is run
and nothing is trained. Script `scripts/revision_cpu.py`, results `results/revision_cpu/`. Plan:
`docs/REVISION_PLAN.md`. The analyses answer an external review of the equal-label paper (W1, W3, W4, W5, W6).

## 1. Why

1. **W1, leakage (LoveDA).** Our 2 Nov check (`results/loveda_blocks/check.md`) found that LoveDA's id groups are not
   spatial: 36% of evaluation tiles touch a calibration tile. Labelled tiles next to evaluation tiles may favour the
   arms that learn appearance (the network) over those that fit a decision rule. Potsdam (other orthophotos),
   Vaihingen and UAVid (train vs val split) are already scene-disjoint; DLRSD images are separate scenes.
2. **W3, abstention.** Land-cover mIoU rises when a wrongly labelled pixel goes to the catch-all. A fused rule that
   labels fewer pixels could gain this way. We test whether the fused model's lead over the tuned model survives at
   equal coverage.
3. **W4, intervals.** Table II (ladder) and the all-class table have no intervals; the textual-inversion comparison
   has no paired interval; draws are pooled, not resampled.
4. **W6, effort.** Tiles differ in size and content between datasets; the paper reports tiles only.

## 2. Closed results that bear on this

Predict failure of R1 (leakage matters on LoveDA): calibration draws S2 ⛔ (calibration from whole other LoveDA
regions put 3 of 5 published steps above 200 tiles: labels from elsewhere in LoveDA are worth less).
Predict that R1 holds: tile selection S5 (spreading the 25 tiles over scenes changed LoveDA by −0.12).
Predict that R2 holds: Stage C's all-class mIoU (catch-all included) agrees with land-cover for fused − tuned at
25 tiles on 5 of 5 (+1.55 to +5.56). Fewer than two closed results predict failure of any starred prediction.

## 3. Data (all recorded, nothing recomputed by a model)

Per-tile confusions on Stage B's 300 evaluation tiles per draw (UAVid 70): published (P_A) and tuned (P_C_n,
n = 5, 25, 50, 100, 200) from `~/outputs/promptb/pub_*`; learned words (L_B) from `~/outputs/promptb/L_*`; network
alone (SS) and fused (FS) from `~/outputs/promptc/C_*` (n = 5, 25, 200); textual inversion (H_A) and its own
zero-label score (Z_A) from `~/fable_outputs/heo/*` (LoveDA, Potsdam, Vaihingen; n = 5, 25), restricted to the
same 300 tiles. Score histograms of the evaluation tiles are rebuilt from the recorded SegEarth-OV3 caches (for R2).
Labelled tiles per budget: `params[n].cal` of the Stage B record (the nested subsets every arm used).

## 4. Analyses and definitions (fixed now)

**R1 LoveDA leakage.** Layout: `results/context_check/loveda_map.json` (component, gx, gy per tile).
- *Clean (primary):* an evaluation tile is clean for budget n if no labelled tile of that budget lies in its
  8-neighbourhood (same component, |Δgx| ≤ 1 and |Δgy| ≤ 1). Unplaced tiles are not clean.
- *Block-clean (secondary):* the tile's 4×4 spatial block (`results/loveda_blocks/scene_map_block4.json`) holds
  no labelled tile of that budget.
- Every LoveDA arm difference of Table II is recomputed on the clean tiles (scene intervals over spatial blocks).

**R2 abstention.** Coverage = share of labelled real-class pixels given a real class (not the catch-all).
- Coverage of every arm at every budget.
- Risk–coverage curves: zero-label SAM 3 with one global threshold τ ∈ {0, 0.01, …, 0.99}; tuned SAM 3 at
  n = 5, 25, 200 with every class threshold shifted by δ ∈ {−0.50, −0.49, …, +0.50} (clipped to [0, 1]).
- *Matched coverage:* for each draw, δ* is the grid point whose tuned coverage is nearest the fused model's
  coverage; FS − P_C(δ*) with a scene interval. *Hindsight abstention:* FS − max_δ P_C(δ), δ chosen on the
  evaluation tiles (this favours the tuned model).

**R3 intervals.** 95% scene-bootstrap intervals (1000 resamples, paired, draws averaged; Stage B's `diff_ci`) for
every cell of Table II (arm − zero-label) and of the all-class table. A two-level bootstrap (2000 resamples: draws
with replacement, then a scene resample within each drawn draw) for FS − P_C, FS − SS and FS − L_B at 25 and 200.
Sign count of FS − P_C over the 15 dataset-draws. Paired interval for the textual-inversion comparison
(FS − P_A) − (H_A − Z_A) on the same tiles. Standard deviation over draws for every Table II cell.

**R4 effort.** Per dataset and budget (mean of three draws): labelled pixels (ground truth > 0, on the label grid
of the recorded cache), labelled share of the tile, distinct scenes, distinct real classes present, mean classes
per tile. No annotation time was measured; none is claimed.

## 5. Gates (hard stops)

- G-arm: every arm summed over tiles reproduces `results/promptc/stagec.json` (P_A, P_C, SS, FS, L_B land-cover
  at every budget) and `results/heo/heo.json` (H_A, Z_A on the 300 tiles) within 1e-6.
- G-hist: the rebuilt histograms give P_A exactly at the published τ, and P_C_n exactly at δ = 0, tile by tile.
- G-map: every LoveDA labelled tile and at least 99% of evaluation tiles are placed in the layout.
- G-ci: our interval for FS − P_C at 25 equals `stagec.json`'s within 1e-6.
- CPU self-test passes (`REVISION-CPU-SELFTEST PASS`).

## 6. Predictions

- **R1a ⭐** LoveDA, 25 tiles, clean tiles: FS − P_C ≥ +1.0 with its interval above 0.
- **R1b** LoveDA: |(FS − P_C)_clean − (FS − P_C)_all| ≤ 1.0 at 25 and at 200.
- **R1c** LoveDA: the network gains more from neighbouring labels than the tuned rule:
  (SS − P_A)_all − (SS − P_A)_clean > (P_C − P_A)_all − (P_C − P_A)_clean at 25 and at 200.
- **R1d** No LoveDA Table II gain of size ≥ 1.0 changes sign on clean tiles (25 and 200).
- **R2a ⭐** At 25 tiles the fused model does not label fewer pixels: coverage(FS) ≥ coverage(P_C) − 1.0 point on
  ≥ 4 of 5.
- **R2b ⭐** At 25 tiles, FS − P_C(δ*) ≥ +1.0 with its interval above 0 on ≥ 4 of 5.
- **R2c** At 25 tiles, FS − max_δ P_C(δ) > 0 on ≥ 4 of 5.
- **R2d** Abstention can raise land-cover mIoU: the zero-label curve's maximum over τ exceeds its value at τ = 0
  (no abstention) on ≥ 4 of 5.
- **R3a** All-class FS − P_C at 25 has its interval above 0 on ≥ 4 of 5.
- **R3b ⭐** Two-level interval of FS − P_C at 25 above 0 on ≥ 4 of 5.
- **R3c** FS > P_C at 25 on ≥ 13 of 15 dataset-draws.
- **R3d** (FS − P_A) − (H_A − Z_A) at 25 has its interval above 0 on ≥ 2 of 3.

My expectation, stated so it can be wrong: R1a holds, R1b holds, R1c holds, R1d holds; R2a holds on 4 of 5, R2b
holds, R2c holds on 3 or 4, R2d holds; R3a–R3c hold; R3d holds on LoveDA and Potsdam and fails on Vaihingen.

## 7. Branches

- R1a ⛔: the paper states that the LoveDA 25-tile headline does not survive a leakage-free evaluation, and the
  LoveDA cells of every claim are reported on clean tiles. R1a ✅: the paper reports both and the region-disjoint
  run (G3) decides the stronger claim.
- R2a or R2b ⛔: the paper says the fused lead is partly abstention and gives the matched-coverage numbers beside
  every 25-tile claim.
- R3b ⛔: the 25-tile claim is weakened to the draws we ran.
- R3d ⛔ on a dataset: the textual-inversion sentence names that dataset as "not distinguishable".
- A gate fails: the run stops; nothing is reported from it.

## 8. Limits

LoveDA's layout is a reassembly (1664 of 1669 val tiles placed). Coverage-matched comparison uses the tuned
model's one-parameter shift, not every possible abstention rule. Two-level bootstrap over three draws is coarse.
Effort is pixels and scenes, not time.

## 9. Commands

```
python scripts/revision_cpu.py selftest
python scripts/revision_cpu.py run --out ~/fable_outputs/revision_cpu
python scripts/revision_cpu.py card --dir ~/fable_outputs/revision_cpu --md results/revision_cpu/SCORECARD.md --json results/revision_cpu/revision_cpu.json
```

## Amendment A1 (14 Nov 2026; before any LoveDA, Potsdam, Vaihingen or DLRSD result was written)

The first run stopped at G-map: LoveDA labelled tile `3597` is one of the 5 val tiles the layout could not place
(`2617, 2872, 3518, 3597, 4108`). UAVid had finished (it has no R1); nothing else was written. Measured before any R1
number: unplaced labelled tiles occur only at 50, 100 and 200 tiles (draw 0: `3518` at 100, `3518, 3597` at 200;
draw 1: `3597` at 50 and 100, `2617, 3518, 3597` at 200; draw 2: none). **No labelled tile at 5 or 25 is unplaced,
so R1a is untouched.** I had checked that evaluation tiles were placed, not labelled tiles.

Changed, fixed now:
- G-map: every labelled tile at 5 and 25 is placed, and at most 2% of the labelled tiles at any budget are unplaced
  (else stop); at least 99% of evaluation tiles are placed (unchanged).
- An unplaced labelled tile has no known neighbours; it is left out of the 8-neighbourhood rule. Each such tile
  can make at most 8 evaluation tiles wrongly "clean"; the card reports the count per draw and budget. In the
  block-clean rule an unplaced tile is its own block (`u<id>` in the block map), so that rule is unchanged.
- Nothing else changes.
