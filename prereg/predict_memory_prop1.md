# Pre-registration: map-scale label propagation, phase 1 (in-area labels at 5 and 25 tiles)

**Written 1 Dec 2026, before `scripts/memory_prop1.py prop` or `ft` has touched a GPU.** The commit hash is the
timestamp. Phase 0 (`prereg/predict_memory_prop.md`, scored `d974f1b`, reading `results/memory_prop/READING.md`):
Q1 ✅ (one labelled tile helps the next tile: Potsdam +7.00, Vaihingen +3.61, LoveDA +5.24 n.s.), Q4 ⛔ (the gain
decays: at two and three tiles it is gone, on LoveDA negative). User's go-ahead 1 Dec ("yes start"). No expectation
about the outcome is written here; the bars decide.

## 1. Why

Phase 0 measured propagation from one labelled tile against the published model. The question that matters for the
equal-label study is whether it adds anything to the best measured use of the same labels: SAM 3 fine-tuned on them.
Phase 1 therefore draws the labelled tiles **inside** the evaluated map (labels must come from the area being mapped,
G3 and the fine-tune region run), trains the fine-tune on exactly those tiles, and measures propagation alone and on
top of the fine-tune, next to the labelled tiles and over the whole map.

| choice | why | alternative not taken, and its status |
|---|---|---|
| radius one tile, four directions (E, S, W, N) | the only geometry with a measured gain in phase 0 (Q1 ✅, Q4 ⛔) | radius 2–3: measured to decay or harm (phase 0); diagonals: never measured |
| a target reached from several labelled tiles takes, per pixel, the most confident path (largest max logit) | uses every labelled neighbour, no fitting | first path in a fixed order: arbitrary (argued) |
| propagation overrides only claimed pixels (largest logit > 0) | phase 0's TP rule, unchanged | any threshold fitted on labels: a new parameter (rejected) |
| FT = the recorded recipe (`sam3_finetune.train_ft`, 250 steps, tau refitted on the n tiles) | the strongest single use of n tiles measured (F1 ⛔ for the fused model, F3/F4 ✅) | FTS (fine-tuned halves + students): adds two half fine-tunes and two students per unit, about 15 GPU-hours more, so the run would pass a day; left for a phase 2 that needs approval (argued, untested) |
| labelled tiles drawn at random inside the evaluated split, 3 draws, L_5 = the first 5 of L_25 | the in-area protocol; nested budgets as Stage B | the recorded calibration split: on Potsdam and Vaihingen it is a different area, so nothing is adjacent (rejected) |
| whole-map score from all targets plus a 200-tile sample of the rest, scaled by rest / sample | arms differ only on targets; scoring every tile with every fine-tune would cost ~4× more | every tile: exact but ~4× the scoring time (argued) |
| scored on the recorded grid (stride 2) with the segmentor's own decision rule | the protocol of every recorded fine-tune number | full resolution: not the recorded protocol |

## 2. Closed results that could predict failure

1. Phase 0 Q4 ⛔: propagated labels decay with distance. **What is different:** radius one tile only.
2. The fine-tune already learns from the same tiles (F3: +5.39 to +7.49 over both levers at 25 tiles); next to a
   labelled tile it may already be right where the memory would help. This is what M1 measures; it is not a closed
   result about propagation.

## 3. Design

- **Data:** Potsdam, Vaihingen (tile boxes from names), LoveDA (layout, placed tiles only). Per dataset and draw
  (seeded by draw and dataset): L_25 drawn from all placed tiles; L_5 = its first 5.
- **Targets A_n:** unlabelled tiles whose box is exactly one tile E/S/W/N of a tile in L_n. **Rest:** all other
  unlabelled tiles; **R_n:** a random sample of 200 of them (seeded), weight = |rest| / |R_n|.
- **Propagation:** for every (labelled tile, direction) with a target, frames = [labelled tile, half-shifted crop,
  target] through SAM 3's frozen tracker exactly as phase 0 (`memory_prop.make_track`), the labelled tile's
  ground-truth masks as frame-0 prompts. Stored on the grid: decision and largest logit.
- **Arms on each evaluated tile (A_n and R_n):** P = published (tau as recorded); PR = propagated where claimed on
  targets, P elsewhere; FT = fine-tuned on L_n, its tau refitted on L_n; FTPR = propagated where claimed on targets,
  FT elsewhere.
- **Metrics:** land-cover mIoU (catch-all excluded) and full mIoU from pooled confusions, three draws pooled.
  "Targets": A only; "whole map": A + weight × R. Intervals: 95% bootstrap over areas (1000 resamples).

## 4. Gates

| gate | check |
|---|---|
| G-cpu | `memory_prop1.py selftest` and `memory_prop.py selftest` pass. Mutation check 1 Dec: nine injected bugs (claim threshold, least-confident path, FTPR falling back to P, labelled tiles counted as targets, weight on targets, shift axes swapped two ways, targets two tiles away, budgets not nested) each make it fail |
| G-load, G-self | as phase 0 (tracker weights load exactly; frame-0 reproduction ≥ 95 land-cover mIoU) |
| G-geom | every path is a half-overlap walk whose last frame is the target tile's box |
| G-init, G-restore | the published path reproduces the recorded cache on 5 evaluation tiles before training and after every restore (`sam3_finetune.gate_init`); weights restored bit for bit |
| G-P | on the first 3 tiles the grid decision rule equals the segmentor's own decision (agreement ≥ 0.999) |
| G-loss | the fine-tune's training loss falls |
| G-sub, G-gt | the record's classes, catch-all and grid match the plan; every decision has the ground truth's shape |

## 5. Predictions (fixed now)

| id | prediction | bar |
|---|---|---|
| M1 ⭐ | propagation adds to the fine-tune where it acts: FTPR − FT on targets, n = 25, land-cover | > 0 with interval above 0, on ≥ 2 of 3 |
| M2 | the same at n = 5 | > 0 with interval above 0, on ≥ 2 of 3 |
| M3 | a training-free use of 5 tiles shows over the whole map: PR − P, n = 5 | > 0 with interval above 0, on ≥ 2 of 3 |
| M4 | it shows at map scale on top of the fine-tune: FTPR − FT over the whole map, n = 25 | > 0 with interval above 0, on ≥ 2 of 3 |
| M5 | safety: FTPR − FT on targets at n = 5 and 25, land-cover and full | not below −1.0 on any dataset |

Descriptive: PR − FT and FT − P (targets and whole map), claimed share, share of the map that is a target, cost.

## 6. Branches (fixed now)

- **M1 ✅ and M4 ✅:** propagation is a training-free addition to the fine-tune in the mapped area: a paragraph in the
  equal-label paper (generated macros); a phase 2 with FTS and more budgets needs its own pre-registration and,
  above a day, the user's approval.
- **M1 ✅, M4 ⛔:** a local gain, too diluted to matter at map scale; reported as such, no method claim.
- **M1 ⛔:** the fine-tune already carries what the memory carries next to a labelled tile; root-cause check first,
  then a measured negative.

## 7. Budget and run

From recorded timings (`results/sam3ft/sam3ft.json`: 1.34 / 1.37 / 2.24 s per training step, 0.70 / 0.67 / 1.06 s
per scored tile; phase 0: 0.47–0.49 s per tracked frame): per draw about 1085 scored tiles and two 250-step fine-tunes,
so ~24 / 23 / 38 min per draw for Potsdam / Vaihingen / LoveDA, ~4.3 h for the fine-tune stage; propagation ~0.5 h.
**Total ≈ 5 GPU-hours; the runner stops with ASK_USER at 10 h.** Outputs `~/fable_outputs/memory_prop1/`, results
`results/memory_prop/SCORECARD_phase1.md`, log `~/logs/memory_prop1.log`.

    nohup bash scripts/run_memory_prop1.sh > ~/logs/memory_prop1.log 2>&1 &
