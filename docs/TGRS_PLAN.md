# TGRS plan (17 Dec 2026), from the final review `finalAstraReview_on_paper.md`

User's instruction (17 Dec): "understand completely ... plan properly, run correct manner and with no code bug or
mistake, monitor time to time the whole run, and then finish it." Each work package (WP) is pre-registered before it
runs (`prereg/predict_<name>.md`, Why / why-not table, closed results, gates, predictions, consequence), gets a CPU
self-test and a smoke run, and stops on any failed gate; every stop is root-caused before anything else.
One GPU job at a time. Disk is tight (7 GB free on 17 Dec): runners delete their own temporary checkpoints.

| order | WP | what | review priority | GPU estimate |
|---|---|---|---|---|
| 0 | PI | pair-isolated deferral, DLRSD rerun (C1) | — | 1.3 h (running) |
| 1 | A | text: stale statements ("best measured at 200"; "best on all five at 5" → among label-using arms; "equivalent" → "unresolved"); Table S12 networks (done) | 6A | CPU |
| 2 | SEED | 25 tiles: FT, LR, FTS, FTES, FS; seeds 1 (recorded) + 2 + 3 on draws 0-2; one declared seed schedule for the whole pipeline (SAM 3 adaptation AND student networks vary with the seed; FTS/FTES/FS share the students of a seed, disclosed); per-draw/per-seed scores, paired differences, interval over scenes jointly with draws and seeds; how often adaptation falls below the published-setting reference; land-cover and all-class; equivalence only with a pre-registered ±1.0 margin | 1 | ~3.3 days |
| 3 | CB | ConceptBank at equal labels: reproduction pilot (their LoVEDA setting) kept separate; then 25 tiles × 5 datasets × 3 draws, then 5 and 200; crop mining only from the permitted tiles, fixed rules for < 10 crops and absent classes, synonym-bank provenance, thresholds | 2 | pilot first; ~1-2 days (to be timed) |
| 4 | FSS | three controls: no-support at native resolution; no-support at FSS-SAM3's effective query size (actual dimensions reported); FSS-SAM3 as run | 5 | ~4 h |
| 5 | GEO | Vaihingen (16 training areas; Potsdam pools have only 2 orthophotos per draw): 25 tiles concentrated in one training area vs dispersed over areas, several source areas, fixed held-out evaluation areas; arms published reference, thresholds+scales, FS, FT, LR; class coverage and labelled area reported; per held-out scene | 3 | ~6-8 h |
| 6 | HELD | two more never-labelled partitions (real-class positions 0 and 2 mod 3; with the current 1 mod 3 every class is withheld once); FT and LR with deferral; three executions; U, Lab, H, per-class loss, harm after deferral | 4 | ~30-35 h |
| 7 | B/C | main-paper figures (25-tile paired effects with seed-aware intervals; accuracy vs cost; labelled vs never-labelled with deferral; concentrated vs dispersed); move threshold history and failed label-free routes to the supplement; artifact: coverage matrix, version info, scorer demo, checksums (public release is the authors' decision) | 6B, 6C | CPU |

Deferred (review): new preservation architectures, another mixing rule, rank / learning-rate sweeps, new budgets,
sparse-label or annotation-time benchmark. Wording: claims are about access to densely labelled tiles, not hours.

## Status (17 Dec 2026, 19:50)
- PI: DLRSD rerun running (C1 fix); 4 datasets done with G-rep exact.
- SEED: pre-registered (`prereg/predict_seeds3.md`), card self-tested and checked on real seed-1 records, runner queued
  (`~/logs/seeds3.log`), starts after PI. Group B tmp students (1.1 GB) deleted.
- CB: pre-registered (`prereg/predict_conceptbank_equal.md`); authors' code pinned 3c890c7, v0.2 RS bank downloaded
  (sha256 f41bdd88...); imports work in segov3; wrapper self-tested and support folders checked on real tiles; runner
  queued after SEED (`~/logs/cb_equal.log`).
- Next to prepare: FSS controls, GEO (Vaihingen), HELD (partitions 0 and 2 mod 3), then text/figures/artifact.

## Status (17 Dec 2026, 20:15)
- FSS controls: pre-registered (`prereg/predict_fss_controls.md`), `--mode small|empty` added to `fss_sam3.py` (recorded
  mode unchanged, self-test passes), card self-tested and checked on real records (FSA, P_A reproduce), runner queued
  after CB (`~/logs/fss_controls.log`). Queue: PI -> SEED -> CB -> FSS.
- GEO design facts (decided on metadata, before any run): Vaihingen train has 344 tiles in 16 areas; tiles per area
  30 (area13), 24 (areas 1, 3, 11, 15, 26, 28, 30), 20 (5, 7, 21, 23, 32), 16 (37), 15 (17, 34). Only one area holds
  25 tiles, so the budget is **24 tiles**: concentrated = 24 tiles of one area (8 eligible areas; 4 source areas by a
  fixed seeded rule; area13 takes a seeded 24 of its 30), dispersed = 24 tiles over all 16 areas (8 areas get 2;
  4 seeded repetitions). Evaluation fixed: draw 0's 300 validation tiles (17 val areas), per-area report.
  Needed: a tile-list override for the trainers (FT, LR, FS students, P_C fit) with its own gate; check that the
  calibration cache covers all 344 train tiles.
- HELD: partitions 0 and 2 mod 3 of the real classes (current = 1 mod 3); FT and LR U25 units with deferral, three
  executions; to be built on `sam3ft_anchor25` (FT U25) and `sam3ft_lora run-u25`.

## Code freeze while the queue runs (17 Dec 2026, 20:20)
The seed runner re-imports `sam3_finetune.py`, `sam3ft_fuse.py`, `sam3ft_lora.py` and `prompt_stageb.py` at every
step for ~3 days; ConceptBank and FSS runners import `bench_score.py`, `fss_sam3.py`, `prompt_stageb.py`,
`sam3_finetune.py`. These files are frozen in `~/fable-ovss` until the FSS runner has finished. GEO and HELD code is
built and tested in the worktree `~/fable-geo` (local branch `tgrs-geo`, never pushed) and merged into
`fable/research` only after the queue ends; their pre-registrations are committed before the merge.
Planned GEO code (worktree): `prompt_stageb.cal_subset` override from `SB_SUBSET_FILE` (key `ds|draw|n`, tiles must be
in the pool, G-override); Stage-B/C comparison gates in `sam3_finetune` and `sam3ft_fuse` skipped only under the
override (logged as not applicable); `SAM3FT_FUSE_FS_ONLY=1` in `sam3ft_fuse` (students + published fusion, no FT
halves); defaults unchanged (self-tests + a bit-identical smoke against a recorded unit before use).

## Status (17 Dec 2026, 23:40) — the whole GPU programme is queued
Queue (one job at a time, each waits for the previous): SEED (running, s2 d0 Potsdam) -> CB -> FSS -> GEO -> HELD.
- PI scored 20:08: Q1 ⛔ Q2 ✅ Q3 ⛔ (cause in `results/pair_iso/FAIL_CAUSE.md`); deferral stays the recommendation.
- GEO: pre-registered (`prereg/predict_geo_sampling.md`); selections written and P_C fitted on CPU
  (`~/fable_outputs/geo`); runner `~/fable-geo/scripts/run_geo_sampling.sh` queued (`~/logs/geo.log`).
- HELD: pre-registered (`prereg/predict_held_partitions.md`); runner `~/fable-geo/scripts/run_held.sh` queued
  (`~/logs/held.log`).
- GEO and HELD run from the worktree (branch `tgrs-geo`, commits 0be8d8b, b7c8b1f); after HELD: merge `tgrs-geo` into
  `fable/research`, copy `results/geo` and `results/held` from the worktree, commit, push.
- Then WP B/C: figures, supplement moves, artifact package, final paper rebuild.

## Paper item added 19 Dec
- Never-labelled section: deferral keeps every frozen never-labelled decision and can add more through scope
  (`results/defer_added/SUMMARY.md`): small on 12 of 14 class-units, DLRSD ship +4.58 IoU, UAVid vegetation −0.46.
  Macros from `results/defer_added/defer_added.json` at the final rewrite (WP B/C).

## GPU programme finished (21 Dec 2026, 15:14)
All five runs done and scored; every failed prediction has a cause file (no code fault in any scored run).
- SEED (`results/seeds3/`): E1 ✅ E2 ✅ E3 ⛔ E4 ✅ E5 ✅. Leader resolved on 4 of 5 (LR Potsdam, Vaihingen, DLRSD; FTES
  UAVid; LoveDA unresolved); `E3_FAIL_CAUSE.md`.
- CB (`results/cb_equal/`): G-repro 49.38 vs 49.4; B1 ✅ B2 ⛔ B3 ✅ B4 ✅. First launch stopped at the smoke step on our
  wrapper (model not moved to GPU; A1, `SMOKE_STOP_CAUSE.md`); `B2_FAIL_CAUSE.md` (gain needs the whole-split bank).
- FSS (`results/fss_controls/`): F1 ⛔ F2 ⛔; `FAIL_CAUSE.md` (FSM matches resolution, not the canvas squash; draw-0
  FSA − FSE descriptive).
- GEO (`results/geo/`): G1 ✅ G2 ⛔ G3 ✅ G4 ✅; `G2_FAIL_CAUSE.md`.
- HELD (`results/held/`): Q1 ✅ Q2 ✅ Q3 ✅ Q4 ⛔; `Q4_FAIL_CAUSE.md` (ρ = −0.94 between FT damage and deferral gain).
- Queue stall 20 Dec 19:00-19:05: HELD's wait matched the 17 Dec launch shell's command line (it named the GEO
  runner); that shell ended, runner unaffected. Our launch fault, ~5 min lost.
- `tgrs-geo` merged into `fable/research` 21 Dec; all ten touched scripts' self-tests pass after the merge. Code freeze
  lifted.
Next: WP B/C (paper text, figures, supplement moves, artifact package, final rebuild).

## WP B/C done (21 Dec 2026)
- Figures (`scripts/fig_tgrs.py`, self-test; palette validated, markers as second encoding): main Fig. seed25 (25-tile
  paired effects, scenes x seeds intervals), main Fig. tradeoff (labelled vs never-labelled IoU, deferral arrows, three
  partitions); supplement Fig. s_geo (concentrated vs dispersed). Accuracy-vs-cost figure skipped: the cost table
  already carries it.
- Moved to the supplement: legend swap and UAVid definitions (new Sec. s_spec); label-free routes compressed to one
  sentence pointing to s_nolabels; the threshold condition stays as one main paragraph (it motivates the labels).
- Benchmark package: ConceptBank arm added (27 arrays, 0 existing arrays changed, CB scores equal the card);
  BASELINES.md regenerated; README coverage updated. All six macro generators' checks pass; regenerating them changed
  no number. Main 13 pp, supplement 25 pp, abstract 239 words.
- Not done (authors' decisions): anonymised copy, public release, venue page-length check.
- Theory track (fixed budgets, multiclass) deferred: separate paper, not needed for this submission.

## Full read-through and corrections (22 Dec 2026)
Read end to end: PROJECT_HISTORY, DECISIONS, this plan, main text and supplement as rendered. Corrected:
- Wrong: seed-figure caption ("every arm is above": the fused fine-tune's interval contains zero on Potsdam and DLRSD);
  "retrained every adapted arm" (FTE and fused LoRA were not); "all stay far below 25 tiles" (dropped the tree-model
  exception, +8.44 on Potsdam); "per-tile results of every arm" (textual inversion is not in the package); "each run
  reproduces a number exactly" (retraining gates have tolerances); supplement pointer to Sec. IX (is VII).
- Untrue: "an anonymised copy for review" removed.
- Stale: "which we did not separate" (the placement control does); "was not separated" (the canvas controls do); the bold
  advice in the unlabelled section (deferral added); wording that spoke of earlier reviews.
- Omitted and now reported: the specification after fine-tuning (predict_spec_ft, F1 F2 F3 F5 F6 ⛔: 25 tiles absorb it;
  Sec. IV, supplement S14, failed list) and pair-isolated deferral (Q1 Q3 ⛔, failed list).
- Added: supplement tables for the seed study, ConceptBank, canvas controls, never-labelled partitions and the
  specification (generated by make_tgrs_macros.py); ConceptBank described as a use (the thirteenth; thresholds alone are
  the unit-scale case of the tuned rule); RSKT-Seg cited (AAAI 40(8) 5982-5991, read 22 Dec).
Main 13 pp, supplement 27 pp, abstract 239 words. Open, for the authors: page charges (13 pp), release date, final approval.
