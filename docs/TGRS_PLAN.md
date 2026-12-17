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
