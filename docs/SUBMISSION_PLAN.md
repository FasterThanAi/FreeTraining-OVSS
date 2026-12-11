# Submission plan: the seven fixes from the 4 Dec self-review of the equal-label paper

Written 4 Dec 2026 before any of the work below. The self-review (session of 4 Dec) scored the paper "major revision"
for a remote-sensing journal and listed seven fixes. This file fixes their order, cost and stop rules. Every run is
pre-registered under `prereg/` before it starts; gates are hard stops; every failure gets a root cause.

## Order and why

Items that need the GPU (2, 3, 7) are the long pole, so they are pre-registered and queued first, one job at a time.
CPU items (4, 1, 5) run while the GPU works. The writing pass (6) and the reframing of the paper's text (1) come last,
when every number exists; writing before then would be rewritten.

| step | item | what | compute | status |
|---|---|---|---|---|
| 0 | 4 | Yan's text predictor on our never-labelled classes (`prereg/predict_yan_sc.md`) | CPU, < 1 h | done 4 Dec: Y1 ⛔ Y2 ⛔ Y3 ⛔ Y4 ✅ |
| 1 | 2 | deeper fine-tune (top 8 ViT blocks) fused with the small network at 25 tiles, FTES (`prereg/predict_sam3ft_ftes.md`) | GPU ~16-19 h | running from 4 Dec 06:04 (`run_sam3ft_ftes.sh`, log `~/logs/sam3ft_ftes.log`, budget 26 h) |
| 2 | 3a | low-rank adaptation (LoRA) at 25 tiles, all classes labelled and the never-labelled unit (`prereg/predict_sam3ft_lora.md`) | GPU ~17-20 h | queued after FTES (`run_sam3ft_lora.sh`, log `~/logs/sam3ft_lora.log`, budget 22 h) |
| 3 | 3b | a released example-image method on our tiles: FSS-SAM3 (Tsai et al., code `WongKinYiu/FSS-SAM3`) (`prereg/predict_fss_sam3.md`) | GPU ~6-10 h; no new env (vendored SAM 3 has the prompt API) | queued after LoRA (`run_fss_sam3.sh`, log `~/logs/fss_sam3.log`, budget 14 h) |
| 4 | 7 | OpenEarthMap as a sixth dataset, core arms at 25 tiles (`prereg/predict_oem_equal.md`) | GPU ~10-15 h; caches ~4 GB at stride 2 | queued after FSS-SAM3 (`run_oem_equal.sh`, log `~/logs/oem_equal.log`, budget 24 h; outputs `~/fable_outputs/oem`; mixed tile sizes handled by declared crop padding) |
| 5 | 1 | benchmark release package: splits, tile lists, baseline scripts, `BENCHMARK.md` (publication is the authors' decision) | CPU | done 4 Dec (`benchmark/`, gates gtcheck and repcheck PASS); arms of the running jobs added when scored |
| 6 | 5 | timed labelling study: protocol, timing tool, analysis script (the labelling itself needs people) | CPU + annotators | tool, sessions and scoring ready (`tools/label_timer/index.html`, `~/label_study/`, `prereg/predict_label_time.md`); waiting for the two annotators |
| 7 | 6, 1 | writing pass and reframing as an equal-label benchmark; macros; both PDFs; re-review against the seven points | CPU | |

Total GPU ~50-65 h, more than one day: the user's approval is needed before the queue starts (machine rule).
Disk: 9.9 GB free on 4 Dec; a new environment (step 3) and OpenEarthMap caches (step 4) need more. Nothing in
`~/outputs` is deleted without the user's approval.

## What this plan cannot promise

- A timed labelling study needs human annotators; the code and protocol can be ready, the times cannot be invented.
- Public release of code and tiles is the authors' decision.
- Pre-registered predictions may fail. A failed prediction is reported, and may change the paper's recommendation;
  that is not a reason to re-run until it passes.
- No plan can guarantee that reviewers will ask for nothing else. The target is that every point of the 4 Dec
  review is answered by a measurement or a stated, analysed limitation.

## Queue notes (4 Dec)

- Each runner waits with `pgrep -f` on the earlier runners' names and then on any compute process. The shells that
  launch a runner stay alive while it runs, so a launch command must not contain another runner's name. The first FSS
  launch did (a `sed` line), and its runner would have waited on its own parent; it was stopped while still waiting
  (no work done) and relaunched from a clean command line (06:15).
- `~/.cache/uv` was cleared with the user's approval; it freed 0.2 GB, not 15 GB (its files are hard-linked into
  environments). 11 GB free on 4 Dec.

## State on 4 Dec, 07:00, and what remains

Done (CPU): Yan test scored and in both papers as concurrent and independent work (supplement Sec. "Does the name
predict…"); Biderman et al. read (`docs/PRIOR_ART_LORA.md`) and in the bib; benchmark package (`benchmark/`, gates
PASS); labelling tool, sessions and scorer (`~/label_study/`); failed predictions moved to the supplement; release
section updated; macro generator `scripts/make_submission_macros.py` (Yan macros; the others appear when scored).

GPU queue (one job at a time, each waits for the previous): FTES (running) → LoRA → FSS-SAM3 → OEM → example maps
(`run_qual_ft.sh`). Expected end: about 3 days from 4 Dec 06:04 if no gate stops.

Final writing pass, in this order, once the queue is done (every number from macros):
1. `python scripts/make_submission_macros.py` (extend it for LoRA L1-L4 and FSS V1-V3 using their JSON keys, with
   `--check` cells from their scorecards); `bench_score.py arms` + `baselines` to add FTES, LR, FSA to `benchmark/`.
2. Main table `tab:ladder`: add FTE/FTES, LoRA and FSS columns or rows at 25 tiles; OEM as a sixth dataset row (25
   tiles only); move `tab:head` to the supplement (one main table + the label curve).
3. Example maps: `fig_qual_main.png` into Sec. "Results at Equal Labels" (one row per dataset), `fig_qual_ft.png`
   into the supplement next to `fig_qual.png`.
4. Recommendation and abstract: restate with the FTES rule (`prereg/predict_sam3ft_ftes.md`) and the LoRA
   consequence (`prereg/predict_sam3ft_lora.md` §4); "on five of six datasets" if OEM fails O1/O2.
5. Limitations: replace "the deeper fine-tune was not fused", "visual-support methods were not run" and "we measured
   no annotation time" with the measured results (labelling times only if both annotators finished; else keep it as
   a stated limitation with the tool released).
6. Reframe: title/abstract/contributions name the benchmark (splits, arms, scorer) as contribution (1).
7. Rebuild both PDFs; CLAUDE.md §6 entry; re-review against the seven points; report failed predictions as failed.

## Disk clean-up (6 Dec, user's choice)

Deleted, with the user's approval (all scored; the numbers live in committed results files): `~/outputs/` rskt,
procsam3_potsdam, procsam3_loveda_full, segearthov_potsdam, coninfer_potsdam_full, coninfer_potsdam_b50, coninfer_oem,
potsdam_ctx_full, vaihingen_ctx_full, vaihingen_train_ctx_full; `~/fable_outputs/` clip_full, joint, concept_bank,
combiner, zero. Also pip caches and unused conda tarballs. Free space 3.9 → 74 GB. Re-checking any of those audits
now means rebuilding its cache on the GPU first. Kept: every SegEarth-OV3 cache the equal-label arms and the benchmark
read (LoveDA, Potsdam, Vaihingen, UAVid, DLRSD, OpenEarthMap), Stage B/C, the fine-tune and LoRA records.

## State on 6 Dec, 23:00: all seven items done except the labelling times

1 benchmark ✅ (12 arms, gates PASS) · 2 FTES ✅ · 3 LoRA ✅ + LRS ✅ (added on the user's request), FSS-SAM3 ✅ ·
4 Yan ✅ · 5 labelling study: tool and tiles ready, needs the two annotators, then `scripts/label_time.py score` and a
macro hook · 6 writing pass ✅ (one main table + label curve, example maps in main, failed predictions and tab:head in
the supplement, abstract 249 words) · 7 OpenEarthMap ✅. Every number from macros (`--check` PASS for ft, submission).

## Labelling study: ready, waiting for the two annotators (7 Dec)

Verified 7 Dec, all on the real study tiles: self-test PASS; the tool in headless Chrome 11/11; a scorer dry run in a
scratch copy (fake times, deleted afterwards) reads every tile and label file; exports rebuilt from the benchmark's own
labels in the tool's format score 100.0 agreement and 100 % point accuracy on all five datasets for both annotators
(class numbering of tool and labels agree); backups in `exports/` are not double-counted; progress is stored per
annotator, so both can share one browser. README now states the tasks, a rough time guess (3-7 h each, not measured)
and how to split sittings. Macro hook for `label_time.json` in `make_submission_macros.py` (tested on the dry-run file).
After both finish: `label_time.py score` → `make_submission_macros.py` → replace the limitation "we measured no
annotation time" in main.tex and add a supplement section with T1-T3 and the per-dataset table; rebuild both PDFs.

## Labelling study dropped (11 Dec, user's decision)

The user decided not to run the timed labelling study. The paper keeps the limitation "we measured no annotation
time" with its mitigation (the timed tool and the study tiles are released); the pre-registration stays in `prereg/`
unrun, and no time number is claimed anywhere.
