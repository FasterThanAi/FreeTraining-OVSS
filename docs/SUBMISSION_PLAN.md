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
