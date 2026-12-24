# Handoff for a new research session (written 10 Nov 2026)

This file briefs a new Claude Code session that takes over the research. Read it first, then `CLAUDE.md`.
Everything below points to files in this repository. Do not trust any number here over its source file.

## 1. Who, what, and what the team wants

- Final-year project at IIITDM Kurnool by **Priyanshu Kumar and Raj Gautam**, guide **Dr. Shounak Chakraborty**.
- Topic: open-vocabulary semantic segmentation (OVSS) of remote-sensing images with frozen SAM 3 (SegEarth-OV3) and
  CLIP pipelines.
- **What the team wants:** a paper at a strong venue with a clearly NEW contribution and real novelty, not an
  assembly of known parts. They also want a trainable direction (a method), not only an evaluation, if one can be
  justified by measurement.
- The user will ask you to act as the lead researcher: read, decide, pre-register, run on the workstation, score,
  and report honestly, including when an idea fails.

## 2. How to read the project (in this order)

| file | what it gives you |
|---|---|
| `CLAUDE.md` | the rules (sec. 1–3), the baseline (sec. 4), everything settled (sec. 5), the state up to 9 Nov (sec. 6) |
| `docs/PROJECT_HISTORY.md` | the full history of every experiment with every number, including the three peer reviews ("REVIEW v6") |
| `PROGRESS_SINCE_LEVERS.md` | the narrative summary written for reviews |
| `docs/PRIOR_ART_PROMPTS.md` | prior art for learned SAM 3 prompts (Heo & Park, M2C), full texts read |
| `paper_audit/main.tex` | the current paper (the audit / price-list paper), 22 pp, macros in `numbers_*.tex` |
| `paper_cv4eo/main.tex` | the October short paper that received the three reviews |
| `prereg/`, `results/<topic>/SCORECARD.md` | every pre-registration and its generated scorecard |
| `slides/review_nov.tex` | the latest deck shown to the guide (10 Nov), in the mid-review Beamer format |

## 3. The story so far, in one screen

1. **Levers (Sep).** SegEarth-OV3 sends pixels below one global threshold τ to a catch-all class; on LoveDA that discards
   29.68% of real land cover. Two per-class settings fitted on ~200 labelled tiles, no weights trained:
   lever 1 per-class τ_c, lever 2 per-class scale w_c. Verified end to end on 5 datasets.
2. **Threshold law.** The IoU-optimal τ sits where local precision = IoU/(1+IoU) (IoU form of Lipton et al. 2014);
   holds on 6 of 7 caches. It explains why 12 label-free threshold rules failed.
3. **Tile context.** The real orthophoto around a tile helps SAM 3 (Potsdam +4.25, Vaihingen +2.82), label-free;
   not general (LoveDA, other pipelines); spillover hazard.
4. **Student fusion.** A SegFormer-B2 trained on the same 200 tiles beats calibrated SAM 3; fused with SAM 3 it is
   better still (`STUDENT_RESULTS.md`). Adaptive per-tile fusion was tested and closed.
5. **October short paper, three peer reviews 4 / 3 / 3** (sec. 4 below). The levers stopped being the contribution.
6. **Audit / price list (Oct–Nov, `paper_audit/`).** Each published method step is priced in labelled calibration
   tiles: 17 of 22 steps are worth ≤ 200 tiles, median 5; the SAM 3 backbone is worth > 200. With equal labels no
   2026 challenger keeps its lead. Unreported settings (τ, one word, context, ConInfer batch size and order,
   scene-level significance) move results as much as methods do.
7. **Label-free attempts, all closed:** 26 ideas (label-free τ rules, cross-model agreement, transfer, learned
   zero-label calibration "Idea 1", Stage 0 probes, MapCtx view arbitration phases 0b/1, cross-tile attention K3).
   See `explainer/label_free_record.pdf`.
8. **Learned concept prompts (Stages A–C, Nov).** A residual on SAM 3's text features learned from n labelled tiles.
   Stage A ✅, Stage B ✅ (B1 passes 3 of 5 at 25 tiles; LoveDA weak). **Prior art makes it not new** (M2C, Heo & Park
   on frozen SegEarth-OV3); only the equal-label comparison is ours.
9. **Stage C (running on the workstation since ~9–10 Nov):** learned prompts vs a trained student and fusion at equal
   labels (`prereg/predict_prompt_stagec.md`). H0 (ceiling, draw 0, n = 25, hindsight α) passed 4 of 5:
   LFS − FS room LoveDA −0.80, Potsdam +1.57, Vaihingen +0.84, UAVid +1.64, DLRSD +0.94 (from the run log on the
   workstation; `results/promptc/CEILING.md` is committed only at the end). The full run prints `ALL_DONE` and commits
   `results/promptc/SCORECARD.md` itself.
10. **Queued after Stage C:** pricing RSKT-Seg (`prereg/predict_rskt_price.md`, `scripts/run_rskt_price.sh`); checkpoint
    at `~/RSKT-Seg/weights/vitl_336_DLRSD.pth` (verified, 1302 tensors). Needs ≥ 15 GB free disk.

## 4. The three peer reviews of the October draft (scores 4 / 3 / 3) and where each stands

Full table: `docs/PROJECT_HISTORY.md`, section "REVIEW v6". Lessons are in `CLAUDE.md` sec. 3.

| # | concern | status |
|---|---|---|
| R1 | novelty limited: per-class thresholds, score scaling, logit adjustment, overlap-tile all exist (3 of 3) | reframed as an evaluation paper; **still the main open problem** |
| R2 | needs ~200 in-domain labels; contradicts "training-free" (3 of 3) | reframed as label-efficient; label curve 5–200; claims must move to 5–25 tiles |
| R3 | calibration does not transfer across domains (2 of 3) | analysed in `paper_audit` sec:bound (four routes, cause, mitigations) |
| R4 | lever 2 inconsistent (−0.10 to +5.89); say when and why (3 of 3) | paragraph added; the opportunity rule FAILED, so "when" is still not predicted |
| R5 | missing logit-adjustment baseline (Menon 2021) | done: scale beats fitted-t LA by +0.21 to +6.65 |
| R6 | cost of the context window | done: ×1.09–1.10 s/tile, 5.4 → 5.7–5.8 GB |
| R7 | context generality across sensors | partly: LoveDA, GSD study, 4 pipelines |
| R8 | failure cases | done |
| R9 | writing fragmented, jargon | writing pass done; re-check |

## 5. The guide's review of the 10 Nov deck (handwritten on the printout)

- "Format it. Such generated PPTs will not give marks." → decks are made in Beamer, the `slides/midreview.tex` style.
- "Follow the chain: Intro, lit survey, etc." → Introduction, Motivation, Literature survey, Gaps, Problem and
  objectives, Methodology, Setup and results, Contributions, Conclusion, References.
- "Elaborate" on the threshold law → derivation now in `slides/review_nov.tex`.
- **"But is 200 labeled images few?"** → No. Few-shot means 1–10 masks per class. Claims must be made at 5–25 tiles.
- **"(Building SAM, Road SAM, Field SAM) Can you integrate models?"** → per-class model integration: a per-class
  weight α_c (or per-class choice of model: SAM 3, trained network, specialist building/road models). Untested.
  Evidence it may matter: with one α, UAVid road +8.98 but human −3.03; DLRSD student alone > fusion. Per-tile
  switching is closed. Needs a pre-registration and a ceiling (best model per class with hindsight) first.

## 6. What is new and what is not (be strict)

- **Not new:** per-class thresholds (Lipton), logit adjustment (Menon), learned SAM 3 prompts (M2C, Heo & Park),
  foundation model + student fusion (FoMA), context across windows (GLA-CLIP, OV-Stitcher), tile isolation (Lim et al.).
- **Ours, measured:** the price list in labelled tiles; the threshold law as an explanation of label-free failure;
  equal-label comparisons of thresholds / scales / learned prompts / student / fusion on the same tiles with a label
  curve, scene intervals and unseen classes; the audit of unreported settings.
- **Open:** whether there is a NEW method worth a paper. Candidates already named: per-class model integration (guide's
  suggestion), an audit of Heo & Park with their released code at equal labels ("Stage D"), RSKT-Seg pricing. Any
  candidate must first pass the rules in `CLAUDE.md` sec. 1 (list closed results that predict failure; ceiling first).

## 7. Operating rules for the new session (in addition to `CLAUDE.md`)

- **Branch:** work on your own branch (the user creates it, e.g. `fable/research`) in a separate git worktree.
  This overrides the branch line in `CLAUDE.md` sec. 1 for that session. Never push to `claude/sam3-eccv2026`.
- **Never touch `~/FreeTraining-OVSS`** (the main checkout) while a runner is running there: bash reads the script from
  disk. Check with `pgrep -af "run_.*\.sh"`.
- **One GPU job at a time.** Stage C holds the GPU until it prints `ALL_DONE` in `~/logs/promptc.log`.
- **Disk:** about 7.7 GB was free on 10 Nov. Deleting `~/outputs/gid`, `mapctx_feat_potsdam`, `mapctx_feat_vaihingen`
  and `proto_vaihingen_cal` (~12.6 GB) was suggested but NOT yet approved by the user; ask before deleting anything.
- Never install into `segov3`; never `pip install -U`; the workstation has open internet (arXiv, CVF, MDPI reachable).
- Ask the user before decisions that change the paper's direction, delete data, or spend more than a day of GPU.
- Do not name the target venue in repo docs.
