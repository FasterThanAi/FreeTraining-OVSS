# Project history: the full CLAUDE.md as of 6 Nov 2026 (archived verbatim)

> Moved here when CLAUDE.md was trimmed to a short current file. Nothing below was edited. `@file` mentions here are
> plain references, not imports: this file is not loaded automatically. Read it when a past result or decision is needed.

---

# FreeTraining-OVSS

Final-year research project, IIITDM Kurnool. Goal is a publishable paper.

**Training-free, annotation-free open-vocabulary semantic segmentation for remote sensing.**
Contribution: recover low-confidence pixels that presence-gated SAM 3 pipelines discard to
"background", using a semantic co-occurrence prior over region proposals.

Do **not** call this "unsupervised" — the vocabulary is given. See @ANALYSIS.md §3.6.

## Read these before proposing anything

- @ANALYSIS.md — problem framing, technical critique, measured PMI findings (§4). The
  empirical foundation. §4 numbers are load-bearing.
- @ROADMAP.md — 12-week plan, phase gates, reading list.
- @WEEK1_RESULTS.md — all measurements to date. Current state of the project.
- ⭐ @PROGRESS_SINCE_LEVERS.md — **everything from 5 Sep onward in one narrative**: nine
  results files, what was run and why, what came back, and the readings that were
  RETIRED. Read this before a review instead of nine separate files.

## Baseline

⭐ **@BASELINE_NUMBERS.md holds SegEarth-OV3's full published table.** Check it BEFORE proposing a
dataset — not having it cost four exchanges of guessing whether a number existed. Headlines:
LoveDA **47.4**, Potsdam **57.8**, ⭐ **Vaihingen 60.8**, UAVid **54.7**, UDD5 **71.7**, VDD **64.5**,
OEM 42.9, iSAID 27.6. ⛔ **`cfg_gid.py`, `cfg_gf7-building.py` and `cfg_gf-road.py` ship no
vocabulary file** (404 upstream) and are unusable.


SegEarth-OV3 (arXiv:2512.08730), our named baseline and closest competitor. Reproduced at
**47.38 mIoU** on LoveDA val vs their reported 47.4. This number is a gate — if any change
moves it, the change is wrong.

Second competitor: ConInfer (arXiv:2603.29271). Novelty claims must differentiate from it.

## Environment — do not "helpfully" upgrade anything

A three-way version deadlock. This is the **only** confirmed working combination; five other
approaches failed:

| | |
|---|---|
| Python | 3.11 (conda env `segov3`) |
| torch | 2.4.1+cu121 — SAM 3 needs ≥2.3, no mmcv wheels exist for 2.5 |
| mmcv | 2.2.0, prebuilt wheel from the torch2.4/cu121 index |
| mmsegmentation | 1.2.2 with `MMCV_MAX` patched to `'2.3.0'` in site-packages |

Never suggest `pip install -U`, mmcv-lite, or building mmcv from source (system nvcc is 13.3
against torch's 12.1 — it cannot work). Full rationale in @WEEK1_RESULTS.md §2.

Hardware: RTX 2000 Ada, 16 GB, power-capped at 70 W. A full LoveDA val pass is ~24 min and
that is the floor.

## Repo conventions

- **Work spans two machines**, same repo name on both, same git remote
  (`github.com/FasterThanAi/FreeTraining-OVSS`). Nothing syncs without push/pull.

  | | Linux workstation (lab) | Mac |
  |---|---|---|
  | repo | `~/FreeTraining-OVSS` | `~/FreeTraining-OVSS` |
  | GPU / LoveDA data | ✅ | ❌ |
  | `~/outputs/week2_tau{0.5,0.3,0.1}` | ✅ | ❌ |
  | `~/SegEarth-OV-3` (baseline clone), `~/sam3` | ✅ | ❌ |
  | role | **all measurement** | docs, analysis, planning |

  ⚠️ `~/final year pro/Final_year_project` on the workstation is a **dead folder** — no `.git`,
  abandoned. Older docs pointed at it; corrected 21 Aug. Do not use it.
  Push from HTTPS on the workstation needs a **GitHub Personal Access Token**, not a password.
- **No pipeline code lives here.** The SAM 1 + CLIP scaffold (`src/`, `pipeline.py`,
  `configs/config.yaml`, `tests/`, `requirements.txt`) was removed on 21 Aug — every design
  decision it encoded had been overturned by ANALYSIS §4, and its `requirements.txt` would have
  wrecked the pinned env. It is in git history if ever needed. The method will be built by
  forking `segearthov3_segmentor.py` in the SegEarth-OV-3 clone, per ROADMAP Phase 3.
- `SegEarth-OV-3/` ships a **vendored `sam3/`** that shadows the editable `~/sam3` install
  when running from inside it. Edits to `~/sam3` have no effect there.
- Datasets, checkpoints and venvs are gitignored. Never commit them. Checkpoint is symlinked
  from the HF cache.
- The GitHub **profile** README sometimes overwrites the project README on Mac-side commits.
  If `README.md` looks wrong: `git checkout HEAD -- README.md`.
- Long runs: `nohup ... > log 2>&1 &`. The trailing `&` is not optional — without it the
  shell blocks and a serial loop silently runs one job at a time.

## Settled design decisions — do not relitigate

These were decided by measurement, not preference. Rationale in the cited sections.

- **Adjacency = shared boundary length**, not centroid distance. ANALYSIS §4.
- **PMI uses BOUNDARY marginals, not area.** ⚠️ *Corrected 21 Aug.* `cooccurrence_gt.py`
  divides a boundary-frequency observation by an area-based expectation, which inflates
  high-perimeter classes. Correcting it moves per-pair values ~0.9 bits and flips 5 signs.
  **Quote `PMI_bnd` from `scripts/pmi_permutation_null.py`, never §4's area figures.**
  Premise restated: **0.574 bits vs a 0.003 permutation floor (216×)**, not 1.3–1.7.
- **Signed PMI, not raw counts.** ✅ Survives the correction — exclusion still carries the
  largest magnitudes (building–water −2.83, road–water −1.88). ANALYSIS §4.2.
- **Hierarchical M is required**: `M_eff = λ·M_global + (1−λ)·M_image`. ✅ Re-tested on the
  corrected marginal: 10/15 pairs flip sign urban vs rural (~6 substantively), mean |diff|
  0.664 bits. λ-sweep stays a mandatory ablation. ANALYSIS §4.4.
- ⛔ **"Road is a hub" is REFUTED** — it was measuring road's perimeter. Road's row collapses
  to ~0 under `PMI_bnd`. Discriminability weighting is still worth doing, but recompute
  `w(n) ∝ Var_c[PMI_bnd]` and note the real hub is **agriculture** (row var 0.04), matching
  WEEK1_RESULTS §8.1(c). ANALYSIS §4.3.
- **M is directed, not symmetric** — but *where* the direction lives was resolved on 25 Aug and
  the earlier phrasing was misleading. **Shared-boundary counts are symmetric by construction**:
  a water pixel touching an agricultural pixel is one boundary with no direction, so
  `M[i,j] == M[j,i]` always and no amount of counting changes it. §8.1(b)'s evidence
  (water→agricultural 19.3M with no reverse) comes from the **confusion** matrix, a different
  object. Directedness is real and enters through the **row-normalised conditional**
  `P(c | neighbour=n) = M[n,c] / Σ_c M[n,c]`, which is asymmetric because the class marginals
  differ (agricultural 44.7% of pixels vs water 18.3%). **`cond` in `M_global_*.npz` is the
  directed object; `counts` and `pmi_bnd` are symmetric and that is not a defect.**
- **PMI must be Dirichlet-smoothed (α>0) before the log.** An unobserved pair gives
  `log2(0) = −inf`; clamping that to 0.0 reports the *strongest* exclusion as
  "indistinguishable from chance". building–water is exactly such a pair, so the clamp would
  silently delete the most reliable fact in the matrix. Caught by a synthetic test, 25 Aug.
  `α=0` reproduces `cooccurrence_gt.py` exactly and is for reproduction checks only.
- **Presence gating is inherited from SegEarth-OV3 but is not free** — it vetoes whole tiles.
  WEEK1_RESULTS §9.2. (ANALYSIS §3.5 previously claimed otherwise; corrected.)

## Where the project stands

*Last rewritten 3 Sep. The dated blocks below carry the detail; this is the orientation.*

**The project has a method, a causally-established mechanism, and a drafted paper.** The
co-occurrence prior it was founded on is dead and stays dead (+0.2 over a neighbour vote, +0.3
with a *perfect* matrix — WEEK3 §6). Do not revive it.

**The claim, in one sentence:** a single confidence threshold is the wrong *shape* for a
multi-class open-vocabulary pipeline, and fitting one threshold per class — on the same
supervision budget the baseline already spends tuning its single τ, with no weights trained —
recovers a real gain.

| | SAM 3 (SegEarth-OV3) | ConInfer (CLIP) |
|---|---|---|
| 5-fold Δ mIoU | **+1.18 ± 0.45** (worst fold +0.80) | **+2.51 ± 0.34** (worst +2.22) |
| Δ excluding catch-all | +1.36 | **+1.94** |
| calibration tiles | ~200 | **~25** |

Confirmed end-to-end, not just as cache arithmetic: predicted 47.16 → 48.35 on 1469 held-out
tiles, `eval.py` measured 47.16 → 48.35, per-class within 0.04 (WEEK3 §9c). **The gain is larger
on the pipeline it was not developed for, and all seven ConInfer classes improve** — so the claim
is about *any* pipeline thresholding per-class scores, not about SAM 3. It **composes with**
ConInfer rather than beating it.

**Three things that are settled and must not be re-argued:**

1. **The mechanism is causal, and the lever is the label space — not the prompt list.**
   A 13-arm vocabulary intervention moved the catch-all's share 0.84% → 58.20% and detection
   0.794 → 0.582 against an arity-matched control at 0.710. Every arm that changes the vocabulary
   while leaving GT share alone moves ≤ 0.052; every arm that raises GT share moves 0.213–0.323.
   Effect saturates by ~35% share. (WEEK3 §7b/§7c)
2. **Share drives detectability; confusability does not.** Broken without a third dataset —
   LoveDA rural has higher share (42.9% vs 26.0%) but *lower* confusability (25.5% vs 43.3%) and
   *worse* detection (0.524 vs 0.730). (WEEK3 §7a)
3. **No label-free rule reaches the oracle, and the reason is coupling, not measurability.**
   Eleven attempts; best proxy +0.42 against a random control's p95 of +0.58. ⚠️ Precision **is**
   label-free (`mean_conf` ranks it at ρ +0.943, p 0.017) — the earlier "precision needs labels"
   argument is **false**. The real bound: ρ(precision, oracle τ) = −0.429, p = 0.419, so the right
   threshold solves a **coupled multi-class IoU objective** no per-class scalar can express.
   (WEEK3 §9d, §9f)

**Report both metrics, always.** Full mIoU is levered by the catch-all (1/N ≈ 14.3% LoveDA,
11.1% OEM). OEM's full **+0.30** is **+1.75** on the catch-all-excluded metric — *larger* than
LoveDA's +1.36. Quoting only full mIoU filed a positive dataset as flat for four days. (WEEK3 §9h)

**Known limits — state them, do not discover them again.** Per-class τ does **not** transfer
across a domain shift (rural +2.77 vs urban +0.10; mismatched calibration lands *below* the
published τ) or to ConInfer-on-OEM (−0.39). Calibration must match the evaluation distribution
(LoveDA train→val = −0.12). Half the rural/urban gap is unexplained — it is 85% `water`+`forest`,
but `water` has identical share and asymmetry in both domains and an 8× different gain.

**Motivation numbers, still load-bearing and still quoted in the paper:**

- **29.68%** of real-class pixels assigned to background at τ=0.5 (323M px) — ⚠️ a LoveDA-**val**
  figure, not a LoveDA figure, and not general: OEM discards 3.78%.
- τ→0.1 recovers ⅔ of it and costs **5.54 mIoU** — 1 right per 1.73 wrong.
- Discard outnumbers real-class confusion **3:1** — the dominant error is silence, not error.

**Status.** ROADMAP Phases 1–6 closed; Phase 7 running. ⭐ **FIVE datasets now** —
LoveDA, OpenEarthMap, Potsdam, UAVid, DLRSD — plus ConInfer as a second pipeline, and
four of the five are verified end-to-end by `eval.py` against a cached prediction. Paper drafted (7,101 words, 26 refs,
1 `\todo`) with an Overleaf bundle script; ~2,000 words must **move** to supplementary, not
shrink. ConInfer's reproduction gate **failed** — report LoveDA with both numbers (published
39.33, ours 36.99), drop their OEM row. Potsdam pre-registered at 4.29% catch-all.
Target EarthVision 2027 (~March 2027, **unverified**); **content freeze 1 Jan 2027.**

### ⚠️⭐ CONTEXT SPILLOVER — Potsdam pilot scored 18 Oct: PARTIAL, but two large effects. @SPILLOVER_RESULTS.md

Prereg `prereg/predict_context_spillover.md` (`e8c94cc`), `scripts/context_spill.py`, results `b44802f`. 308 interior Potsdam
tiles × 11 frames (flat; surround rich / poor in class k, from OTHER source images); only the tile is scored; P_fused and
S_pres read off the segmentor, recombination gate **0 px**. ⛔ **P1 fails: 2 of 5 classes (bar 3)** → branch "partial".
⭐ **grass +8.43 pp FP [+6.45, +10.42]**, and on tiles with NO grass a grass-rich surround paints **+10.2 pp** grass;
**building +3.89 [+2.26, +5.52], +3.7 pp on building-free tiles, entirely through the presence gate** (+4.05 gate / −0.16
dense); grass is mostly DENSE (+5.30 dense / +3.13 gate). Same size deep inside the tile (inner 256²). Concept-specific
(off-diagonals negative). ⭐ Same lever as the context gain: grass recall **+11.9**. ⛔ tree and car immune (+0.21, +0.06)
though tree's S_pres rises most (+0.42). ⚠️ P5's "4 classes" includes non-significant ones with share > 1; only building
is a clean gate case. ⏳ **Vaihingen replication pre-registered** (`prereg/predict_spillover_vaihingen.md`, val+train,
V1 grass AND building spill, V2 tree AND car immune). `bash scripts/spill_status.sh vaihingen` reports and commits.
✅ **VAIHINGEN SCORED 18 Oct (`4b12b64`): V1 ✅ V2 ✅ → the class pattern replicates across sensors** (grass +1.03
[+0.74, +1.32], building +1.49 [+0.95, +2.02]; tree −0.06, car +0.05; grass recall +11.97, same as Potsdam's +11.9).
⛔ **But effects are 3–8× smaller and V3 FAILS: the route flips for both classes** (Vaihingen building gate +0.20 / dense
+1.29, ΔS_pres +0.007), so **"building spillover is a gate effect" is Potsdam-only.** ⚠️ A1's fallback fired for road and
building on all 207 tiles (poor surrounds 8.5% / 10.5%). V5 unscorable (3 grass-free tiles). Post-hoc two-factor reading
(gate part needs ΔS_pres ≳ 0.2 AND off-class FP ≳ 1.5%) fits all 10 cells, untested. Honest weight: a mechanism section
beside CONTEXT_PADDING, not a standalone paper. ✅ **CLIP CONTRAST SCORED 19 Oct: C1 ✅ C2 ⛔ → the context GAIN is generic, the spillover HAZARD is SAM 3's.** SegEarth-OV on the same 154 tiles and surrounds: CLIP S_k grass +0.12 / building −0.19 (SAM 3 +7.51 / +3.54, paired CI > 0); no CLIP class moves > 0.6 pp. Context a → c: **SAM 3 +4.49, CLIP +4.53** real-class mIoU (c − f +5.97 vs +5.04, diff CI spans 0). ⛔ C3 (CLIP contrast effect) fails, mean +0.01. ⭐ **Tile-isolated evaluation undercounts BOTH pipelines by ~4.5 on Potsdam: a protocol finding, not a SAM 3 trick.** @SPILLOVER_RESULTS.md §7. ✅ Context paper drafted (`paper_context/`). ⏳ **Four-pipeline family pre-registered** (`prereg/predict_context_family.md`: + ConInfer, ProC-SAM3; F1 gain in all four, F3 ProC-SAM3 spills); `nohup bash scripts/run_spill_family.sh`, `bash scripts/spill_status.sh family`. ⚠️ **A1 (19 Oct): ConInfer is batch-transductive** (GMM over the batch; alone vs its batch-8 cache ~79% px, in-batch 99%); G0 read on new arm `ab`. Every ConInfer number in the project is at batch 8 (published 50). ✅⭐ **FAMILY SCORED 19 Oct: F1 ✅ F2 ✅ F3 ✅ F4 ⛔.** Context gain c − a: SAM 3 +4.49, SegEarth-OV +4.53, ConInfer **+5.31**, ProC-SAM3 **+2.75**, every CI > 0 → **tile isolation understates all four pipelines, two backbone families.** ⭐ ProC-SAM3 spills like SAM 3 (grass +8.45, building +4.21; tree/car immune) → **the hazard is SAM 3's, not SegEarth-OV3's code.** ⛔⭐ ConInfer's S_k is NEGATIVE for every class (−1.3 to −10.8, CI < 0): a **contrast** effect the F4 branch did not anticipate (post hoc). ⚠️ ConInfer in its batch of 8 = 52.85 vs alone 46.67 (**batch effect +6.18**, > its context gain; real window 51.98 does not beat the batch). @SPILLOVER_RESULTS.md §8. ⭐⭐ Descriptive: ConInfer's contrast is a hazard — a grass-/tree-rich surround makes it LOSE 41% / 38% of the tile's own grass / trees (SAM 3 assimilates, ConInfer erases, SegEarth-OV neither). ⛔⚠️ **PRIOR ART read 19 Oct: Lim et al., IEEE Access 2026 (Dual Context-Conditioned OVSS)** names tile isolation and adds context from other sliding windows INSIDE the benchmark image; ours is context from OUTSIDE it (the orthophoto). Never claim "first to observe tile isolation". @CONTEXT_PADDING_RESULTS.md §12. ⛔⭐ **VAIHINGEN FAMILY SCORED 20 Oct: VF1 ⛔ VF2 ⛔ VF3 ⛔ VF4 ✅ VF5 ⛔ VF6 ✅.** c − a: SAM 3 +3.03, ConInfer +3.52, ProC-SAM3 +1.56, but **SegEarth-OV −3.57** (its 448 px input halves the window's scale; f − a −4.96, not measured as cause) → **"tile isolation understates every pipeline" is Potsdam-only.** ⭐ Post hoc, descriptive: c − f > 0 with CI > 0 in **all 8** pipeline×dataset cells. ⭐ **ConInfer's contrast replicates (pre-registered, 4/5; tree −13.86) and its batch effect too (+1.93).** ProC-SAM3 spills building/road, not grass (VF3 as written fails); SegEarth-OV spills grass +0.47. @SPILLOVER_RESULTS.md §9. ⚠️ The run printed Potsdam's F-lines and "Potsdam tiles": scorer bug, fixed (`family --scorecard vaihingen`). ⏳ **Resolution vs context pre-registered** (`prereg/predict_clip_rescale.md`): SegEarth-OV's f and c arms with `Resize(scale_factor 0.875)` so the tile keeps its 448 scale inside the window; G-a = arm a bit-identical to the recorded run; R1 Vaihingen c_rs − a > 0, R3 f_rs − a ≥ −1, R4 Potsdam. `nohup bash scripts/run_clip_rescale.sh`, `bash scripts/spill_status.sh rescale`. ✅⭐ **RESCALE SCORED 21 Oct: G-a ✅ (0 tiles differ), R1–R5 all ✅.** Vaihingen c − a −3.57 → **+0.61** [+0.22, +1.00] at matched scale (f − a −4.96 → −0.68): **the loss was resolution, not context.** Potsdam +1.76 [+0.98, +2.54]. ⛔ Not predicted: on Potsdam the half-resolution window beats the matched one (−2.77, CI < 0), so SegEarth-OV's recorded +4.53 there is part scale (building/tree/road prefer the coarse view; car the fine one). ⭐ **At matched resolution the real neighbourhood helps all 4 pipelines on both datasets** (restates VF1's cause; VF1 stays ⛔). ⚠️ ConInfer also resizes to 448 and was not re-run. @SPILLOVER_RESULTS.md §10. ⏳ **ConInfer at matched scale pre-registered** (`prereg/predict_coninfer_rescale.md`: Q1 Vaihingen / Q2 Potsdam c_rs − a > 0; Q3–Q4 flat-surround cost): `nohup bash scripts/run_coninfer_rescale.sh`, `bash scripts/spill_status.sh rescale coninfer`. ⛔ **CONINFER RESCALE SCORED 21 Oct: G-a ✅, Q1 ⛔ Q2 ⛔ Q3 ⛔ Q4 ⛔.** (A1: its DINOv3 branch re-opens the frame with its own fixed 448 resize; given the same factor, bit-identical on the tile.) At matched tile scale ConInfer's window LOSES: c − a **−7.70** Vaihingen / **−4.90** Potsdam (was +3.52 / +5.31). ⛔ **"At matched resolution the real neighbourhood helps all 4 pipelines" is withdrawn.** What stands: deployed window c − a > 0 for SAM 3 and ProC-SAM3 on both datasets (their 1008 resize also halves the tile's scale in a window; f − a prices that), SegEarth-OV at matched scale on both; ConInfer only at its published 448; c − f > 0 in all 8 cells (post hoc). Post hoc, not a finding: the flat arm also falls at 896 (−5.45 / −13.91), so the larger input itself breaks ConInfer (whole-image ViT, no sliding window, 2× its 28² operating grid); c_rs − f_rs still +5.70 / +12.07. @SPILLOVER_RESULTS.md §11.

### ⚠️ REVIEW v3 (3 Nov): metrics labelled, stats checked. `results/stat_checks/checks.md`, `scripts/stat_checks.py`

- ⛔ **Always label the metric.** UAVid word: **+3.53 full / +4.30 land-cover on the same 70 frames** (catch-all −1.07).
  Neighbourhood: **+4.25 / +2.82 full** (eval.py, all tiles) vs **+5.04 / +3.51 land** (price-list tiles). Table (metrics)
  in `paper_audit/main.tex` says which table uses which.
- Equal calibration = **3** recorded draws; prices = **10** draws (those 3 + 7). Never write "every price uses 3 draws".
- Holm within the three confirmatory families: equal-budget gaps 19 of 22 stay ahead, context c − a 4 of 4, challenger
  leads 0 resolved. MC error of B = 400: 3 of 22 endpoints could cross the budget; pooled-median 97.5th 21–30 (bar 50).
- Per-dataset reachable medians: LoveDA 9, Potsdam 62, Vaihingen 2.5, UAVid 4, DLRSD 42 tiles; a tile is not a unit
  of effort (Mpx and ha in `tab:perds`).
- ✅ **BATCH PERMUTATIONS SCORED 4 Nov (`33fcbca`): Q1 ✅ Q2 ✅ Q3 ✅ Q4 ⛔ Q5 ✅.** `results/batchperm/SCORECARD.md`.
  ConInfer's batch **size** matters beyond composition (random orders, b50 − b8: LoveDA +2.86, Potsdam +2.38;
  orders differ ≤ 0.75 / 0.13). ⛔ **The sorted order is special on LoveDA too: +1.78** (Potsdam +0.69), so random
  batches of 50 read 37.69–38.44 on LoveDA (below the published 39.33). Potsdam's equal-calibration lead holds in every
  order (+1.13 to +1.71); **LoveDA's reverses in random orders (−2.36 to −1.71 vs +0.13 sorted)**. Untested reading:
  sorted LoveDA batches stay within one domain. Macros `paper_audit/numbers_batchperm.tex` (`\bq`, `\bx`).
- ✅ **A3 (2000 resamples) SCORED: B1–B3 ✅** — 22/22 point prices unchanged, 42/44 endpoints inside the MC range,
  pooled 97.5th 24. Intervals stay at 400. `results/calib_draws_b2000/SCORECARD.md`.
- Macros: `paper_audit/numbers_stat.tex` (generated, prefix `\sx`). 
- ⭐ **REVIEW v4 (4 Nov, ChatGPT): fixed.** Title is now *A Handful of Labelled Tiles: Pricing Method Progress and the
  Evaluation Choices Behind It in …* — ⛔ **never put "unreported" back in the TITLE**: it is a literature claim that
  cannot carry its definition there (ConInfer DOES state its batch size). The body keeps "unreported" with its
  definition. Price = "equivalent labelled calibration-tile budget" (formal, Eq. lev); Table V has a measured **grid**
  bracket column, § = UAVid exploratory (7 flights), ¶ = DLRSD reimplementations. "Calibration" = **operating-point**
  calibration (terminology paragraph in Sec. V), lever 2 = bias-free class-wise score scaling, not "vector scaling".
  Table IX has the SegFormer column (5 datasets); Table VIII rows say "ConInfer (b8)". Table IV has a LoveDA-split column
  (R / S / --). Supplement S-XII (every batch order) and S-XIII (reproduction record, the five ProC-SAM3 repairs);
  `scripts/record_env.sh` writes `results/env/` (run on the workstation). ⚠️ ProC-SAM3 bib: title verified, authors
  only "Song, Yanghui and others" — fill the full list and the GRSL DOI from arXiv 2606.21863 (the reviewer's DOI
  10.1109/LGRS.2026.3713378 is UNVERIFIED).

- ⭐ **REVIEW v5 (5 Nov, ChatGPT, "minor revision"): fixed.** SegFormer numbers reconciled (Table IX = 3 draws × 2
  seeds of cross-fitted students beside the fair-eval C; Sec. V-E = draw 0 with C refitted in the same runs; S-XIV
  table gives every split and both C). Interpolation stated: linear on [0, 5], log-linear after, in the code since
  `fbf5d12`; `scripts/lev_interp_sensitivity.py` → median 4.6 / 4.6 / 4.2 / 5.0 under four rules, 17 of 22 always.
  Holm p-values called approximate; 19 of 22 survive even with every se doubled. Abstract qualifies the order effect
  as a three-order check. ProC-SAM3 bib = GRSL 23, art. 6015205, doi 10.1109/LGRS.2026.3713378 (from the authors'
  repo BibTeX). ⛔ ConInfer DOI 10.1109/CVPRF71909.2026.00711 NOT added: could not be verified (doi.org blocked).
  Supplement S-XI pointer, seeds 1007/2007/3007, reproduction table S-XVII; a main-paper pointer to S-X (sliding
  window) corrected to S-XI. ⛔ The reviewer's "patch_coninfer_paths.sh in the ProC-SAM3 paragraph" is a column break,
  not an error. ⏳ **Amendment A2 pre-registered (`f6b53b7`): 20 more ConInfer orders at batch 50**, O6–O10:
  `nohup env PERMS="$(seq -s ' ' 4 23)" SIZES=50 bash scripts/run_coninfer_batchperm.sh > ~/logs/batchperm_a2.log 2>&1 &`
- ✅ **A2 SCORED 5 Nov (`5958a7d`): O6–O10 all ✅.** 23 random orders at batch 50: the sorted order beats **every**
  one, by **+1.60** on LoveDA (sd 0.26, random 37.69–38.67) and **+0.75** on Potsdam (sd 0.20, 49.25–50.18).
  Equal-calibration land gap over SegEarth-OV: LoveDA **−2.45 to −1.54 in all 23**, Potsdam **+0.75 to +1.77 in all 23**.
  The "preliminary three-order" qualifier is gone from the paper (branch O6 ✅); Q1–Q5 stay scored on k = 1–3.
  ⚠️ The first A2 scorecard printed `True` in its measured column (fields swapped in `score_a2`); fixed, verdicts unchanged.
- ⏳ **TODO for the user, remind them: ConInfer's CVPR Findings 2026 DOI.** Not on arXiv (only 10.48550/arXiv.2603.29271)
  or in the CVF supplement; needs the IEEE Xplore page. The reviewer's 10.1109/CVPRF71909.2026.00711 stays out until
  seen there. The reference is complete without it (authors, venue, pp. 7408–7418, arXiv id).

### ⭐ NEW DIRECTION (5 Nov): MapCtx — label-free map-context adaptation of frozen SAM 3. @RESEARCH_DIRECTION_MAPCTX.md

After review v6 the 200-label calibration line stops being the contribution. New hypothesis: a small class-agnostic
module learns, from UNLABELLED orthophotos only, to bring each tile its neighbours' context at native resolution
(cross-tile attention + local presence field), trained by cross-view self-distillation and selective counterfactual
neighbour swaps. Zero target labels; one SAM 3 pass per tile at test. ✅ **PHASE 0 SCORED 5 Nov (`results/mapctx/SCORECARD.md`): P1 ✅ P2 ✅ P3 ⛔ (Potsdam) P4 ⛔ P5 ✅.** Room: per-pixel
view oracle − c **+4.58** Potsdam / **+4.92** Vaihingen land; every fixed label-free fusion is BELOW c (G −1.59 / −0.13);
disagreement 14% of px, c wrong 49–53% there (3.19× / 4.90× the agree rate) but holds only 34.5% of Potsdam c's errors
(bar 40%) → branch: the training signal is re-planned. ⏳ **Phase 0b pre-registered** (`prereg/predict_mapctx_phase0b.md`,
`scripts/mapctx_arbiter.py`): a view arbiter trained on one dataset's labels, applied with ZERO target labels to the other
(Potsdam ↔ Vaihingen, identical prompts); B1 X-agn − c ≥ +1.0 both directions. Verified prior art to position against:
Lim et al. 2026, OV-Stitcher (CVPRF 2026, arXiv 2604.08110), ConInfer, Remote SAMsing (2026), GeoAgent (ICCV 2023);
label-using competitor: few-shot OV-RS textual inversion (alphaxiv 2607.25563). "PEP-SAM" from a ChatGPT review was NOT found.
⛔ **PHASE 0b SCORED 5 Nov (`2639ba2`, `results/mapctx/SCORECARD.md`): B1 ⛔ B2 ⛔ B3 ✅ B4 ✅ B5 ✅.** Zero-target-label
arbiter X-agn − c **+0.58** Potsdam / **+0.96** Vaihingen land (bar +1.0). With target labels (W-agn) only **+0.75 of a
+4.58 room (16%)**: score/presence features do not locate the right view. Transfer is not the problem (X ≥ 50% of W);
class identity helps within a dataset (W-cls +2.17 Potsdam) and hurts across (B4). Branch: **phase 1 needs image
features, gated on ≥ 40% of the room within a dataset first.** ⚠️ MapCtx is still a proposal: no architecture built,
two datasets (same prompts), no novelty established; needs orthophoto neighbours, so it cannot apply to DLRSD-type
isolated-image datasets.
⏳ **PHASE 1 PRE-REGISTERED 6 Nov (`prereg/predict_mapctx_phase1.md`):** same arbiter task, + SAM 3 `vision_features` of
both views at the pixel (PCA 32, label-free, source-only), MLP primary. ⭐ I1 gate W-SI-mlp ≥ 40% of the room on
Potsdam; ⭐ I4 X-SI-mlp − c ≥ +1.0 both. My stated expectation: I1 fails narrowly (+1.3 vs +1.83). I1 ⛔ → per-pixel view
arbitration CLOSED, decision back to the user. GPU: `scripts/mapctx_features.py` (`--dry-run 3` first for disk), CPU:
`scripts/mapctx_phase1.py`.
⛔ **PHASE 1 SCORED 6 Nov (`30a3013`): I1–I6 ALL ⛔.** W-SI-mlp **+0.97 of +4.58** (21%) Potsdam, **+1.21 of +4.92**
Vaihingen; image features add **+0.10 / +0.02** over scores; image features alone are BELOW c (W-I −0.25 / −0.57);
X-SI-mlp −0.52 / +0.80. ⛔ **Per-pixel view arbitration is CLOSED** (branch as written). The room is a measured,
unreached ceiling. Cost measured: 2 encoder passes 0.81 s/tile, 4.5 GB peak. ⚠️ G-img not run (no window dir given).
Next step is the user's decision: a new mechanism under a new prereg, or the backup direction.

### ⛔⭐ REVIEW v6 (5 Nov): THREE HUMAN PEER REVIEWS of the October short draft — 4 / 3 / 3. Lessons are PERMANENT.

The draft was the calibration-and-context paper ("one threshold is the wrong shape": levers 1–2 + tile context, 7 pp).
Scores: Borderline Accept (conf 3), Borderline Reject (conf 4), Borderline Reject (conf 3). ⛔ Do not name the venue in
repo docs. Every future draft and experiment plan must answer each point below BEFORE it is written up.

| # | weakness raised | by | our mistake behind it | status in `paper_audit/` |
|---|---|---|---|---|
| R1 | novelty limited: per-class thresholds, score scaling, logit adjustment, overlap-tile all exist | 3/3 | the contribution was a METHOD built from known parts, and we said so ("we do not claim these families as new") without a new claim in their place | reframed as an evaluation paper (prices, audit, hidden choices); still exposed at a methods venue |
| R2 | needs ~200 in-domain labelled tiles; contradicts the training-free / open-vocabulary setting | 3/3 | title said "training-free" while the method needs target labels; no deployment story for label-scarce regions | reframed (labels are the unit of the price); ⛔ still needs an explicit label-scarce deployment paragraph and the 25-tile results up front |
| R3 | calibration does not transfer across domains | 2/3 | our own limitation, stated with no analysis or mitigation | ⛔ not fixed (S2: other-region calibration → 3 of 5 steps > 200) |
| R4 | lever 2 inconsistent (−0.10 to +5.89), hyperparameter-sensitive heuristic; say WHEN and WHY it works | 3/3 | reported the spread without an explanation; search-range sensitivity not shown; the opportunity rule later FAILED (`OPPORTUNITY_RULE_RESULTS.md`) | ⛔ not fixed |
| R5 | missing baseline: additive class bias / post-hoc logit adjustment (Menon et al., ICLR 2021) | 1/3 | cited [15] but never compared. ⭐ Note: argmax w_c·s_c = argmax (log s_c + log w_c), so lever 2 IS an additive logit adjustment in log-score space; Menon fixes the offsets to τ·log π_c from priors (1 parameter), we fit N | ⛔ not run; cheap CPU job on the caches |
| R6 | computational / memory overhead of the larger context window | 2/3 | "same compute per forward pass" was one buried clause; no s/tile or GPU-memory table | ⛔ not reported |
| R7 | context generality: other resolutions / sensors | 1/3 | context shown on two ISPRS datasets of one sensor family | partly fixed: LoveDA context (c − a n.s.), GSD study, 4 pipelines |
| R8 | more failure-case discussion | 1/3 | one failure tile only | fixed: failed-predictions section, spillover hazard |
| R9 | writing fragmented, abrupt transitions, jargon ("levers", "rungs", "catch-all"), weak motivation, figures unclear | 3/3 | too many results packed into 7 pages; project vocabulary used as if standard | ⛔ not fixed; `paper_audit/` is denser still |

⏳ **AUDIT PAPER BEING FINISHED (6 Nov, user's choice over a new architecture).** Pre-registered `prereg/predict_audit_finish.md`
(`b3eb0ae`): part A R5 logit adjustment (Menon, t=1 and fitted t, plus label-free prior) vs the per-class scale on the
recorded equal-calibration draws, `bash scripts/run_audit_finish.sh` (CPU, gate: A/B/C reproduce the record); part B R6
cost table, `scripts/cost_table.py` (GPU, SAM 3 tile vs 1024 window, Potsdam + Vaihingen). Writing pass `2822871`:
abstract 245 words (was ~415, IEEE cap 250), lever/rung jargon gone, catch-all defined, few-label deployment paragraph,
scale stated as instrument + failed opportunity rule. Still open: insert LA row + cost table after the runs; venue/length.
The user is NOT satisfied with the context-distillation architecture idea; a new proposal is owed after the paper.
✅ **AUDIT FINISH SCORED 6 Nov (`a2fb3d9`, `598c1f6`, `results/logit_adjust/SCORECARD.md`): LA1 ✅ LA2 ✅ LA3 ⛔ LA4 ✅.**
Scale − fitted-t Menon LA: +0.21 (Vaihingen) to +6.65 (UAVid), ≥ +0.5 in every draw on 4 of 5 → **the scale is mostly NOT
class-prior correction**; fitted-t LA adds −0.47 to +0.14 over thresholds; Menon t=1 is BELOW thresholds on 5/5 (−10.16 to
−0.24; UAVid `tree`, 25% of pixels, collapses — it demotes frequent classes). ⭐ Descriptive, not a prediction: LA with the
prior from the published PREDICTIONS (label-free prior, 1 fitted t) reaches 64.27 vs scale 64.82 on UAVid, part of it on
Potsdam/DLRSD. Cost (R6): window c/a ×1.09 / ×1.10 s/tile, 5.4 → 5.7–5.8 GB, 1 encoder pass either way; lever-1 fit ≤ 1 s,
lever-2 fit 1–14 min CPU per draw. Both in `paper_audit/` (Table la, cost sentence in sec:context), macros
`numbers_finish.tex` from `scripts/make_finish_macros.py`; Menon bib added. 21 pp.
⏳ **CROSS-TILE ATTENTION PRE-REGISTERED 6 Nov (`8daad3c`, `prereg/predict_xtile_attn.md`):** training-free; in SAM 3's 4
global ViT blocks the tile also attends to its neighbours' keys/values (true RoPE offsets, band 36/12 tokens) at the tile's
own scale. Arms a, k, k12, kf (flat), ke (wrong place), c (window). ⭐ K1 LoveDA k − a > 0; ⭐ K2 k − kf > 0 on ≥ 2 of 3
(K2 ⛔ closes it). CPU self-test passes on the vendored sam3. ⚠️ The SAM 3 model lives in `model.processor.model` (not a
registered submodule) and `set_image` runs under `inference_mode`. `nohup bash scripts/run_xtile_attn.sh > ~/logs/xtile.log 2>&1 &`
⏳ **IDEA 1 PRE-REGISTERED 6 Nov (`prereg/predict_amortcal.md`, `scripts/amortcal.py`):** learned ZERO-target-label
calibration. kNN (k 10) maps a class's unlabelled score histogram to its local-precision curve, trained on the other
datasets' labelled cells (leave one dataset out); τ from the threshold law with K = N(0). ⭐ P1 curve err ≤ 0.05 on ≥ 3
of 5; ⭐ P2 beats published τ on ≥ 2/3 cells with median ≥ ½ of lever 1's. P1 ⛔ + P2 ⛔ closes it. CPU, recorded caches:
`nohup bash scripts/run_amortcal.sh > ~/logs/amortcal.log 2>&1 &`. ⚠️ UGDMoE and TMPA (CVPR 2026, prompt TTA) NOT read
in full: this session's network blocks MDPI/CVF/arXiv; environment `FreeTraining-OVSS` now allows them for new sessions.

**Rules from now on:**
1. Never call a method "training-free" if it needs target-domain labels; say "few-label" and show the label-budget curve (5/25/50/100/200) in the main text.
2. A contribution sentence must name something NEW; listing known parts plus "we do not claim them" reads as no novelty.
3. Every reported limitation needs an analysis or a mitigation next to it, or it becomes the reviewer's weakness.
4. Any per-class score adjustment must be compared against post-hoc logit adjustment (prior-based, Menon 2021) and an additive bias, on the same labels and objective.
5. Every input-side change (context window, TTA, extra model) needs a cost table: s/tile, GPU memory, forward passes.
6. A component whose gain varies by dataset needs a stated, tested rule for when it helps, or it is presented as a sensitivity, not as a contribution.
7. Show generality across sensors/resolutions for every inference-protocol claim.
8. Write for a reader who has never seen this repo: define each term once, one story per section, fewer numbers per paragraph.
9. ⭐ The proposed map-context architecture (`explainer/progress_figs/arch_proposal.pdf`) inherits R2 and R3: it also needs target labels. It must report a cross-domain arm, unseen-class mIoU, and the label curve, or it will draw the same reviews.

### ⛔⭐ GSD AS A HIDDEN CHOICE — SCORED 27 Oct: G1 ⛔ (LoveDA only) G2 ⛔ G3 ⛔ G4 ✅ G1v ⛔. `prereg/predict_gsd.md` §6

Same scenes at coarser GSD (area-average down by k, bilinear back; native GT); SAM 3, SegEarth-OV, ConInfer. Gates all ✅
(G0 exact on all three; G-t after A2, a class-NAME scorer fix made after scoring, numbers unchanged). ⛔ **Resolution does
not erode SAM 3's lead once both pipelines get equal calibration**: gap C LoveDA +5.78 → +5.96 (0.3 → 4.8 m), Potsdam
+13.90 → +21.47, Vaihingen +28.95 → +33.95. At published τ LoveDA's gap shrinks +9.33 → +2.81 (CI < 0) but that is the
**threshold** (branch "G3 ⛔ with G1 ✅"): SAM 3's lever 1 grows +1.28 → +6.15 with GSD, SegEarth-OV's stays ~+4.
Potsdam's gap at A GROWS (+9.83). ⛔ **GID's reversal is not resolution alone** (G2: +2.81 at 4.8 m). Descriptive only:
SAM 3's lever-1 gain grows with GSD on all three datasets; ConInfer degrades fastest.

### ⛔⭐ LOVEDA ID BLOCKS ARE NOT SPATIAL — SCORED 2 Nov: B1 ⛔ B2 ⛔ B3 ⛔ B4 ⛔ B5 ✅. `prereg/predict_loveda_blocks.md`, `results/loveda_blocks/`

Checked on the reassembled layout (`results/context_check/loveda_map.json`) after review v2 asked:
- only **12%** of adjacent val tiles share an id block, against 6% for random blocks;
- **36%** of evaluation tiles touch a calibration tile, against 37% for a random split.

⛔ **So every LoveDA "scene-disjoint" draw (prices, equal calibration, students) is in effect a random tile split.
Never write "calibration and evaluation never share a scene" for LoveDA.**
- LoveDA pair verdicts are unchanged under spatial 4×4 blocks (A1, 4 of 4, `results/calib_draws/pairs_loveda/`).
- ✅ **CALIBRATION DRAWS SCORED 2 Nov (`59cc3b3`): N1–N4 ✅ S1 ✅ S2 ⛔ S3 ✅ S4 ✅ P1 ✅.** @CALIB_DRAWS_RESULTS.md
  - ten draws + nested bootstrap, all 22 steps: headline unchanged (17 of 22 ≤ 200, median 5, 19 of 22 ahead;
    pooled median 12, nested 97.5th 22 ≤ 50). Table II now nested (`scripts/price_cells.py` feeds macros, Fig. 1, supplement).
  - LoveDA over spatial blocks: prices stand (5 of 5, median 8 vs 9); DEFF **4.62** (id blocks 8.24); flips 7 of 26
    (unchanged; the b8 ConInfer step re-scored from stored eqcal runs, `scripts/resolve_from_runs.py`, gate exact).
  - ⛔ **S2: calibration from whole other LoveDA regions makes 3 of 5 steps > 200.** A price holds for labels from
    the evaluated distribution only.
  - ✅ A2 (`970ea50`): LoveDA ConInfer b50 re-cached hist-only, V1 gate exact; its step 14 [7, 111], S-comp > 200.
- ⚠️ The id-block DEFF (8.24) still grows with block size, so the ids carry some ordering we could not identify.
- ✅ The pre-re-import history (16–18 Oct prereg commits e8c94cc, 0b8be61, d147962, 1878455, …) was still on
  GitHub, unreferenced; it is now pinned as branch `history/pre-reimport-oct18` (tip b44802f). Only
  `predict_spillover_vaihingen.md` truly first appears in `30a6fc9` (the re-import commit pre-registered it). Never delete that branch.

### ⛔⭐ GID (REAL 4 m) — SCORED 2 Nov: H1 ✅ H2 ⛔ H3 ✅ H4 ✅. @GID_RESULTS.md, `prereg/predict_gid.md`

SegEarth-OV3 vs SegEarth-OV on real Gaofen-2, tiles == SegEarth-OV3's converter (P0), our vocabulary (no repro gate),
calibration from 30 other GID images. Full mIoU at A 32.81 vs 42.48 (reversal reproduced, wider). Land gap **−15.12 → −5.82
[−9.21, −2.43] under equal calibration: the reversal SURVIVES** (62% absorbed). Absorbed part = `built-up` (SAM 3 IoU
7.88 → 59.58, a threshold effect); surviving part = `farmland` −14.5 (unmoved) and `meadow` −12.9. ⚠️ With our words SAM 3
is 9.4 below its published 42.2, CLIP 3.8 below 46.3: vocabulary may explain part. Sensor/region/labels confounded.
⭐ Restates the GSD claim: simulated resolution effect = threshold; the real 4 m reversal = part threshold, part evidence.

### ✅⭐⭐ THE PRICE LIST — SCORED 1 Nov: Q1 ✅ Q2 ✅ Q3 ✅ Q4 ✅. @PRICE_LIST_RESULTS.md, `docs/fig_price_list`

`prereg/predict_price_list.md` (+ A1: Vaihingen edge tiles sit at odd offsets in their window, base re-phased by
exact label match). Label-free choices priced in labelled tiles of lever-1 calibration on SAM 3: **Potsdam real
neighbourhood +5.04 (200 tiles buy +0.73), Vaihingen +3.51 (+2.16), UAVid one word +4.30 (+1.02) — all > 200**,
against a median of 12 for published method steps. Gates exact. ⭐ **This is the candidate headline of the paper.**
⛔ Word it as "selection of the published threshold is not reported", never "they tuned it on labels".

### ⛔⭐ CONINFER AT BATCH 50 + LOVEDA TRAIN-SPLIT PRICES — SCORED 1 Nov: C1 ✅ C2 ⛔ C3 ✅ T1 ✅ T2 ✅ T3 ✅. @B50_TRAINSPLIT_RESULTS.md

`prereg/predict_coninfer_b50_loveda_trainsplit.md` (`41f891e`), results `41d7150`. ⭐ **At its published batch (50)
ConInfer reproduces: LoveDA 39.79 (pub 39.33), Potsdam 50.52 (pub 49.99)** — the 2.34 gap was the batch; batch alone
is worth **+2.80 / +3.19** mIoU. ⛔ **C2: at equal calibration ConInfer-b50 keeps +1.60 land cover over SegEarth-OV on
Potsdam (3/3 draws)**; LoveDA +0.13. "No challenger keeps a lead" was a batch-8 statement; restate it. ✅ **A1 scored:
the Potsdam lead is in every draw but NOT resolved at the scene unit ([−0.28, +3.47]) → "no resolved challenger lead"
stands**; batch effect resolved (+2.7 to +3.5). Priced at batch 50: LoveDA step 10 tiles (was 2), Potsdam step now
positive, 74 tiles. **Headline with ConInfer as published: 17 of 22 steps ≤ 200, median 5** (batch 8: 16/21, 4). ⭐ LoveDA with TRAIN-split labels: every
positive step 1–7 tiles dearer (median 4 → 5), all still ≤ 200, backbone > 200.

### ✅⭐ PRICE ROBUSTNESS — SCORED 1 Nov: B1–B5 ✅. @PRICE_ROBUSTNESS_RESULTS.md

`prereg/predict_price_robustness.md` (after the ChatGPT/Gemini reviews), results `30ee99d`. Scene bootstrap (400):
pooled median 97.5th pct **15** tiles; median upper bracket 5. ⭐ **Equal budget: newer still ahead on 17 of 21
positive steps** (cheap ≠ unreal); ⛔ LoveDA SegEarth-OV → ConInfer reverses (−1.71 [−2.59, −0.85]). ⭐ CLIP published
τ never fires on Potsdam/Vaihingen/DLRSD (0.00%). Median reachable price 6.2 M labelled px. Paper Table II has both.

### ✅⭐⭐ LABEL VALUE, FIVE DATASETS — v2 SCORED 1 Nov: L5 ✅ L6 ✅ L7 ✅ L8 ✅. @LABEL_VALUE_RESULTS.md (end)

`prereg/predict_label_value_v2.md` (`464d4bd`), results `cf28b95`; Vaihingen/UAVid train splits re-cached hist-only,
gates exact (≤ 0.007). ⭐ **Pooled: 16 of 21 positive published steps ≤ 200 tiles, median 4** (same-split datasets
12, Vaihingen/UAVid 3). ⭐ Vaihingen's whole MaskCLIP → SegEarth-OV lineage (+4.10) = **4 tiles**. Backbone gap > 200 on
all 5; five steps of +3.0 to +6.8 (Potsdam, UAVid, DLRSD) stay > 200. ⛔ "A dozen tiles" retired: the paper is now
*A Handful of Labelled Tiles* (`paper_audit/`, numbers from `scripts/make_price_macros.py`).

### ✅⭐ LABEL VALUE OF A PUBLISHED STEP — SCORED 31 Oct: L1 ✅ L2 ✅ L3 ✅ L4 ✅. @LABEL_VALUE_RESULTS.md

`prereg/predict_label_value.md`, `scripts/run_label_value.sh` (CPU, recorded fair-eval caches; gates exact, 0.00).
LEV = labelled calibration tiles (lever 1) the older method needs to reach the newer one's published land-cover mIoU
on the same tiles. ⭐ **8 of 12 positive published steps are worth ≤ 200 tiles, median 12**; on LoveDA every CLIP-lineage
step is worth ≤ 17 (4 of 5 ≤ 8). Control: the SAM 3 backbone gap is > 200 on all 3; the whole 2022→2025 lineage too.
⚠️ Lever 1 only (upper bounds), LoveDA/Potsdam/DLRSD only; small budgets dip below the published setting on DLRSD and
for SAM 3. RSCLIP wave 2 also done: R1–R4 ✅ (no surviving lead, 4 datasets). CPR-SAM3 and wave 3 paused.

### ⏳ AUDIT WAVE 2 PRE-REGISTERED (28 Oct): CPR-SAM3 and RSCLIP. `prereg/predict_audit_wave2.md` (`34eeb1f`)

Two more 2026 methods with public code under the fair-eval draws. **RSCLIP** (JSTARS 2026) vs SegEarth-OV, rungs A/B/C
(its released config runs plain SegEarth-OV; we set `model_type=RSCLIP`; LoveDA arm with SegEarth-OV's vocabulary
separates its one extra word). **CPR-SAM3** (unpublished, on SegEarth-OV3) emits labels only: CPR-pub and CPR-cal (its
output family chosen on the 200 calibration tiles) vs SegEarth-OV3 A and C, plus a transduction arm (prototype bank
from the scene's own half vs the other half). ⭐ H: ≤ 2 of 6 primary pairs keep a surviving land-cover lead.
Setup `bash scripts/setup_cprsam3.sh` (needs DINOv3 **LVD-1689M** ViT-L, not SAT-493M); run
`nohup bash scripts/run_audit_wave2.sh > ~/logs/audit_wave2.log 2>&1 &` in the coninfer env.

### ✅ `tools/eqcal/` RELEASED AND VERIFIED (27–28 Oct): the equal-calibration protocol as a numpy-only tool

`pip install ./tools/eqcal`; `python -m eqcal report|compare|selftest`. Report card: rungs A/B/C on shared draws, catch-all
share, recovery, scene-unit SE + DEFF, fitted τ/w, six-choice checklist; `compare` refuses mismatched tiles/labels/draws.
✅ Exact vs `fair_eval.py` on synthetic data (3 split modes) and on **9 recorded runs** (draws, IoU at every rung, τ, w).
⚠️ On 4 runs (SAM 3 / ProC-SAM3, LoveDA / Potsdam) the rung-C recovery counts differ from the 18 Oct records by ≤ 34 px;
`fair_eval.py` re-run today differs identically and eqcal equals it (`results/eqcal/check.md`). Cause untested (argmax ties).

### ⭐ ONE PAPER NOW: `paper_audit/` (22 Oct) — paper_tgrs + paper_context merged into the audit

*What the Leaderboard Does Not Report: A Pre-Registered Audit of Training-Free OVSS in Remote Sensing.* One section
per unreported choice: threshold + label budget (levers, law, equal-calibration ranking Kendall +0.81–+1.00, challengers
absorbed 4/4, label-free bound, student), vocabulary + label space, the crop (context, controls, 4 pipelines, scale,
LoveDA, spillover), the batch (ConInfer), the statistical unit (DEFF 3.23–8.24, 7/26 steps). 11 pp, 0 errors / undefined
/ overfull. Numbers: `../paper/numbers.tex` → `../paper_context/numbers.tex` → `numbers_audit.tex` (new macros, each
sourced). ⚠️ The 10 new genre / spatial-validation bib entries are abstract-level only; supplementary is now `paper_audit/supplementary.tex` (tables generated by `scripts/make_supp_tables.py`); formerly
`paper_tgrs/supplementary.tex`. `paper_tgrs/` and `paper_context/` are kept as sources, not deleted.

### ⚠️ LOVEDA CONTEXT SCORED (22 Oct, `a0733e7`): L1 ✅ L2 ⛔ L3 ⛔ L4 ✅ L5 ✅ → content gain only. @SPILLOVER_RESULTS.md §12

G0 47.80 vs 47.80. c − f **+2.19** [+0.94, +3.44] (4/4 components); c − a +0.67 n.s. (1536: +0.93 n.s.); f − a −1.52. ⛔ **Full mIoU c − a −2.26, CI < 0**: `background` 47.52 → 27.68. ⭐ **Tile isolation understates SAM 3 only where tiles are smaller than its 1008 input (Potsdam/Vaihingen); on LoveDA's 1024 tiles the window's resolution cost cancels the neighbourhood.** Original prereg block:

### ⏳ LOVEDA CONTEXT PRE-REGISTERED (22 Oct): `prereg/predict_context_loveda.md`

LoveDA val reassembled by edge matching (`results/context_check/loveda.md`: 91.7% in a 2×2 block, 0 conflicting squares;
context from VAL tiles only). SAM 3, 1,236 tiles with a full 3×3 val neighbourhood, window 2048 (a,f,c) + 1536 (f,c).
L1 c−f > 0, L2 c−a > 0 (LOW confidence: SAM 3 sees a 2048 window at 0.49×), L3 c₁₅₃₆−a, L4 f−a < 0, L5 ≥ 3 of 4
components. Jackknife over 4×4-tile blocks (only 4 components). `nohup bash scripts/run_context_loveda.sh > ~/logs/ctx_loveda.log 2>&1 &`.
iSAID deferred (no DOTA images, no disk).

### ⛔ DIRECTION G (geographic disparity) IS CLOSED — 17 Oct. @GEO_RESULTS.md

Prereg `prereg/predict_geo_disparity.md` (+ A1: 75 regions, not 73). OEM val, SAM 3, 384 tiles / 75 regions,
per-region behaviour directly standardised to the global class mix (raw per-region IoU is confounded by class
mix: 100% false flags on synthetic data). ⛔ **P0 fails: spread 6.37 vs permutation null median 6.06 / p95
6.81, p 0.269.** Tile sampling alone gives ~6 IoU points of per-region spread; at most ~2 points sd of true
region effect is consistent. **Any per-region OEM val number is mostly noise.** Not reopened on the train split.

⚠️ **Results files NOT summarised in this file — read before proposing anything:**
@HEIGHT_PRIOR_RESULTS.md (label-free name→height prior REFUTED, −2.38; labelled height +0.83 over both
levers, Potsdam only) · @CONTEXT_PADDING_RESULTS.md (real orthophoto context **+4.25 Potsdam / +2.82
Vaihingen, label-free, eval.py-verified**; the right neighbourhood, not scale) · @FEATURE_SCREEN_RESULTS.md ·
@JOINT_GROUNDING_RESULTS.md (closed) · @SELF_EXEMPLAR_RESULTS.md (absorbed) · @OPPORTUNITY_RULE_RESULTS.md
(closed) · @PROMPT_ENSEMBLE_RESULTS.md · @ERROR_CEILINGS_RESULTS.md · @POTSDAM_RESULTS.md.

### ⚠️ DIRECTION B (benchmark resolvability) — PHASE 2 SCORED, 17 Oct: narrows to a reporting recommendation. @RESOLVABILITY_RESULTS.md

Phase 1 prereg `0b8be61`, phase 2 `prereg/predict_resolvability_phase2.md`. 50 CLIP method×dataset cells re-cached hist-only;
⭐ **G4: all reproduced their fair-eval mIoU to 0.01**, 0 dropped; 60 method×dataset cells on disk.
✅ **DEFF of SegEarth-OV3: Potsdam 7.19, LoveDA 8.24, UAVid 7.00, Vaihingen 3.23** (DLRSD control 1.00).
⛔ **P2b (headline, new cells only) FAILS: 7 of 26 = 27% unresolved vs a 33% bar.** Branch: P1 ✅, P2b ⛔ →
**reporting recommendation, not a headline.** P2 (all cells) 10/29 = 34% passes only via phase-1 cells — do
not quote it. ⭐ What survives: **7 of 26 tile-significant steps (27%) lose significance at the scene unit**;
**UAVid val (7 flights) cannot resolve the lineage** (3/5 steps flip, MDE 1.77–6.11, 22–261 flights for 1 pt;
±6.5 for one method). ⛔ **P8 fails: pairing does not cancel scene variance even within one CLIP backbone**
(paired DEFF 5.74/3.12/6.59) — phase 1's SAM 3 pair (0.8–2.4) did not generalise. 5 steps run backwards and
are resolved, but 4 are already in SegEarth-OV's Table 1. ⚠️ LoveDA scenes are an id-block proxy (DEFF
4.45/8.24/16.38 at blocks 50/100/200). The run log's "P1 and P2 hold → proceed" used the phase-1 rule
(seventh "tables right, prose wrong"); scorer fixed. `scripts/resolve_phase2_status.sh` re-scores and pushes.

### ⛔ DIRECTION A (certified per-class precision) IS CLOSED — 17 Oct. @CERTIFIED_MAPS_RESULTS.md

Prereg `d147962`, 7 caches. Pixel-pooled precision certificates miss at 0.17–0.50 vs a nominal 0.10
on every non-vacuous class; **tile-level certificates hold on all 7, across held-out scenes, tight
(0.13–0.18 vs δ 0.20), keeping 30–62% of held-out pixels**; scene-level ones are valid and nearly
empty at 90% precision with ≤ 20 scenes. ⛔ P6 (scene dependence breaks tile certificates) 0 of 6:
images-as-units, standard conformal practice, already suffices — **no RS-specific novelty**.
⚠️ My "rated" rule let vacuous certificates (keep nothing) count as valid; the CLIP rows' low PIX
rates are that artefact. Next: direction B (benchmark resolvability), its own prereg.

### ⭐⭐ NEW DIRECTION (12 Oct): A REALISTIC EVALUATION of training-free OVRSS — `prereg/predict_realistic_eval.md`

The paper is being reframed (agreed with the guide) from "our method" to **"does the published ranking of
training-free methods survive equal supervision?"** (precedent: Oliver et al., NeurIPS 2018). Proposal:
`explainer/proposal_realistic_eval.pdf`.
- **Methods:** six CLIP baselines as **SegEarth-OV's own reimplementations** (`model.model_type` =
  vanilla/MaskCLIP/SCLIP/GEM/ClearCLIP/NACLIP, `feature_up=False`, `cls_token_lambda=0`; only the attention
  differs) + SegEarth-OV, ConInfer, SegEarth-OV3, ProC-SAM3. Original SCLIP/ClearCLIP/NACLIP/ProxyCLIP repos are
  the same mmseg-1.x lineage but ship no remote-sensing configs (checked 12 Oct).
- **Protocol:** A published setting / B + per-class τ / C + per-class scale, fitted on **200** tiles, split seeds
  0–2 with the split code copied from `student_distill.py` (same tiles as the recorded SegFormer students).
  ⚠️ The earlier audit used `argmax_reorder.py` 5-fold = calibration on 4/5 of the tiles, not 200.
- **Code:** `scripts/fair_eval.py` (one method), `scripts/fair_compare.py` (pairs methods; refuses unless draws
  and ground truth are identical; Kendall τ and spread per family), `scripts/run_fair_eval.sh` (run in the
  **coninfer** env; phase 1 = LoveDA + Potsdam), `scripts/test_fair_eval.py` (18/18). `coninfer_cache.py` gained
  `--cfg-options`, `--cache-stride`, `--extra-module`. `--grid-stride` puts caches of different strides on
  identical pixels.
- ⛔⛔ **PHASE 1 (13 Oct): R1 AND R2 BOTH FAIL — the ranking SURVIVES equal calibration.** CLIP-family Kendall
  τ(A, C) **+0.87** on LoveDA and Potsdam; spread 9.62 → 9.21 and 13.18 → 9.27. R3–R6 ✅ (every method gains,
  SegFormer on the same 200 labels beats all, SAM 3 − best CLIP ≥ +5.4, ConInfer/ProC-SAM3 keep no lead).
  Branch: progress in the CLIP lineage is real; the headline narrows to the other hidden factors.
- ⭐ Observations (not predicted): calibration (+6.3 to +9.7 per CLIP method) is worth more than most single
  published steps (calibrated SCLIP > uncalibrated SegEarth-OV and ConInfer, both datasets), but it is
  uniform, so it does not reorder. ⭐ **Potsdam's published τ = 0.1 cannot fire for CLIP pipelines** (softmax
  over 6 classes ≥ 1/6): lever 1 recovers exactly 0.00% there.
- ⛔ **G0 fails for SCLIP, GEM, MaskCLIP, vanilla** — all ABOVE published (Potsdam +5.48/+4.38/+3.19/+18.28);
  ClearCLIP and SegEarth-OV match. Hypothesis: SegEarth-OV's `ignore_residual=True` (ClearCLIP's idea) is given
  to every baseline. ⏳ `prereg/predict_residual_check.md`, `scripts/run_residual_check.sh` (~1 GPU h).
- ✅ **RESIDUAL CHECK (13 Oct): Q1 Q2 Q3 all hold.** With `ignore_residual=False` the four baselines reproduce
  SegEarth-OV's Table 1 in **8/8 cells, largest gap 0.06**; ClearCLIP falls −5.63/−12.11 (control). The published
  table is NOT wrong (residual removal is ClearCLIP's idea); it is a decomposition: given to all, SCLIP/GEM/ClearCLIP/
  NACLIP sit within ~1.6 of each other, ClearCLIP's attention adds nothing over SCLIP (−0.18/−1.20), and about half of
  SegEarth-OV's Potsdam lead over SCLIP (+10.5) is residual removal. Post hoc. ⏳ Pre-registered branch: faithful
  re-run, `CLIP_METHODS=vanilla-pub,MaskCLIP-pub,SCLIP-pub,GEM-pub`, family `CLIP-published`, same R1/R2 bars.
- ✅ **FAITHFUL RE-RUN (13 Oct): verdict unchanged.** `CLIP-published` Kendall **+0.96** LoveDA / **+1.00** Potsdam,
  spread ratio 0.93 / 0.67 — R1, R2 fail again. Calibration absorbs ~half of residual removal's Potsdam value
  (SCLIP +5.75 → +2.68 land cover). ⏳ Potsdam `GEM-pub` OOM'd (rerun). ⚠️ **Vaihingen G0 breaks the pattern**:
  residual-REMOVED MaskCLIP/SCLIP already match published there (24.76/27.63 vs 24.7/28.4); wait for Vaihingen `-pub`.
  ✅ **Resolved: Vaihingen `-pub` 4/4 within 0.06 → 12/12 cells over 3 datasets.** The removed-residual "matches" were
  coincidences (removal moves MaskCLIP +0.06, SCLIP −0.73 there).
- ⛔⛔ **PHASE 2 (13 Oct): R1, R2 FAIL on Vaihingen and DLRSD too — 4 of 4 datasets.** CLIP Kendall **+1.00 / +1.00**;
  spread GROWS 3.74 → 7.88 (Vaihingen, SegEarth-OV +12.68) and 9.31 → 10.62 (DLRSD). R3–R5 ✅. LoveDA ProC-SAM3
  −0.65 → −0.11 vs SegEarth-OV3. Only the 2026 challengers move in rank. ⚠️ My interim "Vaihingen may reorder" was
  read off 5 of 6 methods and is withdrawn. Outcome table in `prereg/predict_realistic_eval.md`.
- ⭐ **UAVID (15 Oct), 5th dataset:** Kendall +0.81 / +1.00 (R1 fails) but **spread HALVES, 8.32 → 3.95 (0.47) and
  14.70 → 6.12 (0.42) — R2's bar met for the first time** (SegEarth-OV gains +3.05, older methods +4.4 to +11.6).
  Verdict across 5: order survives 5/5, spread collapses 1/5, grows 2/5. ⚠️ 70 frames / 7 flights. A gt_digest
  refusal caught SAM 3's stride-4 UAVid caches read as stride 1 (no `_meta.json`); `set_cache_stride.py` fixed it.

### ⭐ NEW LINE: AUDIT OF 2026 SAM 3 METHODS — evidence or calibration? @AUDIT_PROCSAM3_RESULTS.md, 3–4 Oct.

Plan `RESEARCH_DIRECTION_AUDIT.md`. Absorption test: give baseline and challenger the SAME ~200-tile
calibration (both levers, identical folds) and see whether the challenger's gain survives.
ProC-SAM3 (2606.21863) reproduced exactly (LoveDA **46.06**/46.1, Potsdam **58.83**/58.8) after five
fixes to its released code (`scripts/procsam3_run.py` freezes the shipped prompt pool;
`patch_procsam3_paths.sh`). Cache `procsam3_cache.py`, rule check 0 px differ on both.
⭐ **Land cover only, after calibration: LoveDA −0.42 ± 0.32, Potsdam −0.27 ± 0.44 — ABSORBED on both**,
though its published gaps were −1.27 and +0.95. ⛔ Potsdam's full-mIoU lead survives (+0.68) but is
**entirely `clutter`** (+5.41 → +0.90 mIoU), which `--objective real` never calibrates — the protocol
cannot speak to it. ⛔ Its named mechanism (grass↔tree) is refuted: `tree` −1.28. ⛔ `barren` −3.07
survives on LoveDA (worse evidence). ~6× inference cost. ⚠️ Two of my gates/branches were badly
posed (LoveDA G2 old fold partition; Potsdam branch mechanism). ⭐ **`--objective all` arm (prereg `2158a9b`)**: calibrating `clutter`
shrinks its gap **+5.41 → +3.72** (Q1 ⛔, partly absorbed, no verdict); full +0.60 ± 0.88 (Q2 ⛔ narrowly,
all of it `clutter`); land cover **−0.02 ± 0.69** (Q3 ✅). Land-cover absorption holds under BOTH
objectives. ⛔ Q4 (the §9b trade in each arm) fails on ProC-SAM3.
⭐ **CLIP pair, @AUDIT_CONINFER_RESULTS.md (prereg `d14ca4f`): ConInfer vs SegEarth-OV on Potsdam** — identical
prompts/τ/catch-all. SegEarth-OV on our tiles **47.13** (published value not yet copied in, G0 open);
rule check 0 px, G3 ✅, ConInfer levers reproduce exactly. ⛔ **K0: no lead to test** (land cover −0.08 at
the published point). ⛔ **After both levers SegEarth-OV leads by 1.92 ± 0.66 on land cover, 0/5 folds**
(`tree` −6.31) — no prereg branch for that sign (a gap, recorded). ✅ K2: lever 1 +2.07 vs +1.99 —
per-class τ pays on a THIRD pipeline. ⭐ Both challengers' only Potsdam edge is `clutter` (+5.41, +5.30).
⚠️ SegEarth-OV's SimFeatUp needs FeatUp's CUDA op; a tested pure-torch equivalent is used (~4 s/tile).
⭐⭐ **LoveDA: SegEarth-OV 36.92; ConInfer's land-cover edge at the published point +0.95 (L0 misses its bar by
0.05) is mostly `water` +10.48 → +1.56 after calibration; after both levers SegEarth-OV leads by 3.41 ± 0.93,
0/5 folds.** SegEarth-OV's lever 1 is **+4.41** (its τ 0.3 is badly off-level). ⭐ **Audit after 4 pairs: no
challenger keeps a land-cover lead under equal calibration (−0.42, −0.27, −1.92, −3.41).** Next: Vaihingen.

### ⭐⭐⭐ IDEA 3: A 200-TILE STUDENT BEATS CALIBRATED SAM 3 — survives scene-disjoint labels. @STUDENT_RESULTS.md, 7 Oct.

Prereg `208d1aa` + `predict_student_groups.md` (5/5 held). ResNet-18 students fused with SAM 3 at the argmax under equal 200-tile calibration.

Land cover Δ vs C (both levers), **scene-disjoint labels**, 2 seeds, every Δ same sign on both:

| dataset | PL fused *(label-free)* | SUP fused | SUP alone |
|---|---|---|---|
| Potsdam (images held out) | +5.02 | +8.84 | +6.09 |
| Vaihingen (areas held out) | +2.90 | +7.00 | +4.26 |
| LoveDA (id blocks, proxy) | +1.45 | +10.89 | +9.17 |

- ⛔ **The 200 labelled tiles are worth more as training data than as calibration.** The paper's training-free framing must concede this.
- ⭐ Fusion beats both: SAM 3 adds +1.7 to +2.8 over the student.
- The random-split leak was real but small, and only for the student alone (Potsdam −2.6).
- ⚠️ LoveDA PL fused costs the catch-all −25 IoU; read full mIoU before quoting it.
- ⭐⭐ **Break-even budget measured (4/4 predictions held):**
  - The student alone beats calibrated SAM 3 from ~50–100 tiles (Potsdam, Vaihingen) and 100–200 (LoveDA).
  - **The fused rule is never below calibrated SAM 3 at any budget**: 11/12 cells win, and the 12th falls back exactly via α = 0. At 25 tiles it gives +6.25 Potsdam and +2.89 Vaihingen.
  - SAM 3's added value grows as labels shrink (FS − SS +5.7 / +5.2 / +21.3 at 25 tiles → +2.7 / +2.7 / +1.7 at 200).
  - ⚠️ LoveDA is monotone in SCENES, not tiles. SUP students are cross-fitted (N/2 each).
  - ⚠️ Prior art: foundation-model fusion for few-shot RS exists (FoMA, CVPRW 2024). The novelty is the equal-budget comparison and the break-even budget, not the fusion.
- ⛔⭐ **UAVid student (10 Oct, `predict_adaptive_fusion.md` part 2): ResNet-18 does NOT break even at 200 frames** (SS −3.89, 0/2; 20 flights = 20 scenes), SegFormer-B2 does (+1.69). **Fusion still wins at every N, both seeds: +0.71 / +1.20 / +2.44 / +2.33 (25/50/100/200), SegFormer +4.20**, and SAM 3's share FS − SS **+6.2 to +8.2** is the largest in the project. ⛔ `human` −7.20 / −3.03 under fusion. No per-tile room (tile oracle 68.38 < FS 69.09; AG −0.35).
- ⛔ **ADAPTIVE FUSION IS CLOSED (10 Oct, `predict_adaptive_fusion.md` part 1): D1 fails.** AG is below FS on all 4 datasets (−0.18 Potsdam, −0.96 DLRSD, 0/6 and 1/6 runs above FS) although the per-tile ceiling is real (+2.36, +5.76). CW adds only +0.03 to +0.22 (D4 ✅). FS stays the method. ⛔ DLRSD student alone 68.53 > FS 68.01, invisible to calibration (FS+ chose fusion 6/6).
- ⛔ **CROSS-DATASET STUDENT FAILS ITS TEST (12 Oct, `prereg/predict_crossdata_student.md`, guide's proposal).** One SegFormer-B2 on DLRSD + UAVid + Potsdam + Vaihingen (5127 tiles, mapped to LoveDA by `configs/crossdata_loveda.json`), all 1669 LoveDA tiles, ZERO LoveDA labels: student alone **28.26** land cover (gsd) / 19.62 (native) vs SAM 3 **47.68**; fused at the pre-registered α = 1 **−2.72**; ⛔ **oracle α = 0 in all 4 runs** — other datasets add nothing to SAM 3 on LoveDA. Loss is `agricultural` −19.89 (28.58% of LoveDA, 0.86% of training px, DLRSD only); `forest` +2.69, `water` +2.14. X0 X1 X3 X4 ✅, X2 X5 ⛔. ⭐ **SAM 3 stays the zero-label choice; the in-domain 200-tile student the few-label one.** Presence: water/barren/agricultural only in DLRSD (`results/crossdata/presence.md`).
- ✅ **Stronger student, SegFormer-B2 (`prereg/predict_student_segformer.md`, 5/5 held):** SS +7.12 / +5.94 / +10.78 (ResNet +6.09 / +4.26 / +9.17), FS +9.18 / +7.80 / +11.59, SAM 3's share FS − SS shrinks to +2.06 / +1.86 / +0.81 but stays positive everywhere. `scripts/segformer_lite.py` (pure torch, matches HF to 2e-6). ⚠️ First Vaihingen run void: the runner picked `vaihingen_ctx_full`; the C gate caught it.
- ✅✅ **VERIFIED END TO END by eval.py (`prereg/predict_student_e2e.md`, E1–E4 ✅), SegFormer-B2 seed 0:** full mIoU Potsdam 57.88 → 62.30 → **69.61**, Vaihingen 60.76 → 62.36 → **72.49** (all 398 val tiles, so like-for-like with the published 60.8), LoveDA 47.58 → 48.73 → **60.60**. Every rung within 0.03 of the cache, every class within 0.10. Segmentor `student=` option + `scripts/student_fuse.py`. ⚠️ Vaihingen full includes `clutter` +20.72; land cover 71.64 → 73.73 → 81.74.

### ⛔ IDEA 2, CROSS-MODEL AGREEMENT, IS CLOSED — label-free thresholds closed by a THIRD route. @AGREEMENT_RESULTS.md, 6 Oct.

Prereg `4ebacb7`. Dawid–Skene over SAM 3 / SegEarth-OV / ConInfer votes on unlabelled tiles, the target's own (pred, bin) as a 4th annotator (EM), then the usual τ fit. 2 datasets × 3 targets.
⛔ I1 0/6 (DS best 44% of M; SAM 3 target −3.13 LoveDA, −1.46 Potsdam).
⛔ I2 0/6: even the LABELLED ceiling P\* misses the ±0.05 curve spec (0.066–0.173).
⭐ **Reason measured: errors are correlated GIVEN THE CLASS, φ +0.16 to +0.42 on every pair**, highest for the two CLIP pipelines (I4 ✅).
⚠️ Unregistered: the consensus baseline lifts the weaker CLIP models (LoveDA SegEarth-OV +4.21) but not SAM 3. That is pseudo-labelling by a stronger model; not claimed.
⭐ **Three routes now closed with measured reasons:**
- own scores, curve error 0.111;
- transfer, appearance shift;
- agreement, correlated errors.

**The ~200-tile cost is irreducible.**

### ⛔ IDEA 1, LABEL-SHIFT THRESHOLD TRANSFER, IS CLOSED. @LABEL_SHIFT_RESULTS.md, 6 Oct.

Prereg `e1d1127`. Reweight source P(pred,bin|class) by target priors from unlabelled predictions (MLLS/BBSE),
refit τ. 10 pairs, 4 datasets, 3 pipelines. ⛔ L1: TRUE-prior ceiling closes ≥50% of copy→matched on only
**2 of 7**; ⛔ L2: label-free beats copying on **0 of 8** (−23.81 at worst); ⛔ MLLS priors worse than none on 7/10.
⭐ **Reason measured: class-conditional score distributions shift 1.8–6.3× the noise floor on 9 of 10 pairs —
RS threshold miscalibration across regions is APPEARANCE shift, not class-mix shift.** Only UAVid train→val
(0.8×) is label shift, and copying already works there. Branch fired: no second reweighting scheme.

### ⛔ THE PAIRWISE PROMPT CHECK IS CLOSED TOO. @VOCAB_PAIRWISE_RESULTS.md, 3 Oct.

All 60 single-word LoveDA decisions vs published, prereg `e2be57c`. ⛔ **P1: exclusivity agrees on
16/28 scorable = 57%, p 0.29** — the earlier 4/4 was luck. It fails by the pre-stated CEDING mode, on
real classes: a narrower word gives contested pixels away, the neighbour wins by a wider margin, E
rises, mIoU falls (`barren` 0/6, `sand` ΔE +0.047 / ΔmIoU −5.16). One-step selector **−7.67**. ⛔ Potsdam out of sample: **7/18 = 39%** (P4), selector −1.40.
⚠️ Coverage (a control) hit 82% — post hoc, NOT a lead. Catch-all decisions: 0 scorable.
⛔ **The one-class-per-pixel constraint cannot tell a removed collision from a class giving up.**

### ⛔ LABEL-FREE VOCABULARY IS CLOSED as a method (pairwise survival RETIRED, see above). @VOCAB_LABELFREE_RESULTS.md, 3 Oct.

Exclusivity E = mean winner-minus-runner-up margin, no labels. ⛔ As a SEARCH on LoveDA's 36-word
pool: **36.20** vs k1 40.89 / published 47.37 (kill bar 44.13) — it rewards words that grab the
undetectable catch-all. ✅ As a PAIRWISE check it agreed on **4 of 4** scorable swaps (UAVid val/train,
DLRSD field, chaparral) and picked the label-best combination on both pair datasets (DLRSD 39.78 >
our reported 39.56). Coverage control wrong on 2/4. ⛔ Sum-to-one label-free scales: 0 of 4.

### ⛔ CLICK CALIBRATION IS CLOSED — the limit is K = N(0), not the clicks. @CLICK_CALIBRATION_RESULTS.md, 3 Oct.

Thresholds from simulated point labels (law plug-in: q from clicks, n(b) and K = N(0) unlabelled).
K1 kill line **2 of 6** (DLRSD 102%, Vaihingen 96% of dense with 300 clicks/class) → closed.
⭐ Clicks track the `law_Khat` ceiling everywhere; that ceiling is low where K = N(0) is wrong.
⛔ **K = N(0) costs 0.01–0.33 only IN-SAMPLE; held out 0.75 LoveDA, 0.72 UAVid, 2.80 ConInfer.**
Both papers corrected (`\clkKheldLove`). A K-from-labels follow-up needs its exact-K ceiling first.
⚠️ **TGRS paper: `paper_tgrs/` (9 pp) + `paper_tgrs/supplementary.tex` (37 pp)**, 3 Oct.

### ✅✅ UAVid IS A FOURTH DATASET AND LEVER 1 PASSES ON IT. @UAVID_RESULTS.md, 14 Sep.

Baseline **56.86** against a published **54.7** (⚠️ **+2.16, unexplained** — same code,
config, vocabulary and thresholds; their `data_prefix` points at a split with no public
labels and no prep doc exists, so it is not resolvable from the release. Report both, as
the ConInfer row does at −2.34). Labels verified to the pixel: 0 ignored, and the
597,196,800 total decomposes exactly as 40 frames at 3840×2160 + 30 at 4096×2160.

| | mean | sd | folds+ | mean−2sd | gate |
|---|---|---|---|---|---|
| LoveDA | +1.18 | 0.45 | 5/5 | +0.28 | ✅ |
| ⭐ **UAVid** *(200 frames, 20 scenes, group-disjoint)* | ⭐ **+1.34** | **0.39** | **5/5** | ⭐ **+0.56** | ✅ |

⭐ **Fourth pipeline/dataset where per-class τ works**, and the only one where **no class
loses**. Oracle **+1.40**, so the fit reaches essentially all the headroom. Both metrics
agree (+1.32 full, +1.23 excluded). **`human` carries it: +6.47**, at an oracle τ of ~0.00
— it discards **62%** of its pixels at **78.9%** precision, a +60.4 P−R gap, the largest in
the project.

⛔⛔ **THREE TRAPS, all of which produced plausible wrong numbers first:**
1. **`predict()` re-opens the ORIGINAL file and discards mmseg's `inputs`**, so a `Resize`
   in the test pipeline does NOTHING. UAVid's 3840×2160 frames OOM a 16 GB card. Fixed by
   `max_side` (default 0, strict `>`, `scripts/test_max_side.py`). ⭐ Costs nothing: SAM 3
   resizes to 1008² internally and its semantic head emits 288².
2. ⛔ **UAVid val is 7 flight sequences of 10 CONSECUTIVE frames.** A frame-level 5-fold
   straddles **all 7** groups and reported **+1.05 ± 0.86 (5/5)** where the truth is
   **+0.51 ± 0.95 (3/5)** — **the leak was worth +0.54 and two folds.** Its flat learning
   curve (+0.85 from 10 tiles) was the tell. Use `tau_cv.py --group-re`.
3. ⛔ **The Kaggle repack's "train" is 200 real frames + 400 `flipped*`/`shifted*`
   AUGMENTED copies.** An image and its own mirror in different folds is the same pixels on
   both sides. Use `--exclude-re '_(flipped|shifted)'`. Regex for both splits:
   `([a-z]+[0-9]*)(?=[-_][0-9]+$)`.

⭐ **`--cache-stride` makes big-frame datasets affordable**: a full-res cache stores an
*upsample* of a 1008² forward pass. Stride 4 is 16× less disk (118.7 → 7.4 MB/tile) and
recomputes the published-τ row at **55.49 against 55.48** — Δ0.01. Reported mIoU and
discard stay full-resolution, so the gate is untouched.

⚠️ **val (70 frames, 7 scenes) is UNDERPOWERED, not null** — fold baselines span 18 mIoU
points. It gives +0.51 ± 0.95; the same method on 20 scenes gives +1.34 ± 0.39. ⭐ `road`
goes **−3.11 → +0.72**, so per-flight threshold specificity is a small-sample artefact.
⭐ Calibration is positive from **~25 tiles (3 scenes)** against LoveDA's 200.
⭐ Catch-all share **16.16%** fills the gap between Potsdam 4.29% and LoveDA-urban 26.0%;
discard **6.81%** sits between Potsdam 4.69% and LoveDA 29.25% as §7 predicts.
⭐ **UAVid's catch-all INFLATES the headline** (59.03 against a real-class mean of 56.06) —
the first of three datasets to do so, because its clutter is a real visual category.
✅⭐⭐ **THRESHOLDS TRANSFER train→val: +1.03** (fit on 200 train frames, applied unchanged
to all 70 val). **71% of the destination oracle**, and ⭐ a global τ fitted the same way
gives only **+0.12** — the per-class *shape* is 89% of it. ⭐⭐ **Permutation control: a
shuffled assignment costs −3.08 and 0 of 200 draws reached +1.03.** ⭐ **25 tiles from 3
scenes reach +0.81** (worst draw +0.72). ⛔ `road` is the one class it costs (−0.68; train
fits 0.405, val's oracle wants 0.700) — fragile in every protocol. ⛔ **My named prediction
was wrong**: `car`, the only class whose discard moves between splits (28.92/22.73), came
back at +0.07.
⭐⭐ **AND THE TRANSFER RULE IS NOW LABEL-FREE.** §9b/§9e said "calibrate on the
distribution you will evaluate on" with no way to check in advance. Discard rate needs no
ground truth, and across four split pairs it orders the outcome: UAVid train→val 1.01×
ratio → **+1.03**; LoveDA train→val 2.04× → −0.12; LoveDA urban↔rural 2.1× → −0.40/−1.11.
⚠️ Four points, two datasets, mixed protocols — a consistent **ordering, not a law**. ⚠️ It
does not overturn §9f, which asked whether calibration pays *at all*, not whether a
calibration set transfers.
✅✅ **VERIFIED END-TO-END: `eval.py` 56.86 → 57.92 (+1.06)** against the cache's predicted
57.90, every class within **0.14** (larger than LoveDA's 0.04 because two fitted thresholds sit
at 0.000/0.015 where float16 binning is coarsest). Config written by `tau_transfer.py
--deploy-cfg` straight from the fit, never transcribed. ⭐ **Fourth dataset validating the
histogram instrument.**
✅✅ **LEVER 2 IS THE BIGGEST RESULT HERE: +5.89 ± 1.51 over lever 1, 5/5 folds,
mean−2sd +2.87** — the largest lever-2 gain in the project (LoveDA +1.16, Potsdam +4.92,
ConInfer −0.10). Group-disjoint folds, augmented frames excluded, all rungs evaluated
exactly. ✅ Rung B reproduces lever 1 at +1.54 ± 0.30.
⭐⭐ **The pre-registered mechanism was right and it is TWO CLASSES.** `prereg/
predict_uavid_lever2.md` named, before the cache existed, that **`vegetation` would take
w < 1 and `tree` w > 1** — they are the two green classes competing for the same pixels,
53.6/87.8 against 91.8/55.9. Measured **0.40 and 2.56, a 6.4× separation**, and they carry
**96.2%** of the gain (`tree` **+26.13**, `vegetation` **+13.50**). ⭐ This is the family no
threshold can reach: lowering `tree`'s τ cannot take back a pixel `vegetation` already won.
⛔ **U4 failed and the prereg's suspect-check was run** — gauge 1.0066, subsample gate 0.099
vs 0.15, lever 1 reproduces, and the three decisive classes are stable to **sd 0.01–0.02**
across five disjoint flight groups. U4 was badly posed: `w` is defined only up to a global
constant, and `building` is simply **not identified** (1.14–2.11 across folds, ΔIoU +0.09).
⚠️ **Never quote +5.89 without the per-class table** — two of seven classes are 96% of it.
⚠️⭐ **It may be repairing the VOCABULARY**: the class is *low vegetation*, the prompt is the
bare word `vegetation`, and a 6.4× reweighting between two prompts that do not separate is
what a bad prompt pair looks like. Cheap test, not yet run.
✅✅✅ **UAVid IS COMPLETE AND VERIFIED: 56.86 → 57.92 (lever 1) → 63.55 (lever 2), +6.69
total**, both parameter sets fitted on the TRAIN split and applied unchanged. `eval.py`
reports **63.5500** against a predicted **63.55** — exact — every class within 0.20.
Lever 2 transfers at **+5.64**, keeping **96%** of its within-split +5.89 and reaching 90%
of the destination bound. ⭐ **The scale transfers BETTER than the threshold** (lever 1 keeps
77% of its own) and **repairs the class the threshold hurt**: `road` −0.68 → +0.15.
⭐⭐ **Two checks answer the obvious objections.** (a) ⛔ The "two classes in an unweighted
mean" caveat was too pessimistic: **aAcc rises 79.24 → 84.81 (+5.57)** — pixel-weighted, so
a rare class cannot move it — and `tree`+`vegetation` are **37.7% of all pixels**, the
largest classes after `building`. (b) ⭐ **Precision AND recall both rise** (+0.60 / +4.92),
which `TTA_RESULTS` calls the signature of better decisions rather than redistribution.
⭐ **Lever 1 alone TRADES** (precision −1.07, recall +1.20); lever 2 pays the precision back,
because it is not lowering a bar, it hands the pixel to the class that should have won it.
`tree` 56.4 → **85.5** recall, `vegetation` 55.7 → **79.8** precision.
⚠️ **+8.85 over their published 54.7 is NOT our gain** — our reproduction is 2.16 high for
unexplained reasons. **Quote +6.69 over our own baseline.**
⛔⭐⭐ **THE VOCABULARY TEST IS DONE AND 64% OF LEVER 2's UAVid GAIN WAS THE PROMPT.**
`prereg/predict_uavid_vocabulary.md` (`b20eaf8`), one line changed, `vegetation` → **`low
vegetation`**, arity unchanged. ⭐ **The word alone is worth +3.53** (56.86 → 60.39), and it
is **surgical**: `tree` **+14.66**, `vegetation` **+11.14**, every other real class ≤ 0.04.
`vegetation` precision 53.6 → **71.5**, `tree` recall 55.9 → **72.8** — both predicted.
⛔ **V3 confirmed: lever 2 falls +5.64 → +2.03**, below the pre-registered +2.8 bar.
⭐⭐⭐ **BUT BOTH ROUTES END IN THE SAME PLACE: bad prompt + both levers = 63.55; one word +
both levers = 63.62 — 0.07 apart**, and per class within ~1. **Typing two words and fitting a
6.4× reweighting on 200 labelled frames are SUBSTITUTES.** Third substitution in the project
(TTA↔lever 2 was the first). ⛔ **`human` does NOT substitute** (+5.39 either way) — the word
cannot help a class that is merely too timid.
⛔ **V4 failed and its failure is the point**: the fit still wants a **5.04×** separation, so
the correction is unchanged in direction — there is just far less mass left to move.
✅ Lever 2 is **not** a null on the corrected prompt: +3.22 total, shuffles −2.82, 1.5% match,
**no class loses**.
⭐ **CORRECTED UAVid HEADLINE — quote this:** reproduction **56.86** (their vocabulary,
unchanged) · one-word fix **+3.53** *(its own result)* · **method +3.22** (lever 1 +1.19,
lever 2 +2.03) · final **63.62**, still above the Oracle's 59.7.
⛔ **The method's UAVid contribution is +3.22, NOT +6.69** — the earlier figure bundled a
prompt defect into the method. Consistent with LoveDA +2.32 and Potsdam +5.67.

### ⛔⭐ THE PROTOTYPE HEAD: real signal, NOT a verified method. @PROTO_HEAD_RESULTS.md, 30 Sep.

**The idea.** SAM 3's prompt-free encoder features (`vision_features`) rank tree against grass
better than its own text head does:
- pair AUC 0.885 against 0.875 from a plain mean prototype;
- DINOv3 adds nothing over them (0.926 = 0.926), so no second model is needed.

**The head.** At the argmax only, add a "looks like" vote:

`pred = argmax_c [log s_c + log w_c + α·cos(f(x), p_c)]`

- `p_c` is the mean feature of class c over labelled tiles.
- The threshold still reads the raw score.
- **This is Tip-Adapter's fusion (Zhang et al. ECCV 2022) moved to dense SAM 3 features. Cite it;
  claim no priority.**

Why it is outside lever 2's family: a per-class scale cannot change the tree-vs-grass pixel
ranking (AUC is scale-invariant), and the vote can.

⛔ **v1 was badly posed.** `s·exp(α(cos−1))` crushed 82–100% of scores into threshold bin 0.
Diagnosed and recorded; v2 was the only re-run.

⭐ **5-fold, from the cache, over both levers:** Potsdam **+1.87 ± 0.84**, Vaihingen
**+1.51 ± 0.45** (5/5 folds each; Vaihingen folds keep whole areas together). Grass/tree gain on
both, including the mirror-image starvation (Potsdam `tree`, Vaihingen `grass`).

⛔⛔ **END TO END, it does NOT verify on both** (`prereg/predict_prototype_e2e.md`):
- One deployment fit per dataset, on 200 / 344 labelled tiles.
- `eval.py` on 300 unseen tiles matches the cache on all 6 rungs, max 0.10.
- **Potsdam C′ − C = +0.14** (real classes −0.07; α fitted 64 against 32 in every fold).
- **Vaihingen +2.39**, but **`clutter` is 72% of it**; real classes +0.81, grass +3.49.
- **E1 fails. The 5-fold numbers are the development record; the measured numbers are what is
  reported.** The likely cause is fit-to-fit instability, which is not measured.

⛔ **NOT label-free.** Prototypes from SAM 3's own confident pixels (93–97% pure) fail on both
datasets:
- Potsdam +1.15, 5/5 folds but misses the gate by 0.07;
- Vaihingen −0.73.

Confident pixels are the easy ones. **Few-shot calibrated, not zero-shot.**

⭐ **Prototypes are cheap:** 10 labelled tiles give +2.47 of +2.80 (Potsdam, head alone), and
25 match the full set (Vaihingen, both levers). ⛔ **α does not transfer across sensors:**
Potsdam's 32 on Vaihingen costs −0.35. ⛔ **On Vaihingen the head alone is +0.05**; it needs
the per-class τ.

⛔ **CLOSED.** No second fusion form, no pseudo-label variant, no refit.

### ⛔⭐ FITTING THE VOCABULARY = FITTING THE SCALE. @VOCAB_CALIBRATION_RESULTS.md, 26 Sep.

Direction A: choose each class's words from a closed pool of 36 on the same labelled tiles as
the levers. The per-word cache (`cache_word_scores.py`) stores every word's score map, so any
vocabulary is the max over its channels. ✅ **The instrument is exact**: one cache reproduces three
eval.py runs (published 47.38, k1 40.90, k3 45.13) to 0.02, so on LoveDA **a word question is now
CPU work**.

⛔ **Closure fired (pre-registered, `07508de`).** 5-fold V − B **+1.00 ± 0.79, 4/5 folds**
(mean−2sd −0.58); on top of both levers VC − C **+0.25**. Peeking ceiling only **+2.26**: the
hand-tuned LoveDA vocabulary left little. ⚠️ Under the same stride-4 / 10k-px setup, lever 2 fails
its gate too (+1.25 ± 0.70 vs the recorded +1.16 ± 0.19). The words are not weaker than the
scale; the protocol is noisier.

⭐ **The words are real, not arity.** V beats the matched-arity control R+ in 4/5 folds, and R+
caught pure-noise words 0/5 in the synthetic test. The choices are stable: `barren`→`barren, soil`
5/5; `agricultural`→`farmland` 5/5; `road`→`highway` 4/5; and ⭐ **`background` drops its own name
5/5** (median presence 0.022; the model cannot see the word).

⭐⭐ **VERIFIED END TO END (P2, 200 cal / 1469 held out): words 49.02, scale 49.03, both 49.05.**
Every rung is within 0.05 of prediction; this is the ninth verified chain. **Fourth substitution
in the project** (TTA, UAVid's word, DLRSD `court`). ⛔ DLRSD's add-up remains the
counter-example. ⭐ **Deploy the scale, not the words**: same mIoU, better aAcc (63.69 vs 63.60),
and free, where the fitted vocabulary costs +28% inference time (16 prompts against 11).

### ⭐ WHAT IS LEFT AFTER BOTH LEVERS, priced. @ERROR_CEILINGS_RESULTS.md, 26 Sep.

At rung C, **wrong-class error dominates everywhere except LoveDA**:

- Potsdam 12.8% wrong-class vs 4.2% discarded;
- Vaihingen 12.2% vs 3.2%;
- DLRSD 23.6% vs 10.6%;
- LoveDA 11.3% vs 22.6%.

⭐ **Potsdam and Vaihingen: ONE pair.** Fixing `grass↔tree` alone is worth **+7.96 / +6.59**
(peeking), about half their wrong-class headroom.

⛔ **DLRSD is diffuse.** All wrong-class error is worth +40.08, but its worst pair only +1.08, so
no pairwise method reaches it.

⛔⭐ **A pairwise rule on SAM 3's scores is closed.** On `grass/tree`, lever 2's fitted ratio is
within **0.006** of the best possible ratio rule, and the scores separate the pair at AUC only
**0.83**. Any further gain on that pair needs **new evidence** (a second feature source), not a
new decision rule.

### ⛔⭐ SCENE-ADAPTIVE CALIBRATION IS CLOSED, AND WHAT SURVIVES IS A VOCABULARY RESULT. @SCENE_ADAPTIVE_RESULTS.md, 22 Sep.

The proposal's *"extend beyond one vector per dataset"* objective, priced by its ORACLE CEILING
before anything was built (the @DROP_CATCHALL_RESULTS.md rule).

| | DLRSD (21 scene categories) | Potsdam (14 source images) |
|---|---|---|
| C — one (w, τ) for the dataset | 44.59 | 63.52 |
| **G — one per scene group** | ⭐ **59.06 (+14.47)** | ⛔ **61.49 (−2.03)** |
| ⭐ **M — control: global vector, absent classes suppressed** | **57.29 (+12.71)** | **63.52 (+0.00)** |
| S — the WRONG group's vector | 33.83 (−10.75) | 61.23 (−2.29) |
| O / T — per-tile oracles | +15.62 / +7.76 | +5.53 / +6.70 |

⭐⭐ **88% of DLRSD's +14.47 is the CONTROL: knowing which classes a scene can contain, with the
global vector unchanged. Per-scene FITTING is only G − M = +1.77 — and on Potsdam it is −2.03.**
⛔ **So scene-adaptive calibration is closed; the surviving effect is a scene-conditioned
VOCABULARY**, `WEEK3 §7b`'s label-space locus arriving from the method side, and free at
inference (an unprompted class is a forward pass not run).
⛔ **Potsdam has no palette to restrict** (M = +0.00 exactly — all six classes occur in every
group), and there the wrong group's vector costs only 0.26 more than the right one: **its
per-group vectors carry no scene-specific information, they are overfitted on 14 tiles.**
⭐ DLRSD's gain lands on `field` 21.71 → **85.20**, `sea` 51.41 → **85.20**, `water` 45.94 →
**82.08** — ⭐ **`water` is the class BOTH levers harm (−2.73), repaired by the vocabulary.**
⛔ `chaparral` and `mobile home` stay at 0.00: presence cannot reach a class the model cannot
ground, where the scale can (§14).
⚠️ **Four caveats before quoting it**: DLRSD's taxonomy is unusually clean and its category is in
the filename; it needs the scene type at inference and **the wrong vector costs 10.75**; the
palette comes from 19 tiles; and it is cache arithmetic, not `eval.py`. ⭐ Rungs **P** (palette
from the tile's own labels) and **E** (`--err-rate`, a scene classifier that is wrong) now price
the middle two — run before any end-to-end verification.
✅ **Instrument check passed: `eval.py` 38.86 against a predicted 38.81** on the `agricultural`
configuration — the segmentor applies a 1e-6 class scale exactly as the cache says.
⛔⛔ **But a per-CATEGORY evaluation is STRUCTURALLY BLIND to this result**: the palette's cost is
local (DLRSD `beach` loses 4 of its 6 GT classes, fixed-denominator **−22.60**) while its benefit
is elsewhere — suppressing `field` in harbour tiles raises `field`'s DATASET-WIDE precision. The
pooled +12.71 is the only honest measurement, and mmseg reports 15 of 17 classes as `nan` on a
single category, which is the denominator artefact in plain sight.
⛔⭐ **"DEMOTE, DON'T DELETE" WAS TESTED AND IT LOSES: M − C goes +12.71 → +10.50 (×0.1) →
+7.45 (×0.3), monotone.** A factor `f` lets an absent class win wherever it clears a `1/f` margin,
and the suppressed classes are the over-firing ones — so **hard suppression is the setting**, and
the curve confirms the default rather than replacing it. ⭐⭐ **And the scene-classifier curve is
now measured, not extrapolated: 5% error costs 0.12 mIoU (+12.59), 10% → +11.51, 20% → +7.43,
40% → +3.41 — still positive.** ⛔ The earlier "−0.30 per 1%, vanishing near ~48%" linearisation
is withdrawn; the curve is convex and that rule predicted +0.71 where the truth is +3.41.
⚠️ What `beach` raises is still open, and it is a **per-class** question (*which* absent classes
are safe to delete), not a global softness knob. ⭐ And
under the palette `field` runs **97.38% precision at 37.69% recall**: its threshold was fitted
under competition that no longer exists, which is what rung G's +1.77 recovers.
⭐ **The per-tile headroom is real and unreachable**: Potsdam's per-tile oracle is +5.53 while the
scene label gives −2.03. `WEEK3 §9d/§9f` again — name a selector in advance or do not build one.
⛔⛔ **AND THE VOCABULARY RESULT IS DLRSD-ONLY — UAVid closed it, 22 Sep (@SCENE_ADAPTIVE_RESULTS.md
§9).** `prereg/predict_uavid_palette.md` (`3337682`) predicted a palette worth +0.5–3.0 led by
`human`; measured **M − C = +0.00**, with **0.00%** of pixels suppressed because nothing is absent
— all 7 classes occur in all 20 flights. ⭐⭐ **And the ORACLE palette, taken from each tile's own
labels, is worth +0.02**, so this is "there is nothing to see", not "our 5-frame palette was too
thin". ⭐ **THE PRECONDITION, now measured rather than guessed: a scene-conditioned vocabulary pays
iff scenes genuinely EXCLUDE classes, and 6–7 broad land-cover classes never do.** DLRSD (17 fine
classes, 21 *kinds of place*) is the only one of five datasets that qualifies. ⛔ Scene-adaptive
calibration is now closed on THREE datasets (DLRSD +1.77, Potsdam −2.03, UAVid +0.39) — and UAVid's
+0.39 is **noise**: its own error curve scores **+0.49 at 5% classifier error**, i.e. giving 5% of
tiles the WRONG vector beats giving every tile the right one. ⛔ UP5 failed and is informative:
the wrong flight's vector costs **3.39** while the right one gains **0.39**, an **8.7× asymmetry**
that argues against deploying per-scene calibration even where it is nominally positive.
⛔ **A sixth "tables right, prose wrong"**: the script printed *"per-scene calibration pays"* on
that run; `scene_oracle.py` now downgrades the verdict when any error-curve point reaches rung G.

### ⭐⭐ THE PER-CLASS THRESHOLD IS DERIVABLE — a closed-form condition. @THRESHOLD_LAW_RESULTS.md, 23 Sep.

⭐ **`d(IoU)/dτ = 0 ⟺ q(τ) = IoU/(1+IoU)`**, where `q` is the **LOCAL** precision at the
threshold — the fraction of the *marginal* pixels that are correct. Follows from
@SEPARABILITY_RESULTS.md: the argmax fixed ⇒ the objective separates ⇒ each τ is the peak of a
1-D curve ⇒ a peak has a first-order condition.
⚠️ **ATTRIBUTION, non-negotiable: this is the IoU form of Lipton et al. (2014)'s `F1*/2`
result** (`F1 = 2·IoU/(1+IoU)`). **Cite them; claim no priority.** ⭐ What is new is the
SETTING — their theorem assumes *calibrated* probabilities, and these scores are not.
✅ **Holds on 6 of 7 caches and BOTH backbones**, mean |q−q*| **0.014–0.097**; OEM fails at 62%.
⭐⭐ **AND IT DIAGNOSES TWELVE FAILED LABEL-FREE RULES**: they all used **aggregate** precision,
which misses the target by **5.2× to 29.8×** what local precision does, every cache without
exception. DLRSD `ship`: aggregate **0.910**, local at its own optimum **0.244**.
**They were measuring the wrong precision.**
⭐ **The raw threshold is backbone-specific and the condition is not**: LoveDA `building`
optimises at **0.220** under SAM 3 and **0.885** under ConInfer's CLIP; local precision 0.348 vs
0.330. **A τ transferred between pipelines is meaningless.**
⭐⭐ **THE SWEEP IS REDUNDANT**: a monotone (isotonic) precision curve recovers the swept oracle
on **52 of 54** classes, and rebuilding `IoU(t)` from that curve plus `K` — never consulting the
sweep — recovers **54 of 54**. ⭐ And `K` is nearly free: `K = N(0)` (pixels the model assigns
the class) costs **0.01–0.33 mIoU** on SAM 3 (⛔ **1.09 on ConInfer**, where `forest` alone
costs 3.09).
⛔⛔ **BUT THE LABEL-FREE STEP IS CLOSED, AND BOUNDED AT BOTH ENDS.** The curve needs **±0.05**
(costs 0.08 mIoU; ±0.10 costs 0.31). Four estimators — the raw score, cross-head agreement ×2,
a 2-component mixture — reach **0.111 to 0.529**, 2–10× too coarse; best fully unsupervised
result anywhere **0.67 mIoU** against a pre-set 0.5 bar. **0 of 7 caches pass.** Closure branch
was pre-registered and fires: ⛔ **no fifth proxy.**
⛔⭐ **On 5 of 7 caches the NULL wins** — assuming the raw score *is* the local precision beats
both clever proxies by 2–4×. It fails the bar too, but it is a caution for the obvious next idea.
⛔ **C5 was BACKWARDS**: cross-head agreement is biased **LOW**, not high, and @HEAD_FUSION_RESULTS
§3b says why — the instance head wins ≤3.3% of pixels for 5 of 6 LoveDA classes, so the heads
disagree on most *correct* pixels. **Sixth backwards/badly-posed prediction** after U4, D6, W6,
T4, I3.
⭐ **THE FREE REFRAMING, now in `paper/main.tex` §\ref{sec:law}: a per-class threshold IS a
per-class calibration.** Not N tuned constants — one rule applied to N differently-miscalibrated
score distributions. Same arithmetic, and it explains why the vector does not transfer.
⚠️ Four pre-registrations: `predict_threshold_law`, `predict_isotonic_threshold`,
`predict_threshold_reconstruct`, `predict_labelfree_curve`. **T3, T4, I3, I4, C1–C5 failed** —
read the scorecards, not the headline.

### ⭐ PIXEL ACCURACY — the picture improves, and lever 1 PROVABLY cannot move it. @PIXEL_ACCURACY_RESULTS.md, 18 Sep.

Every headline here is mIoU, a mean over CLASSES. `aAcc` is the mean over PIXELS, so a rare
class cannot move it — and it rises: **DLRSD 59.00 → 65.79 (+6.79)**, **Potsdam 76.99 → 80.76
(+3.77)**, UAVid 79.24 → 84.81. ✅ Gate: the instrument's own mIoU matches `eval.py` within
**0.06**, and DLRSD's `aAcc` matches to **0.06 / 0.01**.
⭐⭐ **THE THEORY: on a dataset whose discard target is UNSCORED, `aAcc` is monotone in τ** —
raising a threshold turns correct pixels into discards (−1) and wrong ones into discards (0), so
it can only fall. **The aAcc-optimal τ is 0 everywhere.** Lever 1 raised most DLRSD thresholds
(discard 5.88% → 12.78%) and pays **−0.49 aAcc** for **+1.77 mIoU**: the two metrics price
different things. ⛔ Potsdam does NOT obey it — `bg_idx` is the scored `clutter`, so a discard
can be correct, and lever 1 lands at −0.01.
⭐ **Under rung B a class's recall depends on its OWN threshold alone** (the argmax is fixed), so
a bar falls if and only if that class's τ rose — a reading rule for the per-class figure.
⭐ **Lever 2 is where the pixels come from** (+7.28 DLRSD, +3.78 Potsdam): `tree` +28.1,
`grass` +26.5, `bare soil` +22.6, `court` +21.1. ⛔ `water` −18.3 is a real loss (its IoU falls
too); ⭐ `airplane` −12.8 is INTENDED (precision 59 → 85, IoU +15.6).
⛔⭐ **The metrics DISAGREE on the wide search range, and that is the warning**: DLRSD
44.42 → 45.52 mIoU while aAcc goes 65.79 → **63.66**. Four rare classes (7.3% of pixels) gain
34 IoU; `buildings`/`water`/`pavement` (39.4%) pay. **A class-averaged metric can be improved by
decisions that make the average picture worse.**
⛔⛔ **AND LoveDA is the FOURTH dataset and the FIRST NEGATIVE — 22 Sep, @PIXEL_ACCURACY_RESULTS.md
§11.** On the 1469 reorder held-out tiles the chain reads **64.07 → 62.51 → 63.70**: the method
gains **+1.38 mIoU** and **COSTS 0.37 points of aAcc**. ✅ Gate passed on all three rungs, max gap
0.02. ⭐ **Three datasets improve on both metrics and LoveDA does not** — and it has by far the
largest catch-all (36.1% of GT, **42.90%** of labelled pixels assigned to it). `background` is
**scored**, so a pixel correctly left there is correct for aAcc; the fit lowers most LoveDA
thresholds and pulls pixels out of it (discard **42.90% → 33.47%**), and every true-background
pixel pulled out is a new error. **mIoU divides that cost by seven classes; aAcc weighs it by
pixels.** ✅✅ **THE PER-CLASS TABLE IS NOW READ AND THE DECOMPOSITION CLOSES TO 0.001**: the six
real classes contribute **+3.30** and `background` alone **−3.67** (recall **69.69 → 59.55**
across **36.17%** of pixels). ⭐ **Every real class improves** — `water` **+15.28**, `forest`
**+14.31** — and only `agricultural` loses, by 0.23. ⭐⭐ **AND §9h's OWN RECOMMENDATION RESOLVES
IT: over REAL-CLASS pixels only, LoveDA reads 60.89 → 66.06, +5.16.** So this is a **third**
instance of the catch-all artefact (after OEM's +22.67 inflating mIoU and LoveDA-urban's −3.51
deflating it), and the first in the **pixel** metric — **aAcc is artefact-free with respect to
RARE classes, which is not the same as artefact-free.** ⭐ Quote the full column as the headline
with the real-class column beside it. ✅ Unplanned fifth consistency check: rung A reproduces
`WEEK1 §7.6`'s per-class accuracy table to ~0.5 on a different split via a different script. ⛔ **The discard rate is NOT monotone across our own rungs: 42.90% → 33.47% → 35.05%** —
lever 2 *re-discards* 1.58 pp that lever 1 released, because changing the argmax changes which raw
score the threshold reads. **Never call the method "recovering discarded pixels" without this row.**
⚠️ UAVid needs no run — `eval.py` already gives every rung (79.24 / **79.52** / 84.81, UAVID §18).
⚠️ Only the per-class accuracy TABLES for LoveDA and UAVid are still missing. `scripts/pixel_accuracy.py`,
`fig_pixel_accuracy.py`, `fig_pixel_maps.py`; figures in `docs/fig_pixel_accuracy_*` and
`docs/pixel_maps_*`.

### ✅✅ DLRSD IS A FIFTH DATASET, AND THE ONLY ONE WITH NO CATCH-ALL. @DLRSD_RESULTS.md, 15 Sep.

2100 images, 256x256, **17 classes, 21 UC Merced scene categories x 100**. Pre-registered
in `prereg/predict_dlrsd.md` (`5081937`) **before any inference and before a config
existed** — SegEarth-OV3 publishes no DLRSD row and ships no config, so the vocabulary,
the threshold, the folds and the discard target were all ours and all fixed in advance.

✅✅ **VERIFIED END-TO-END: 37.27 → 39.04 → 44.42**, predicted **37.33 / 39.09 / 44.45**
— max Δ **0.03** on the headline, **44 of 51** per-class predictions within 0.20. Fifth
dataset validating the histogram instrument. **Total +7.15** on 1701 held-out tiles.

⭐⭐ **EVERY PIXEL CARRIES A REAL CLASS.** 137,625,600 = 2100 x 256 x 256 exactly, index
0 absent from all 2100 files, and no class is a background/clutter. **So DLRSD sits at
0.00% catch-all share** — below OpenEarthMap's 0.84% — and **three standing objections
cannot be raised**: the gain cannot be a repaired catch-all (full mIoU **is**
catch-all-excluded mIoU), the global threshold was not inherited (the oracle's best
possible single τ is worth **+0.04**), and the vocabulary was committed in advance.
⚠️ **The objection it invites instead: no published baseline to reproduce.** Say so.
⭐ Anchor: OVRSISBench reports DLRSD at 14.80–26.31 for training-free CLIP methods
against our 37.89 — plausible, **not a gate**, and mostly the backbone.

⭐⭐ **ONE THRESHOLD IS WORTH NOTHING AND SEVENTEEN ARE WORTH THREE.** Oracle: published
37.89 · best **global** τ **37.93 (+0.04)** · best **per-class** **40.88 (+2.99)**.
⭐ **LoveDA's global row is also +0.04.** The level is already right; the shape is wrong.
Fitted thresholds span **0.000–0.915**, the widest in the project — five classes want
τ ≤ 0.02 and seven want τ ≥ 0.30.

| | lever 1 | lever 2 |
|---|---|---|
| ⭐ **DLRSD** | ⭐ **+2.37 ± 0.63** (5/5, gate +1.11, **79%** of oracle) | ⭐ **+5.84 ± 1.03** (5/5, gate +3.78) |

⭐⭐ **Lever 2 here is BROAD where UAVid's was not**: **7 classes gain over 8 IoU**, top
two 45% and top four 74%, against UAVid's two classes at 96%. `grass` **+27.03**
(precision 53.5→82.5 **and** recall 32.3→58.8), `court` +15.76, `airplane` +15.62.
⭐ **aAcc rises 58.94 → 65.78 (+6.84)** — pixel-weighted, so no rare class can fake it.
⭐ **Precision AND recall both rise** (+8.73 / +1.95), and the split reproduces UAVid:
**lever 1 trades** (prec +10.98, recall −3.79), **lever 2 pays the recall back** (+5.74).
⭐ `airplane` is the cleanest per-class-τ case in the project: recall **97.65%** at
precision **59.03%**, fixed by τ = **0.955** → 85.05 / 84.87.
⚠️ **3 classes lose**: `water` **−2.73** (under BOTH levers), `cars` −1.28, `buildings` −0.08.

⛔⛔ **TWO PROMPTS ARE DEAD AND NEITHER LEVER REACHES THEM.** `chaparral` and
`mobile home` score **0.00 IoU** at every rung. `mobile home` gets the largest scale in
the vector (**2.488, at the grid ceiling**) and still reaches 0.29. ⛔⭐ **CORRECTED 17 Sep
(@DLRSD_RESULTS.md §14): the grid was binding.** A 0.10–10 range gives C − B **+6.88 ± 0.92**
(from +5.84) and `mobile home` **≥ 14.4 IoU** at a ~108x ratio over `buildings` (−4.41) —
80% of the extra gain. **`mobile home` is a SCALE problem, `chaparral` is a WORD problem.**
✅✅ **VERIFIED END TO END 18 Sep: `eval.py` reads 45.52 against a predicted 45.52**, every
class within 0.20, same 1701 tiles. ⛔⭐ **But it buys mIoU WITH PIXELS: aAcc 65.79 → 63.66
(−2.13).** Four rare classes (7.3% of pixels) gain 34 IoU; `buildings` −9.43, `water` −9.04,
`pavement` −2.76 (39.4% of pixels) pay. ⛔ **Headline stays 44.42 on the pre-registered
range**; 45.52 is reported as a measured SENSITIVITY to a hyperparameter nobody reports.
⭐ `mobile home` reaches **18.35** and `chaparral` **0.98**, so "two dead prompts" is now one.
⭐⭐ **POTSDAM'S RANGE WAS BINDING TOO: C − B +4.86 → +5.52 ± 0.41**, 5/5, **no class on a
boundary** so that range is settled there, and the correction is CLEAN — `tree` +23.36 at
w 6.17, `car` +6.17 at w 0.15 (both clamped before), every real class still improving and no
class paying. ✅✅ **VERIFIED END TO END 18 Sep: `eval.py` 63.82 against a predicted 63.84**,
classes within 0.20, same 1816 tiles — 57.60 → 58.35 → **63.82**, total **+6.22** (was +5.67),
and aAcc costs only **−0.28** against DLRSD's −2.13. ⚠️ `clutter` fits at 9.904, at the new
ceiling and NOT identified (`--objective real` does not score it) — never quote it.
⛔ **The wider range is a dataset-dependent TRADE, not a free upgrade.**
@ARGMAX_SCALING_RESULTS.md.
⛔⭐ **ALL FOUR DATASETS NOW MEASURED ON BOTH RANGES, and widening WINS ON TWO AND LOSES ON
TWO** — DLRSD +5.84→+6.88, Potsdam +4.86→+5.52, ⛔ **LoveDA +1.16 ± 0.19 → +0.97 ± 0.75**
(sd 4x, scales spread 145%, **fails the gate at mean−2sd −0.53**), UAVid +5.89→+5.65. ✅ Both
new arms reproduce their controls (B − A +1.18 ± 0.45 and +1.54 ± 0.30). **It is a
bias–variance trade: the extra room pays only where a class was clamped HARD** (DLRSD
`mobile home` ~108x, Potsdam `tree` 6.17). ⛔ **THE METHOD'S RANGE STAYS 0.40–2.50** — every
verified number uses it and it is the only setting clearing the gate on all four. The wide arm
is a four-dataset SENSITIVITY: an unreported hyperparameter worth **−0.19 to +1.04 mIoU**, and
on DLRSD the mIoU costs pixel accuracy. @ARGMAX_SCALING_RESULTS.md. **11.8% of the metric
contributing nothing, worth ~+3.5 mIoU if they merely performed averagely — more than
our whole method delivers here.** ⚠️ `field` is a third suspect (16.39% precision, 30.84%
of its pixels discarded). ⛔ **NOT fixed here, deliberately** — the prereg fixes the
vocabulary as published, and a vocabulary arm is a separate pre-registration.

⛔⛔ **FOLDS ARE STRATIFIED, NOT GROUP-DISJOINT — the opposite of UAVid, and measured.**
`dlrsd_class_map.py` found **5 classes live in ≤ 2 of the 21 categories** (`airplane`,
`dock`, `tanks` in exactly one), so category-disjoint folds would leave them with **no
calibration pixels** and the impossible ask would read as the method failing. New flag
`--stratify-re` gives every fold exactly 20 of each category. ⛔ **Which correction to
use is a property of the data, not a house style.**
⭐ Calibration is positive from **~100 tiles** (LoveDA ~200); n=10 and n=25 are negative.

⛔ **PREDICTIONS: four hold, three do not.**
- ⛔ **D1 FAILED.** Predicted discard < OEM's 3.78% (bracket 0.5–4.0%); measured **6.16%**.
  ⭐⭐ **The lowest catch-all share gives the SECOND-HIGHEST discard rate — WEEK3 §7's
  surviving half does not survive extrapolation to 0%.** Suspects, neither established:
  17 classes (vs OEM's 9) and **3.9x upsampling** of 256² tiles, a regime nothing else here
  has run. ⚠️ Residual is bimodal — mean 6.16%, **median 0.43%**, 34 tiles (1.6%) above 99%.
- ✅ **D3** holds by construction: with `bg` outside the class list the `real` filter removes
  nothing, so `--objective real` ≡ `--objective all`. A clean test of SEPARABILITY's mechanism.
- ⛔ **D4 half-failed.** Median fitted τ **0.150** is above the global optimum (0.070) ✅ but
  below LoveDA's 0.375 ⛔ — right direction, wrong magnitude.
- ✅ **D5** passes by **+2.33**: the oracle global bounds any fitted global at +0.04.
- ⛔ **D6 FAILED AND THE GATE WAS MINE AND BAD.** Rung-A spread **5.41** against a 3.0 bar —
  but the same statistic reads **2.31–5.41** across three partitions of the same data, so the
  range of five numbers cannot be a gate. Recorded as badly posed, like UAVid's U4, **not
  quietly relaxed.** ⚠️ Noise÷effect is 2.3x here against OpenEarthMap's 25x — post hoc, so
  stated and not used to overturn anything.
- ✅ **D7** confirmed: `airplane`, **0.33% of pixels**, is **38%** of lever 1's gain.

⭐⭐ **TILE BY TILE: 1057 improve, 769 get WORSE, 274 unchanged — and the wins are
bigger.** Win mass ÷ loss mass **2.21x** (mean +6.89 against −4.29), median tile
**+0.07**, so the rule leaves most scenes alone. ⭐⭐ **Two failure shapes a mean
cannot separate**: `agricultural` −6.68 across **26**/100 tiles (RARE + severe — a
PROMPT problem, `field` at 16.39% precision, and **18 of the 22 tiles discarded
entirely**) against `parkinglot` −1.51 across **89**/100 (near-UNIVERSAL + mild — the
**price of one fitted vector**: `pavement` w=0.829 is right on average and wrong on
tiles that really are pavement; no prompt fixes it). ⭐ **70% of the damage is
DISCARDING** (11.1M px) rather than mislabelling (4.7M) — which is why aAcc still
rises 6.84. ⛔ **22 tiles annihilated (1.0%) is a stated failure mode, not a
footnote.** @DLRSD_RESULTS.md §10b.

⛔⭐ **VOCABULARY ARM RUN — 4 of 6 predictions FAIL, and the failures are the result.**
`prereg/predict_dlrsd_vocabulary.md` (`122f6e7`): `chaparral`→**`shrubs`**, `mobile
home`→**`trailer`**, `field`→**`crop field`**, arity unchanged. **37.89 → 39.58
(+1.69).** ✅ **Control exact: 560 untouched channels identical, 0 differing**, so every
movement elsewhere is pure ARGMAX COMPETITION.
⭐⭐ **THE FINDING: `field` was eating its neighbours and 75% of the fix lands on THEM** —
`crop field` gains +7.80 itself and releases **+12.63 `court`, +5.89 `bare soil`, +5.40
`grass`**, all with unchanged prompts. **The value of a prompt fix is the argmax
competition it stops, not the class renamed.**
⛔ **`shrubs` is NET NEGATIVE**: grounds where `chaparral` did not (0.00→5.19) then takes
from `trees` (63.43→**54.13**) — **−4.11 net**. A prompt that grounds better must still
win the RIGHT pixels.
⛔ **`trailer` stays dead (0.04)** — `mobile home` is a **VISUAL** confusion a rename
cannot reach, replicating Potsdam's `tree` (recall 38.63→38.63). ⭐ **First dataset
showing both sides of the vocabulary lever's bound at once.**
⛔⭐ **W5 FAILED AND THAT IS THE POINT: discard 6.16%→5.91%, only 11% of the gap, and
annihilated tiles got WORSE (22→29). The vocabulary is exonerated and D1's failure is
STRUCTURAL** — a 0% catch-all does not give the smallest residual. Remaining suspects:
17 competing classes, 3.9x upsampling. Neither tested.
⛔ **W6 was MY badly-posed prediction** — the prereg named the argmax as the only
coupling, then predicted no movement through it. Third such case after UAVid's U4 and
D6. @DLRSD_RESULTS.md §13.

✅✅ **v2 VERIFIED END-TO-END: 38.98 → 40.49 → 46.12**, predicted 39.05/40.55/46.10 (max Δ
0.07), same held-out tiles as v1. ⭐⭐ **W7: THE VOCABULARY AND THE LEVERS ADD EXACTLY** —
method **+7.15** on the published vocabulary, **+7.14** on the corrected one; vocabulary
**+1.71** before the levers, **+1.70** after. ⛔ **"Vocabulary and levers substitute" does NOT
generalise** (UAVid: 64% removed, routes converged at 0.07). ⭐ At class level it is mixed:
`court`'s +12.63 from the word is **absorbed** by lever 2 (−0.58 at rung C) while `crop field`
keeps **+16.84** no lever reached; the levers bring `trees`+`shrubs` back to break-even
(67.44 vs 67.06). ⛔ `water` is the most consistently harmed class (−2.48 more). **Best verified
DLRSD: 46.12.** ⚠️ OVRSISBench: best training-free **26.31**, best **trained 45.64** (Pi-Seg
ViT-L) — quote both, not a controlled comparison. @DLRSD_RESULTS.md §13.

⛔ **Never quote a DLRSD mean without the per-class table.** Six classes under 2% of the
pixels own **35.3%** of the metric — WEEK3 §9h at its most extreme.
⚠️ **Do not compare 44.42 with Potsdam's 57.83.** mIoU is comparable only within a
dataset; 17 fine-grained classes against 6 broad ones, and 37.89 is a **high** score here.

⛔⛔ **THE BUG WORTH REMEMBERING, and it happened twice.** `labels.py` locates the
catch-all BY NAME, found none, and nominated the first class — **`airplane` became the
discard target.** `measure_discard_rate.py` crashed on it (lucky); `from_cache` did **not**,
and the oracle sweep plus the first 5-fold ran to completion producing **complete,
plausible, void tables**. ⭐ **The tell was printed and scrolled past**: `tau_oracle.py`'s
cross-check read 34.63 where `measure_discard_rate.py` had reported 37.89, in a section
saying the two must agree. **Fixed three ways** — the fallback is now fatal, the cache
carries a `_meta.json` sidecar with `bg_idx`, and `labels.py` widens the predicted axis for
a sink. ⚠️ **A warning at the top of a long run is not a safeguard.**

### ⭐⭐⭐ THE VOCABULARY IS THE BIGGEST LEVER, AND THERE IS NO RULE FOR IT. @VOCABULARY_RESULTS.md, 14 Sep.

Two pre-registered single-word arms, same rule (*use the dataset's own class name*), opposite
results:

| dataset | shipped | official name | Δ mIoU |
|---|---|---|---|
| **UAVid** | ⛔ `vegetation` | *low vegetation* | ⭐ **+3.53** |
| **Potsdam** | ⭐ `grass` | *low vegetation* | ⛔ **−2.71** |

⭐⭐ **The same rule helps one dataset by 3.5 and hurts another by 2.7.** The official class
name is **not** automatically the better prompt. Every training-free OVSS paper inherits a
hand-written vocabulary, none report it, and the correction is worth more than any published
method's contribution (UAVid +3.53, LoveDA `barren` +4.94, against our whole method's +2.32
on LoveDA).
⭐ **This settles the Potsdam question: its +4.86 lever-2 gain is NOT prompt repair.** `grass`
already beats the principled alternative, so there is no mass for a better prompt to take —
unlike UAVid, where the fix removed 64% of lever 2. ⭐ **UAVid was a one-off careless prompt,
not a systemic flaw in our results.**
⭐⭐ **P2 held exactly and is the mechanism**: Potsdam `tree`'s recall is **38.63 → 38.63,
unchanged to a hundredth**, while its precision falls 1.17. **Renaming the competitor changes
nothing about `tree`** — its deficit is visual confusion at 5 cm GSD, not a naming error.
⛔ **P1 failed** (predicted |Δ| < 1.0, measured −2.71) and is reported as a miss.
⛔ **CLOSED — no third word**, per the pre-registration and `configs/README_vocabularies.md`.

### ⭐⭐ TTA WORKS — AND IT IS A SUBSTITUTE FOR LEVER 2, NOT A COMPLEMENT. @TTA_RESULTS.md, 13-14 Sep.

Dihedral test-time augmentation: average the score stacks over flipped/rotated views of the
**whole image**. ⭐ Unlike sliding-window crops, the field of view, scene context and presence
semantics are identical across views — the failure mode that cost −3.85 is removed by construction,
and the sign flips. Aerial imagery has no canonical orientation, so this is RS-specific.

| | mIoU | mPrec | mRecall | classes up | cost |
|---|---|---|---|---|---|
| baseline | 47.38 | 67.1 | 62.0 | — | 0.85 s/img |
| **`hflip`** (2 views) | **47.67** | **67.5** | **62.1** | ⭐ **7/7** | 1.67 s |
| `d4` (8 views) | **47.84** | 67.7 | 62.2 | 5/7 | 6.59 s |

⭐ **The only intervention in this project where precision AND recall both rise** — every other one
trades. That is the signature of better scores rather than a redistributed decision. ⭐ And the
discard rate does **not** move (28.89% → 28.86% on a matched 800-tile pair): TTA keeps the same
*quantity* of pixels and a better *selection* of them. ⚠️ 4× the views buys 1.6× the gain, and `d4`
is not uniformly better (`background` −0.70, `agricultural` −0.21, `road` +1.17) — **quote `hflip`,
treat `d4` as the ceiling.**

⭐⭐ **THE FINDING, paired fold-by-fold on the same 800 tiles/seed/folds:** TTA's gain is
**+0.42 (5/5 folds)** at rung A, **+0.58 (5/5)** at rung B, and ⛔ **+0.06 (2/5)** at rung C.
Lever 2's own gain drops **+1.26 → +0.74** under TTA, in 4 of 5 folds.
> **TTA survives per-class thresholds and is ABSORBED by per-class scaling** — both change which
> class wins the argmax, while lever 1 acts after it.
⭐ **And the scale is the better deal: +1.26 for ~200 tiles fitted once and free at inference,
against +0.42 for 2× inference forever.** Given the scale, TTA buys +0.06.
⭐ **This refines the five-lever picture** — levers 3/4 *reallocated* evidence and were null; TTA
*adds* evidence and works, but **adding evidence and fixing the decision are substitutes**: both
move the same argmax decisions, so whichever is applied second finds the work done. First measured
overlap between two interventions in the project.
⚠️ TTA arm's search gate marginal (0.175 vs 0.15 bar) — biases against TTA's lever 2, so −0.52 is
an **upper bound** on the overlap. ⚠️ 800 tiles, unstable fitted scales in both arms.
⛔ **Not caching/refitting `d4`**: 14% measured survival projects it to ~+0.07 past rung C for 8×
inference and 3.5 GPU hours.

### ⛔ DROPPING THE CATCH-ALL FROM THE VOCABULARY — killed by its ceiling in 2 min. @DROP_CATCHALL_RESULTS.md, 13 Sep.

`background` is undetectable (median `S_pres` **0.022**) yet competes in the argmax. Drop its
channel and let τ alone produce it — free and exact, since dropping a class **is** dropping its
channel. ⛔ **Ceiling: 0.20% of real-class pixels, all `water`, = +1.02 water IoU = a mIoU bound of
+0.146 with perfect luck.** Dead; the measured arm was not run.

⭐⭐ **But the screen sharpened §7.7.** Background wins the argmax on **1,952,989** real-class
pixels and only **84,276 (4.3%)** have a runner-up that clears τ. **So 95.7% of what the catch-all
"steals" are pixels where nothing was confident — it is not out-competing a good answer, it is
winning where there is none.** Those pixels reach the catch-all whichever route you close.
⭐ Independently reproduces §7.7's oddest claim: every recoverable pixel is `water` (11.34% of its
pixels taken, against ≤5.06% elsewhere). ⭐ And of the runners-up that clear τ, **100% are the
correct class** — where a confident alternative exists at all, it is right.

⭐⭐ **THE PROCESS RULE THIS ESTABLISHES: compute the peeking-oracle ceiling BEFORE building
anything.** Levers 3, 4 and 5 each cost a GPU session to disprove; this idea had an equally good
mechanism story and died in two minutes of CPU. `scripts/drop_class.py --oracle-only` is the
template — count what perfect knowledge would be worth, then decide.

### ⛔⭐ SLIDING-WINDOW INFERENCE COSTS 3.85 mIoU — and it is the presence gate again. @SLIDING_WINDOW_RESULTS.md, 13 Sep.

⛔ **First, a documented error, now corrected in WEEK1_RESULTS (three places):** that file claimed
the eval path runs sliding-window inference. **It never has.** `slide_crop` defaults to 0, no config
sets it, and instrumentation reports **`views per tile: [1]`** on 800 LoveDA and 2016 Potsdam tiles.
One of the three claims drew a conclusion from it — that the smoke test and the eval path were not
measuring the same object — which was the **opposite** of the truth and is withdrawn.

**Tested (`slide_crop=512`, `stride=341`, LoveDA val): 47.38 → 43.53, −3.85.** W1 predicted a rise
above +1.0 and is refuted.

**Symptoms:** mPrecision **+1.1**, mRecall **−4.7**; ⭐ `water` **−14.28 IoU on −16.1 recall while
its precision RISES**; `background` recall **+12.9**, so the discard rate rose (W2 refuted too).

⛔⛔ **MY FIRST DIAGNOSIS WAS WRONG, AND IT WAS ABOUT TO ENTER THE PAPER AS FACT.** I concluded the
per-crop presence gate *caused* the loss — a class in one corner is vetoed in the other three. That
predicts loosening the gate recovers it. **Tested (`presence_mode`, 13 Sep): it does the opposite.**

| gate, under sliding window | mIoU | vs per-crop | mPrec |
|---|---|---|---|
| **per crop** (published) | **43.53** | — | **68.1** |
| max over crops | 39.86 | ⛔ **−3.67** | 58.2 |
| one whole-image forward | 39.05 | ⛔ **−4.48** | 56.7 |

⭐⭐ **Precision collapses as the gate loosens while recall barely moves** (`building` 77.0 → 49.4,
`road` 69.7 → 52.3). **The per-crop gate was suppressing FALSE predictions, not valid ones.** A
class genuinely absent from a crop should be vetoed there.
⭐ **So the −3.85 is not resolution-minus-gate: crops cost scene context, that degrades every head,
and the gate partly RESCUES it.** ⭐⭐ **That is a SECOND job for presence gating the project had
not identified** — beyond suppressing `background` (§9.2b, median 0.022), it suppresses classes
**outside the current field of view**, worth 3.67–4.48 mIoU here. Fourth independent measurement
that loosening this gate costs more than it returns (τ→0.1 −5.54; `--no-presence` −11.97; these).
⚠️ **Half of the first diagnosis survives:** `water` *is* hurt by per-crop gating and recovers
37.16 → **44.33** (50.2%) under the global gate — the only class that improves. Right mechanism for
that class, wrong about the net.
⛔ **I advised against running this follow-up and was overruled. Running it was correct** — it
caught an error heading for the paper. My record on "this should work" is now **0 for 5**.

**What it is worth:** it forecloses *"why not multi-scale, as the rest of the literature does?"*
with a number; it is the most nearly **causal** of the three presence-gate demonstrations (§9.2b
turned the gate off, §9.2b measured background at 0.022, this shrinks the view); and it shows
**SegEarth-OV3's whole-image choice is correct and non-obvious**.
✅ **Nothing recorded is affected** — separate config, separate output, no cache touched. 47.38
reproduces their *published* configuration; +2.32 is a within-configuration comparison.
⚠️ One run, one crop size, one dataset. ⛔ **Do NOT run the obvious follow-up** (global `S_pres`
applied to crop-level scores): a fourth attempt at the same family after three nulls, an
inference-time change rather than a methodological one, and it would move every absolute number in
the paper weeks from the content freeze. Record it as future work.

### ⛔ LEVER 5 (affine) IS A NULL — the decision side closes by measurement. @AFFINE_RESULTS.md, 12 Sep.

`pred = argmax_c(w_c·s_c + b_c)`, threshold still reads the raw score. **LoveDA, full 1669 tiles:
−0.07 ± 0.18, 2/5 folds, mean−2sd −0.43.** ✅ Levers 1 and 2 reproduce on the same run (+1.16, +1.22).
⚠️ **Third lever in a row I predicted as a small positive and got a null.** State that pattern —
the decision-side family looked larger from the inside than it is.

⭐ **N3 held exactly and explains the null.** `background` is the **only** negative bias
(**−0.12**) against +0.00 to +0.08 for every real class. Since only *differences* matter to an
argmax, that is one statement: **suppress the catch-all where scores are small.** ⭐⭐ **And WEEK1
§7.7 already says why it buys nothing** — background assignments are **94.0% the τ rule / 6.0%
argmax wins**, so `b` addresses 6% of the mechanism and lever 2 already reorders that same 6%.
**The fit found the right thing to do and there was almost nothing to do it to.**
⚠️ N5 failed (1 of 7 classes at b=0, predicted ≥2), so the fit was checked first per the branch
table — tests pass, levers 1–2 reproduce, `barren`/`forest`/`agricultural` stable across folds.

### ⛔ AND "WHICH CLASSES TO CALIBRATE" CLOSES BY AN UPPER BOUND. `scripts/freeze_selection.py`, 12 Sep.

Four arms, LoveDA 1669 tiles: published everywhere **47.31**; all fitted **48.49**; hand-named
`road,agricultural` frozen **48.42 (−0.07)**; inner-CV selection **48.42 (−0.07)**; ⭐ **choosing on
the EVALUATION fold 48.57 (+0.08)**.
⭐⭐ **Even peeking is worth +0.08 mIoU, so there is nothing to select.** That closes §9f's
per-class restatement by an **upper bound** rather than by another failed rule — strictly stronger
than the 1se negative, where only *our* rule failed. ⛔ **Fit every class.**
⚠️ Freezing `road` and `agricultural` by name — chosen by reading LoveDA's own held-out table — is
**not deployable** and it *loses* 0.07 anyway. `road` gains +0.10 on average (negative in only 2/5
folds); `agricultural` −0.21. ✅ And rung B lands at **+1.18**, reproducing §9b exactly, so the
per-class fit is **not** overfitting — those two classes are simply marginal.

### ⭐⭐ THE RESIDUAL DOES COME BACK — and 6.6× more accurately than lowering τ. @DISCARD_AFTER_RESULTS.md, 12 Sep.

⛔ **This had never been measured.** Every discard figure in the project is at the **published** τ,
before either lever; the paper motivated itself with 323M discarded pixels and never said how many
returned. `scripts/discard_after.py`, LoveDA full 1669 tiles, 5-fold held out, accounting identity
`discard_A − discard_X == recovered − newly discarded` verified as exact integers.

| rung | discarded | recovered | **correct** | newly discarded |
|---|---|---|---|---|
| A published τ | **29.25%** | — | — | — |
| B per-class τ | 26.77% | 3.67% | 77.7% | 1.20% |
| **C + scale** | **25.01%** | **4.65%** | ⭐ **79.2%** | 0.40% |

⭐⭐ **The number the paper was missing:** τ→0.1 recovers at **1.73 wrong per right** (36.6% correct,
§8.2); the per-class rule recovers at **0.26 wrong per right (79.2% correct)** — **6.6× better**, at
**2.2×** the hit rate. **This is the bridge between the motivation and the method**, which nothing
previously connected, and it is the most direct answer to *"why not just lower the threshold?"*

⭐ **It splits exactly on which way τ moved.** Four classes whose τ moved DOWN recover heavily and
accurately — `water` **31.9% → 18.6%** (−13.3) at **95.0%** correct, `building` −4.3 at 95.2%,
`forest` −4.4 at 92.4%, `barren` −5.5 at 88.5%. ⛔ The two whose τ moved UP recover almost nothing
and get it wrong: `road` **+0.1** (0.8% recovered, **0.0%** correct), `agricultural` −1.0 (0.0%).
**The method is not a recovery method** — it is a decision rule that recovers where recovery is
cheap and discards harder where it is not.

⚠️ **My prediction was wrong** — I expected the total to barely move and only redistribute. It fell
**4.24 points**; redistribution holds for two of six classes.
⭐ **REPLICATED ON POTSDAM, 12 Sep:** 4.69% → **3.64%** (−1.05), **64.0%** of recoveries correct,
0.56 wrong per right. Most of what the method recovers is right on **both** datasets.
⚠️ **The 1.73 contrast is LoveDA's and does not transfer** — Potsdam's published τ is already 0.1,
so "lower it to 0.1" is not an available alternative there. Keep that line labelled.
⚠️ Rates from a 40k px/tile subsample (42.9M real px on LoveDA).
⛔ **Never quote `recovered` without `newly discarded`** — §8.2's error; the script refuses to.

### ⭐ WHY lever 3 is null — measured, and it is ONE class. @HEAD_FUSION_RESULTS.md §3b.

`scripts/head_dominance.py`. **beyond lever 2 = flipped + min(untouched, rescaled)** — ⛔ *not*
flipped alone, since `w_c` scales a whole class at once, so a class split between untouched and
rescaled is getting a pixel-dependent change with no pixel changing head. (A first version used the
flipped share and reported **0.0%** on the synthetic built so that no `w` can help — corrected, it
reads 49.9% there and 0.0% on the null.)

⭐ **For five of six real classes the instance head wins ≤ 3.3% of pixels**, so `max` is already the
semantic head and ρ can only be a no-op or a uniform rescale — lever 2's family. Beyond-lever-2 is
**≤ 3.4%** for all of them. ⭐⭐ **`road` is the exception: instance wins 41.8%, 58.0% of its won
pixels flip head, 76.8% beyond lever 2, fitted ρ 3.83.** It had real room and used it — **and one
class in seven cannot move an unweighted mean.** Overall **7.3%**.
⚠️ **`water`'s 0.0% is not "no room"** — its heads are competitive (25.0%) but the fit chose ρ = 1,
at which nothing changes by construction. Shares are measured **at the fitted ρ**.

### ⛔⭐ LEVER 4 IS A NULL TOO — and the four-lever family is CLOSED. @PRESENCE_POWER_RESULTS.md, 11 Sep.

`s_c = P_fused_c · S_pres_c^γ_c`, γ = 1 the published rule. LoveDA, **full 1669 tiles**, no GPU.
**E − C = +0.16 ± 0.36, 4/5 folds, mean−2sd −0.57.** ⛔ Null. ✅ Levers 1 and 2 reproduce almost
exactly on the same run (**+1.17 ± 0.44** against the recorded +1.18 ± 0.45), so the run is sound.

⭐⭐ **But the fitted γ is exact and predicted:** **Spearman(median `S_pres`, γ) = +0.886 over the
six real classes, exact p = 12/720 = 0.017.** Classes the gate barely touches want **more** of it;
the one it crushes wants **least**. ⭐ **`forest` — most-gated real class, worst class in the
dataset — takes γ 0.44, the lowest of any class, in every fold.** That was M2, the sharp
prediction, named before the run.

⭐⭐ **THE STOPPING POINT, pre-registered.** Four levers, one protocol, one budget, one gate:

| lever | changes | acts | result |
|---|---|---|---|
| **1** per-class τ | which label a score earns | **after** the argmax | ✅ **+1.18** |
| **2** per-class scale | which class wins | **at** the argmax | ✅ **+1.16** |
| 3 head fusion | the score itself | **before** the argmax | ⛔ +0.04 / +0.22 |
| 4 presence weight | the score itself | **before** the argmax | ⛔ **+0.16** |

⭐ **Everything that reshapes the DECISION works; everything that reshapes the EVIDENCE does not.**
⚠️ **Post-hoc over the levers, NOT a law** — the last post-hoc reading here ("the levers
substitute") was refuted within a week.
⛔ **CORRECTED 12 Sep: "there is no lever 5" was an OVER-CLAIM and is withdrawn.** It skipped
**vector scaling** (`w_c·s_c + b_c`), a bounded family the calibration literature puts immediately
after the diagonal case — one extra parameter per class, not an unbounded reordering. It was run:
**−0.07 ± 0.18, 2/5 folds. @AFFINE_RESULTS.md.** ⭐ **The decision side is now closed by measurement
rather than by assertion**, which is the stronger statement, and lever 5 is the row a reviewer who
knows Guo et al. would ask for.
⭐ **Both null levers diagnosed correctly before failing to help** — lever 3 recovered the
things/stuff duality unsupervised, lever 4 the presence ordering at p 0.017. The mechanisms are
real; levers 1–2 already reach that mass by another route. A bound with an explanation.

⚠️ **91 of 1669 tiles have `S_pres ≤ 0.001`**, where the ungate is clamped to a no-op — γ cannot act
on 5.5% of tiles. ⚠️ **Synonym approximation**: presence is applied per *query*, `spres` cached per
*class*, so `building,house` / `forest,tree` / `barren,bareland,soil` are approximate — and `forest`
is one. The **M5 correlation is unaffected** (a statement about the fit, not a deployment).
⚠️ `background`'s γ is **not identified** under `--objective real` (folds 2.0/0.2/2.0/0.2/2.0); do
not quote its row. ⚠️ **LoveDA only** — Potsdam is a CPU hour away if the null is questioned.
⛔ **A verdict-logic bug, the fifth of this exact kind and the first written in-session:** the
"stayed at γ = 1" band was ±0.15 against a **grid step of 0.2**, so it reported **0 of 7** where the
honest count is **3 of 7**. Band is now computed from the grid. Table right, prose wrong, again.

### ⛔ LEVER 3 (per-class head fusion) IS NOT ADOPTED — @HEAD_FUSION_RESULTS.md, 11 Sep.

`s_c = max(a_c·P_sem_c, b_c·P_inst_c)`, `max(a,b)=1`, `ρ_c = b_c/a_c`, **ρ = 1 is exactly the
published rule** so rung D nests rung C. Fitted on top of both existing levers.
**Potsdam +0.04 ± 0.11 (3/5), LoveDA +0.22 ± 0.21 (5/5, mean−2sd −0.19).** Neither clears the gate.
⭐ **The method stays two levers, which is a cleaner story than three.**

⭐⭐ **But the fitted ρ is the finding, and it was predicted in advance.** With no supervision about
which class is which, the fit recovers SegEarth-OV3's own things/stuff duality: Potsdam `car`
**2.33** (instance) vs `building` **0.53** (semantic); LoveDA `road` **3.83** vs `forest` **0.25**.
Potsdam keeps `max` for **4 of 6** classes, LoveDA for only **1 of 7** — the two datasets disagree
about how wrong the hardcoded rule is.

⛔ **Object scale does NOT decide which head a class wants — committed prediction, refuted.**
`building` takes **0.53 at 5 cm** and **0.51 at 30 cm**, a **1.04×** ratio across a 6× GSD
difference. `prereg/predict_head_fusion_loveda.md` predicted the opposite sign. No third
explanation is offered.

⛔⭐ **§4.5's reading is CORRECTED, and this project has been quoting it wrong since week one.**
§4.5 is cited throughout as *"`building` returns 14 instance masks, `road` returns 2"*, read as the
instance head failing on stuff. **The fit says `road` wants the instance head most (3.83) and
`building` least (0.51)** — and §4.5's own table has the answer in the column nobody quoted:
`road`'s **2** masks score **0.81–0.85**, `building`'s **14** score **0.51–0.77**. ⭐ **The fusion
follows the scores, which is what `max` reads; the counts are never seen downstream.** The
things/stuff duality stands; the inference from *fragment count* to *which head should win* does not.

✅ **The query→class collapse is validated** — LoveDA has 11 prompts for 7 classes
(`building,house`, `forest,tree`, `barren,bareland,soil`) and the identity gate is **0.00000**.
⚠️ LoveDA ran on an **800-tile `--sample`** (a full `--cache-heads` is ~97 GB), so levers 1 and 2
are noisier there (+0.79 ± 0.74, +1.05 ± 0.69) than their recorded +1.18 / +1.16. Quote the
increment.
⚠️ **L5 failed (1 of 7 classes at ρ ≈ 1, predicted ≥ 3), so the fit was checked before L1 was read**,
as the pre-registration requires: gate exact, ρ stable across folds (`forest` 0.25 ×5, `water`
1.00 ×5), levers 1–2 reproduce, unit tests return ρ = 1 on a null. The suspicion is discharged with
evidence; L5's failure is a finding about LoveDA, not a fault.

### ⭐⭐ URBAN IS REPAIRED — lever 2 works where lever 1 fails. @SUBSTITUTION_RESULTS.md, 11 Sep.

⛔ The standing caveat — *"the +1.18 is a RURAL result; urban is not distinguishable from zero"* —
**is now scoped to lever 1 only.** On the identical 677 urban tiles and identical folds:

| LoveDA urban | mean | sd | folds+ | gate (`mean−2sd>0` and 5/5) |
|---|---|---|---|---|
| lever 1 — per-class τ | +0.08 | 0.22 | 2/5 | ⛔ fail |
| ⭐ **lever 2 — per-class scale** | **+1.25** | **0.56** | **5/5** | ✅ **PASS** |

⭐ **Per-domain totals: rural +3.99, urban +1.33** — positive on both halves of LoveDA under the
project's own gate, and in **both** metrics (rural full +1.22 / excluded **+1.96**; urban +1.25 /
+1.37). ⚠️ Rural's catch-all pays −3.20, so rural's excluded figure is the larger one.
⚠️ **Still quote the breakdown** — the claim narrows from *"urban does not work"* to *"on urban the
gain comes from the second lever"*, it does not disappear.
✅ **§9e reproduced for free**: rural τ +2.77 ± 0.92, identical to §9e, through a different script,
cache and fold partition.
⭐ **`water` and `forest` carry both domains** — §9g's 85%-of-the-gap classes — and the fitted `w`
differs between domains on `forest` alone (**2.43 rural vs 1.33 urban, 1.83×**; six of seven other
classes agree within 25%), matching §9g's "opposite regimes" (recall 9.9 vs 68.9). ⛔ **`w` does
not transfer across domains either** — the calibrate-on-your-own-distribution rule now covers both
levers.
⚠️ **A cached-histogram prediction.** §9c's rule applies: verify end-to-end in the segmentor before
it is written up.
⚠️ **Random controls bound VARIANCE, not effect** — a random LoveDA subset genuinely has the gain,
so its mean is positive by construction. They show a stratum has ~half a random draw's fold spread
(0.53/0.56 vs 1.21/0.93) and that both controls fail the gate the strata pass. The urban claim
rests on the lever-vs-lever comparison on shared folds, not on them.
⚠️ ⛔ **`argmax_reorder.py`'s verdict prose is wrong on `--control` arms** — it calls an
intentionally random draw a "partial or mixed cache". Fourth occurrence of this failure mode
(WEEK3 §11). Tables correct, prose wrong; do not quote a control arm's verdict section.

### ⭐ The objective SEPARATES — proved 11 Sep. Read @SEPARABILITY_RESULTS.md.

**For a fixed argmax, a pixel predicted `c` either clears `τ_c` or becomes the catch-all — it can
never become another real class.** So `TP_c`, `FP_c`, `FN_c` depend on `τ_c` alone and the
**`real` objective is a sum of single-variable terms.** Measured at **exactly 0.000000** on all 19
class-sweeps across LoveDA, Potsdam and OEM.
⭐ **Coordinate ascent is therefore EXACT, not greedy** — one sweep per class is the global
optimum (`rounds=1 == rounds=6` everywhere), and the cost is `N×201` rather than `201^N`.
⛔ **It does NOT hold for `--objective all`**: the catch-all couples the vector, an explicit
counterexample exists, and Potsdam shows `max |Δτ| = 0.0050` under `all` against `0.0000` under
`real`. **LoveDA's 0.0000 under `all` is a coincidence of that dataset.**

⚠️ **§9d's stated mechanism is WRONG and must be restated.** It says raising one threshold
"changes every other class's optimum" — false for the real classes. ⭐ The correct version is
stronger: *the objective separates, so each threshold is the peak of that class's own IoU curve,
whose location depends on the full score distribution; a scalar summary such as precision does not
locate that peak.* This also explains why the fitted thresholds are **not monotone in precision**
(`road` 69.7% → 0.675, `barren` 50.9% → 0.375) — the curve's **shape** decides. Conclusion
unchanged.

⭐ **How much of the oracle the fit captures — put this in limitations.** Held-out real-class
mIoU: **LoveDA 83%** (47.46→48.70 of 48.96), **Potsdam 73%**, ⛔ **OpenEarthMap 11%**
(47.28→47.56 of 49.80). **OEM's shortfall is one class**: `water` fitted **0.710** against an
oracle **0.240**, IoU 69.18 → **55.02**, a 14.16 loss. Fix water alone and +0.28 becomes **+2.14**.
⚠️ **Not a sample-size problem** — OEM calibrates on 26% of its tiles against LoveDA's 12%.
⛔ **Do not re-download OEM's full 500-tile split**: it would not fix this and would invalidate
every recorded OEM number.

⛔ **The obvious fix FAILS — tested, negative.** Three selection rules on calibration data only:
plain argmax (deployed), inner-CV mean, and the one-standard-error rule (⭐ named as the
principled choice *before* the run). Δ vs published: LoveDA **+1.23 / +1.23 / +0.76**, Potsdam
**+0.90 / +1.00 / +0.55**, OEM **+0.28 / +0.15 / +0.54**. **1se is −0.19 worse than what is
already deployed; `cv` is −0.01.** Neither helps.
⭐ **Why:** 1se cannot distinguish *flat because uninformative* from *flat near a genuinely
displaced optimum*. On OEM it pinned six of eight classes to the published τ; on LoveDA it dragged
`water` 0.175 → 0.320 and lost 2.66 — **the one class that needed moving.**
⭐⭐ **What it reframes:** OEM `water` at the published 0.100 scores **69.18** against an oracle
69.84 — it never needed calibrating, while `road` had +3.59 available. **The open question is not
"pick a better threshold" but "which classes should be calibrated at all?"** ⚠️ That is a
per-class restatement of **§9f**, which returned a negative at dataset level on two datasets.
⛔ **Do not try a fourth selection rule** — shrinkage, a different SE multiplier, a
variance-weighted blend all founder on the same obstacle. "Do not look for a thirteenth statistic",
one level down.

### Review presentation and the per-class table — 9–10 Sep

**Two decks, both driven by `paper/numbers.tex` so no number is typed twice.**
`slides/main.tex` is the full version; **`slides/review.tex` is the one to use for the
mid-project review** — shorter, styled to the department's Boadilla template, and following the
committee's mandated eight sections. `slides/speaker_notes.tex` gives one entry per slide with the
lines to deliver and the likely question.
⭐ **Objectives are split into completed and in-progress deliberately** (reproduce / quantify /
design are done; scene-adaptive parameters, head fusion and wider transfer are open). ⛔ Do not
present the project as finished in a review deck.
⚠️ `scripts/make_overleaf_bundle.sh --slides` bundles the slides for Overleaf, flattening
`\input{../paper/numbers}` and `\bibliography{../paper/refs}` and refusing any surviving `../`.

⭐ **`scripts/pr_table.py` — per-class precision / recall / IoU under each rule.** Everything else
here is reported as IoU, which hides the mechanism. The LoveDA table reproduces the deployment run
exactly (47.16 → 48.35) and shows the argument directly: `water` 0.5 → **0.175** trading precision
89.7 → 86.3 for recall 54.0 → **63.2**; `road` 0.5 → **0.675** trading the other way (69.7 →
**73.4** / 70.6 → 66.3). **Four classes move down, two up, spread 0.175–0.675.**
⭐ **The ordering is NOT monotone in precision** — `barren` at 50.9 takes 0.375 while `road` at
69.7 takes 0.675 — reproducing §9d's coupling result independently, and it is the cleanest answer
to *"why not derive the threshold from precision?"*
⚠️ **`road` −0.54 and `agricultural` −0.25 are real per-class losses**, accepted because the mean
improved. Quote the table, never the mean alone.
⚠️ Rung C needs a `--cache-full` run: a scale changes the argmax and a histogram cache fixes it.

⚠️ **Two absolute LoveDA figures exist and must not be conflated.** The 5-fold total is
**+2.32** (+1.18 τ, +1.16 scale). The end-to-end verified deployment run is **47.65 → 49.02** on
1469 held-out tiles — **+1.37**, because lever 1 contributed only +0.03 on that particular
200-tile draw. Different protocols; quote them separately, with the spread.

### Demo, application figures and the venue — 7–8 Sep

**The paper now has an application section and two result figures, and the venue is settled.**

✅ **`scripts/demo_app.py`** — per tile: input / ground truth / baseline / calibrated / changed,
with per-class IoU, a pooled IoU across tiles, and the share of changed pixels that became
*correct*. Gradio if already importable, else a self-contained HTML page. ⛔ **It will not install
Gradio into `segov3`** — clone the env if you must, never modify it.
✅ **`scripts/fig_qualitative.py` → `docs/fig8_qualitative`** — four Potsdam tiles. ⚠️ **Row four
is a tile where the method LOSES 7.72 mIoU and it stays in the figure**; the five-fold is
+4.86 ± 0.35, an average, and four wins would misrepresent it. ⛔ Tiles whose gain is mostly the
catch-all (+8.65 → +2.01 excluded) are deliberately excluded.
✅ **`scripts/make_tiles.py`** — cuts OpenAerialMap GeoTIFFs into square tiles (SAM 3 distorts
non-square input) with a provenance manifest. `--source-meta` joins per-image OAM id, location,
GSD and licence, because renaming a download breaks the id-from-filename chain. ⚠️ The PIL path
refuses a decode above `--max-gib`; rasterio does windowed reads and recovers the GSD, in a
**separate** env.
✅ **`scripts/fig_vocabulary.py` → `docs/fig9_vocabulary`** — 25 tiles from 5 OAM UAV scenes over
India at 4–5 cm, two class lists typed at inference. ⭐ **The result is the STABILITY**: a flooded
building partitions to within half a point across a complete vocabulary change (`water` 78.6% vs
`flood water` 79.1%; `concrete roof` 18.2% vs `building` 18.3%). ⚠️ **The solar farm is a PARTIAL
detection — 100.0% one class under the settlement list, 4.6% `solar panel` when the word is
supplied — and is written up as one.** ⛔ **No ground truth exists for this imagery**: every
number is a per-class pixel share, never accuracy.
⚠️ **Vocabulary revisions are recorded in `configs/README_vocabularies.md`.** Only `_b` was ever
revised, once. ⛔ No further revisions — a missing class is reported as the model taking the
nearest available word.

⭐ **VENUE: IEEE TGRS.** Rolling, no deadline, and ROADMAP §7 named it plausible once §7.1
(ConInfer) and §7.2 (a third dataset) landed — both done. ⛔ **No CVPR build and no second paper
folder**: one source of truth, and `numbers.tex` is it. The EarthVision cut happens only if TGRS
rejects, when reviewer comments will say what to keep.

⛔ **A metric bug worth remembering, because it was in our favour.** The demo's per-tile mIoU used
`nanmean` per rung, so deleting a false-positive class dropped it from the denominator and reported
**+17.01 where the truth was +8.65**. That is §8.1's error — a metric moving without segmentation
quality moving — inside the tool built to demonstrate the fix for it. Both rungs now average over
the classes present in ground truth.

### Instrumentation complete — 21 Aug

`measure_discard_rate.py` is now in git (it never had been), alongside `reference/` which pins
the exact baseline code behind 47.38. The instrumented τ=0.5 run **passed the gate exactly**
(47.37 mIoU, 29.68% discard, every per-image statistic identical), so:

- per-class `S_pres` recorded for all 1669 tiles
- `.npz` cache written → any future τ or ablation is a numpy pass, not a 25-min GPU run

**Presence-head collapse: correlate, NOT cause.** Settled by counterfactual, WEEK1_RESULTS
§9.2a/§9.2b. The observation is real — catastrophic tiles (n=198) have median `spres_max`
**0.273** vs **0.918** healthy (n=77), r = **−0.750** over 1669 tiles. But `--no-presence`
refuted causation: recovery is **uncorrelated** with baseline presence (**+0.018**), and the
same intervention pushes healthy, barely-gated tiles from 0.46% to 54.11% discard, costing
**−11.97 mIoU**. **Do not put a causal claim about presence gating in the paper.** Tile 3487
shows the mechanism can occur; it does not generalise.

Three blunt interventions are now measured and all three fail — τ→0.1 (−5.54 mIoU, 1.73 wrong
per right), presence removal (−11.97, no net recovery), do nothing (29.68% discarded). **That is
the motivation section**: every global knob that reaches the residual costs more than it returns,
so recovery must be selective and semantic.

**Presence gating's real job is suppressing `background`** (WEEK1_RESULTS §9.2b). Median
`S_pres` is **0.022** for background against 0.45–0.91 for every real class — SAM 3 has nothing
to detect, background being LoveDA's catch-all rather than a visual concept. This inverts
SegEarth-OV3's stated motivation for gating, and unlike the §9.2b causal claim it is measured.

**Two discard mechanisms, not one** (WEEK1_RESULTS §7.7). Of the 323M background-assigned
pixels: **94.0% (A)** fell below τ, **6.0% (B)** had `conf ≥ τ` and background won the *argmax*.
All of (B) is **water**, 19,378,177 px in **24 tiles**. Two things follow:

- **(B) is unreachable by any τ** — lowering a threshold cannot change an argmax. Part of the
  residual lies outside what threshold tuning can address at all.
- **(B) is arbitration, not recovery** — exactly what signed PMI is for; (A) is recovery.

Say **"assigned to background"**, not "discarded by τ". ⚠️ Cached `conf` is **float16**, so
τ-boundary comparisons are off by ~0.03% (100,493 px). Use float32 before any fine τ sweep.

### Weeks 3 complete + OpenEarthMap replication — 27 Aug. Read @WEEK3_RESULTS.md first.

**⭐ The headline finding is now a two-dataset mechanism, not a LoveDA result.**

| | LoveDA (1669, τ=0.5) | OpenEarthMap (384, τ=0.1) |
|---|---|---|
| baseline mIoU | **47.38** (pub 47.4) | **44.19** (pub **42.9**) |
| `background` share of GT | **36.1%** catch-all | **0.84%** rare, genuine |
| real-class pixels discarded | 29.68% | **3.78%** |
| catastrophic tiles (≥99%) | 198 | **0** |
| corr(`spres_max`, discard) | −0.750 | **+0.094** |
| best detection AUC | 0.622 | **0.913** (`conf2`) |
| honest recovery Δ mIoU | +0.04 | +2.28 ⚠️ |

**Detectability is governed by label design, not by SAM 3.** A catch-all class gives the model a
plausible answer everywhere, so a strong runner-up carries no information.

⛔ **Recovery does not improve land-cover segmentation on either dataset.** OEM's +2.28 is **110%
`background` ceasing to be over-predicted** (+22.67) while real classes net **−2.11**, `building`
alone −3.75. **Never quote +2.28 without the per-class table.**

⭐ **The n=2 confound is BROKEN, and share wins.** `confound_split.py` stratifies LoveDA into
urban/rural, where share and confusability **dissociate**: rural 42.9% share / 25.5% confusability
/ AUC **0.524**; urban 26.0% / 43.3% / AUC **0.730**. Each hypothesis predicts a *different*
stratum to detect worse — **share is correct, confusability is wrong.** Prevalence destroys the
signal, not resemblance. Detection is monotone in share across four strata (OEM 0.84%→0.794,
urban 26.0%→0.730, pooled 36.1%→0.582, rural 42.9%→0.524). ⛔ **iSAID cannot break this confound**
— 97.11% share *and* maximally confusable; don't spend GPU time on it. ⚠️ Stratification, not
intervention. WEEK3 §7a.
⭐⭐ **THE MECHANISM IS CAUSAL — vocabulary intervention, 1 Sep. WEEK3 §7b.** §7a's concession
("stratification, not a randomised intervention") is **retired**. Catch-all share is set by the
*vocabulary*, so it was manipulated directly. **CPU-only and that is better, not just cheaper**:
every class is an independent forward pass with its own prompt and the only cross-class operation
is the `argmax`, so **dropping a class from the vocabulary == dropping its channel, exactly** —
all 13 arms read one `--cache-full` stack and differ in nothing but the vocabulary.
⚠️ **Score `det = max(AUC, 1−AUC)`, never raw AUC** — AUC is symmetric, so 0.208 is a 0.792
detector *inverted*, and the first verdict called that "causal" off a raw drop.
✅ Faithful arm (prompts dropped, pixels relabelled — LoveDA's real situation), share 0.84%→58.20%:
`conf` **0.794→0.582** vs control 0.710 (**2.5×**); `conf2` **0.913→0.590** vs control 0.855
(**5.6×**, 3.1× vs the *worst* control). It drives OEM into the 0.58–0.62 band where LoveDA sits.
⚠️ Quote **endpoints only** — non-monotone inside (0.507→0.624→0.582), Q2 fails at D25 (0.105 vs an
0.08 bar), and P5's line misses at 2 of 3 doses: **direction transfers, rate does not.**
⛔ The **max-merge** family (`A`/`C`) is a *flawed* design kept only because it was pre-registered —
it makes the catch-all a union of strong prompts, so `conf` **inverts** instead of degrading.
`PREREGISTRATION.md` holds all 12 predictions, committed before each run; 9 pass, 3 fail.

⛔ **Two LoveDA claims do NOT generalise and must be labelled as such:** the presence-collapse
correlation (§9.2/§9.2a) and the 29.68% headline itself.

✅ **THE METHOD — calibrated per-class τ.** Fit one threshold per class on ~200 labelled tiles,
evaluate on disjoint tiles. No weights trained; same protocol SegEarth-OV3 uses for its own τ.
**LoveDA +1.18 ± 0.45 mIoU, 5-fold, every fold positive, land cover +8.30, background −0.01** —
81% of the +1.46 oracle bound. `water` +6.78 alone at fitted τ 0.195 vs global 0.5.
✅ **Confirmed end-to-end 28 Aug** — `eval.py` reproduced the cached-histogram prediction
**exactly**: 47.16 → **48.35** on 1469 held-out tiles, every per-class Δ within 0.04. The
segmentor takes `prob_thd` as a scalar (unchanged, gate preserved) **or** a per-class vector.
This also validates the histogram as an instrument, so §9a/§9b's sweeps and oracle bounds inherit
it. ⛔ **⭐ The +1.18 is a RURAL result — `tau_domain.py`, WEEK3 §9e.** 5-fold *within* each LoveDA
domain: **rural +2.77 ± 0.92 (5/5 folds)**, **urban +0.10 ± 0.39 (2/5 folds)** — urban is not
distinguishable from zero. ⚠️ **Never quote +1.18 without this breakdown.** But land cover improves
in *both* (real classes +18.61 rural, **+4.18 urban**); urban's catch-all loses 3.51, and
(4.18−3.51)/7 = +0.10 is the whole flat result — **the OEM artefact of §8.1 with the sign
reversed**, confirming from the other side that full mIoU is a poor metric under a large catch-all.
⛔ **Thresholds are domain-specific and do NOT transfer**: mean |τ difference| 0.227, max 0.500
(road 0.725 rural vs 0.225 urban); the mismatched arm is **−0.40 rural / −1.11 urban, both below
the published τ** — the wrong domain's thresholds are worse than no calibration. ⚠️ **Pooling is
not safe either** (rural keeps 0.77 of 2.32) — a mixed calibration set fits one vector to two
optima, *the same failure as the global τ, one level up*. Rule: **calibrate on the distribution you
will evaluate on.**
⚠️ That deployment run is a **single fit on 200 tiles**, where `background` gains +0.85 (10%
of the total, incidental — the fit objective excludes it) and **`road` loses 0.53**. Quote the
5-fold **+1.18 ± 0.45** as the headline and this run as the verification; they are different
protocols and the match is coincidence. WEEK3 §9c.
⚠️ **Fit with `--objective real`** (excludes the catch-all): optimising full mIoU lets the search
buy the metric by repairing an over-predicted background, which is how OEM produced +5.80 with
land cover −1.77. ⚠️ **Calibration must match the evaluation distribution** — LoveDA train → val
gives −0.12. WEEK3 §9b.

✅ **VERIFIED END-TO-END ON POTSDAM, 6 Sep — 57.60 → 63.27.** Three `eval.py` passes,
1816 held-out tiles: A **57.60**, B (per-class τ) **58.35**, C (+scale) **63.27**. Every rung
within **0.05** of its cached prediction, every class within 0.23. **The scale is +4.92**
against the 5-fold's +4.86 ± 0.35. ⭐⭐ `tree` **37.92 → 59.09 (+21.17)** — the class whose
+54.7 precision–recall gap moved nothing under thresholds and weakened §9g in September, now
explained and confirmed in the pipeline.
⛔ **A config bug was found doing this and it is fixed:** the deploy templates hardcoded
`confidence_threshold=0.5`, which is SAM 3's *decoder* threshold and changes `seg_logits`
themselves. Generated configs therefore ran a different model from the baseline on any
dataset whose base config differs. `cfg_loveda.py` uses 0.5, so it was a no-op there and
**§9c's published verification is unaffected** — but it is in `tau_deploy.py` too, and any
future per-class τ deployment on another dataset would have been wrong. Both templates now
inherit from `_base_`. @ARGMAX_SCALING_RESULTS.md.

⭐⭐ **A SECOND LEVER — scaling before the argmax. @ARGMAX_SCALING_RESULTS.md, 5 Sep.**
`pred = argmax_c(w_c·s_c)` then threshold the RAW score, fitting `(w, τ)` together. This is the
family the completeness argument explicitly excludes — the 6.0% catch-all argmax wins and the
9.9% real-class confusion no threshold can reach. **LoveDA 5-fold: +1.16 ± 0.19 ON TOP of
per-class τ, 5/5 folds, mean−2sd = +0.78, total +2.32.** Every real class improves; catch-all
**−0.03**; catch-all-excluded +1.36. ✅ **Verified end-to-end**: predicted increment +1.31,
`eval.py` measured **+1.34**, per-class within 0.02. ⭐ **The budget does not rise** — 200 tiles
still, and the combined rule at 200 (+1.60) beats τ alone at 800 (+1.26). ⭐ The fit rediscovered
§7.7 unprompted: `background` → 0.41, `water` → 2.55, and §7.7 found every mechanism-(B) pixel is
water. ⚠️ Quote the **increment**, not a subsampled absolute (the subsample carries a ~0.28 offset
that cancels in the increment). ✅ **All four cells are now measured:** LoveDA +1.16 τ / **+1.16** scale, Potsdam +0.75 / **+4.92**, ConInfer-LoveDA **+2.51** / **−0.10** (pre-registered, C1 falsified). ⭐⭐ **CORRECTED 25 Sep: ConInfer-POTSDAM gives τ +1.99 / scale +1.77 ± 0.12, 5/5 folds, mean−2sd +1.52 — so lever 2 is NOT SAM 3-specific.** The −0.10 was LoveDA, which is also the SAM 3 dataset where the scale gains least (+1.16 vs Potsdam's +4.92): backbone and headroom were confounded. ⭐ On the WIDE range (0.10-10) it is **+2.68 ± 0.21**, and the paired increment **+0.91 ± 0.11, 5/5, mean−2sd +0.69** — the only dataset where widening is a gated win. ⭐ Gauge-free, on the 3 classes with identical prompts: **`tree`:`car` is 41× under SAM 3 and 53× under CLIP — they agree**; ⛔ **`building` disagrees ~8×**, because SAM 3 already finds it at 92.37% recall and CLIP at 62.72%. **Part dataset, part backbone.** ⛔ 3 of 6 prompt lines differ between the two pipelines there, so cross-backbone MAGNITUDES are not controlled. @ARGMAX_SCALING_RESULTS.md. ⚠️ OpenEarthMap is **underpowered, not missing** — 384 tiles swing 10 points across folds against a ~1 mIoU effect, so it cannot measure either lever. ⛔ **The "levers substitute" reading is RETIRED — refuted 11 Sep, @SUBSTITUTION_RESULTS.md.** LoveDA's domains span **35×** in τ gain (rural +2.77, urban +0.08) and their scale gains are **+1.22 / +1.25** — a **+0.03** difference against se **0.35**, where substitution's own range is 5 points. A refutation from power. ⭐ **They are INDEPENDENT**: the scale gain is invariant to what the threshold collected, consistent with disjoint error mass (τ → the 94.0% below threshold; `w` → the 6.0% argmax-lost + 9.9% real-class confusion). ⚠️ Two strata of one dataset — same gate, needs a fourth.

⛔ **A TWELFTH label-free attempt, and it fails too — @REACHABILITY_RESULTS.md, 4 Sep.**
"Reachable" discard (below τ with a real-class argmax, so a threshold can touch it) vs
"unreachable" (the argmax already picked the catch-all). Label-free, and it looked like it
would resurrect §9f's criterion. It does not: over four live rows it scores ρ **+0.400**
against the discard rate's **+0.800** and the published τ's **+0.949** — **worse than the
statistic §9f already closed.** Potsdam's residual is **98.11% reachable** and gains only
+0.59; LoveDA `water` gains +6.78 on the *second-lowest* self-reachability. §9g's `tree`
anomaly is **not** repaired. ⭐ One real finding survives: **ConInfer's published OEM
threshold cannot fire** (`conf` floor 0.1042 vs `prob_thd` 0.1), so that −0.39 row is an
un-thresholded argmax and not a like-for-like transfer test.
⛔ **Do not look for a thirteenth statistic that fits five points.**

⛔ **⭐ The label-free bound is now CLOSED with a mechanism, and §9a's stated reason was wrong.**
`precision_proxy.py`: **precision IS predictable without labels** — `mean_conf` ρ +0.943 p 0.017,
cross-head `sem_inst_agree` ρ +0.886 p 0.033 (exact enumeration, 720 relabelings) — **and it buys
nothing**, best row +0.42 against a random-control p95 of +0.58 and a +1.24 oracle bound. Because
precision does not determine the threshold: ρ(precision, oracle τ) = −0.429, p 0.419, and the
relation is **non-monotone** (water 88.5→0.175, road 68.5→**0.675**, barren 55.6→0.375). **The real
bound: the optimal per-class τ solves a COUPLED multi-class IoU objective — raising one class's τ
moves pixels into `background` and changes every other class's optimum — so no per-class scalar can
express it, measurable or not.** That is why §9b's 6-parameter fit works and every 1-parameter rule
fails. **Eleven label-free attempts now, all bounded and explained.** WEEK3 §9d.
⛔ **Threshold tuning is closed for LABEL-FREE rules — but not for the reason previously recorded.** Sweeping one
*global* τ finds nothing (+0.04 LoveDA), but **per-class τ is worth +1.46 with real classes
+8.63** — `water` at τ=0.170 alone gains 6.70 IoU, and the oracle thresholds span 0.170–0.595.
**No label-free rule reaches it**: Otsu −0.17, presence-scaled −0.74, equal-commitment −2.98, all
*below* the published τ. The oracle exploits per-class **precision**, which is label-derived by
definition. WEEK3 §9a.

⛔ **Drop the DINOv3 *detection* plan** (labelling is a separate question — see below).** Detection already works on OEM (0.913) and recovery still
fails there, so better detection buys nothing.

### Week 3 detail — LoveDA

`M_global` was built, validated, and found **not to earn its place**. The headline shifted:

- **Labelling is solved.** A plain neighbour vote over SLIC atoms is worth **+3.62 mIoU** given
  an oracle that says which regions to touch.
- **Detection is the entire problem.** Nine signals — `conf` .582, `fconf` .559, `gap` .558,
  `spres_arg` .520, `fgap` .447, `spres_max` .434, region `mean_conf` .576, novelty .514/.528,
  texture **.622** — all at chance against a 43.1% base rate and a ~0.53 floor.
- **Honest recovery is +0.04 mIoU.** With an oracle detector, +3.62. Detection does not find more
  right answers (61.3M vs 59.5M correct); it avoids wrong ones — **228M → 48M, 4.7×**.
- ⛔ **The co-occurrence prior adds +0.2 over a neighbour vote; a *perfect* matrix adds +0.3.**
  It works only where 4+ classes border the region (+2.03 mined, +5.44 oracle) — 10% of the
  residual. **It is an ablation row, not the thesis.**
- ✅ **Atomisation is settled and matters far more:** SLIC oracle ceiling **92.8%** vs connected
  components' 72.8%. Closes ROADMAP Week 8's open question.
- ✅ Gate 1 passes (ρ +0.757, circularity retired at −0.257); ⛔ Gate 2 fails **against ground
  truth too** — a perfect M would *reinforce* forest→agriculture.

⚠️ **Superseded numbers.** +3.47 and 48.4% were measured on connected-component atoms. Quote
**+3.62** and **56.1%**. ⚠️ **`selective_recovery_miou.py` once leaked GT** by scoping regions to
`gt >= 2`; fixed, and `--regions oracle` reproduces it deliberately as an upper bound only.

### Phase 6 — publication hardening. See @ROADMAP.md Phase 6 for the full plan.

Ranked by acceptance probability per hour. ⭐ **§6.1 is worth more than the rest combined**: catch-all
share is a variable *we control* (it is set by the prompt vocabulary), so intervene on it instead of
stratifying — merge OEM classes into `background` at increasing doses, **with a class-count control
that merges the same classes into each other**, and re-measure detection AUC. That upgrades §7 from
"stratification, not intervention" to an actual intervention, closing the weakest joint in the
strongest claim. ~3 GPU hours. **Commit the predicted ordering before the first run.**
Then, CPU-only: **§6.2** stratify by *discard rate* rather than domain — it is label-free, so if the
calibration gain tracks it the paper ends with a deployment criterion instead of a caveat; **§6.3**
report catch-all-excluded mIoU everywhere, now that the artefact is measured in *both* directions
(OEM +22.67 inflating, LoveDA-urban −3.51 deflating); **§6.4** the one label-free family §9d does
*not* bound — a **coupled** objective (maximise cross-head agreement over the whole τ vector) rather
than another per-class scalar, gated at the random control's +0.58.

⛔ **§6.2 answered, and it is a NEGATIVE — WEEK3 §9f.** There is **no label-free rule for *when*
calibration pays.** Stratifying by the label-free catch-all fraction (ρ +0.885 / +0.924 with the
labelled discard, so the proxy is sound): LoveDA is **U-shaped** — the most *reliable* gain is the
**lowest**-residual stratum (+2.13 ± 0.18) and the highest-residual one is worthless as guidance
(+3.22 ± **3.15**, worst fold **−1.22**); OEM is inconclusive with the random control moving nearly
as much. ρ = +0.400 and **−0.500** — opposite signs. ⚠️ Don't rescue it with a variance reading
either; that flips sign too.
⭐ **One bound explains both halves:** you cannot pick the thresholds without labels (§9a/§9d,
eleven attempts) *and* you cannot predict whether picking them will pay without labels (§9f, two
datasets). **The ~200-tile cost is irreducible — it buys the answer and the question together.**
⚠️ §9e's rural/urban gap is therefore **not** residual size. Likeliest cause is **class
composition** (the gain lives in `water`/`forest`, which have the large P−R asymmetries and which
rural has more of) — untested, and a cheap CPU check if it is worth closing.

⭐/⚠️ **§9e's rural/urban gap is HALF explained — WEEK3 §9g.** Decomposition (arithmetic, since
mIoU is an unweighted mean): **`water` 48% + `forest` 37% = 85% of the 2.68-point gap.** Across the
12 (domain, class) cells the **precision−recall GAP** ranks which classes move (ρ **+0.713**,
p 0.013) — a measured confirmation of the method's stated mechanism — while ⭐ **precision alone
explains nothing (+0.168, p 0.60)**, the same lesson as §9d arriving independently.
⛔ **But `water`, the largest contributor at 48%, is NOT explained**: share 11.6% vs 11.8%, P−R gap
+35.0 vs +34.4 — effectively identical — yet Δ IoU +10.15 vs +1.22, an **8× difference**. Roughly
half the gap still has no mechanism. **Say this before quoting the ρ.** `forest` *is* clean (recall
9.9 vs 68.9, discard 67% vs 12% — opposite regimes). Hypothesis for water, **unmeasured**: §9d's
coupling — in urban, lowering water's τ takes pixels from dense `building`/`road`.

⏳ **TIMELINE — there is no near deadline.** EarthVision 2027 runs with CVPR 2027; the date is **not
officially published** and past years put it in **early March 2027**, so plan on **~6 months** and
verify the CFP when it posts. Phase 6's "submit now" stop rule was calibrated for a two-week horizon
and **no longer applies**. See @ROADMAP.md Phase 7: ConInfer (§7.1, one week, its own conda env —
**never touch `segov3`**), datasets 3–4 (§7.2 — **ISPRS registration is the slow path, do it first**;
pre-register the prediction, then repeat the vocabulary intervention so the causal claim rests on two
datasets), the coupled label-free objective (§7.3, one CPU day, gated at +0.58), and a writing pass
(§7.4 — 75 em-dashes, one per 3.6 sentences). ⛔ **Content freeze 1 Jan 2027.** With §7.1–§7.2 done,
**IEEE TGRS becomes plausible** and it is rolling, so there is no deadline to miss.

⛔ **ConInfer work is governed by @CONINFER_RUNBOOK.md — read it before installing anything.**
`scripts/setup_coninfer.sh` **refuses to run while `segov3` is active**, creates a separate
`coninfer` env, and snapshots `segov3`'s package list; `--verify` diffs it afterwards. A matching
package list is *necessary, not sufficient* — the real gate is behavioural: `eval.py
./configs/cfg_loveda.py` must still give **47.38**. ⚠️ Reproduce *their* published number before
evaluating on our splits, and report the row in **both metrics**, since a gain concentrated in the
catch-all is exactly what §9h says to check for.

⭐ **ConInfer runs, reproduction IMPERFECT — see @CONINFER_RESULTS.md and @CONINFER_RUNBOOK.md.**
Published **39.33** LoveDA / **41.95** OEM; ours **36.99** / **29.90**. ⛔ **Drop OEM** (−12.05, and
we hold only 384 of 500 tiles); ✅ **use LoveDA** (−2.34 on the *full* official split) and **report
both numbers**, theirs and ours, so the reader sees the reproduction gap. Ruled out as causes:
label encoding, prompt order, image format, `feature_up` (setting it True changes *nothing*), and
alphabetical subset bias (73 cities, aachen→zanzibar). Stopped there deliberately. ⚠️ **Most of the gap is the BACKBONE** (CLIP ViT-B/16 @448 vs SAM 3 @1024); our
contribution is the +1.16 over SegEarth-OV3, and claiming the 11.54 would be §8.1's error in our
own table. They tune `prob_thd` too (0.8/0.3/0.1) and are ~10× faster at inference — report both.
⭐⭐ **§7.1a DONE — per-class τ TRANSFERS TO A CLIP BACKBONE.** Fitted at *their* τ=0.8 on the
ConInfer cache (both gates passed: instrumented run 36.99 exactly, `conf` in [0.16, 0.96]):
**+2.51 ± 0.34 five-fold, every fold positive (worst +2.22), catch-all-excluded +1.94** — *larger*
than SAM 3's +1.18/+1.36 — and **every one of the 7 classes improves**, which our SAM 3 result does
not manage. Calibration needs only **~25 tiles** here against ~200. ⭐ **The claim is no longer
about SAM 3**: it is a property of *any pipeline that thresholds per-class scores*, demonstrated on
two architectures, two methods and two operating points. ⭐ **And our method COMPOSES with the
nearest competitor** — their 36.99 → 39.52 — so we improve ConInfer rather than beat it.
⚠️ `background` +6.01 is a third of the full gain (not §8.1's 110%, and the excluded column is
independently positive) — quote both. ⚠️ It is a **delta on our reproduction**, not on their 39.33.
⚠️ `tau_cv.py`'s closing "train→val −0.12" line is SAM 3 boilerplate, never tested here.

Next, in order:

1. **Write.** @PAPER_OUTLINE.md has the skeleton, the section map and the figure list.
2. **One timeboxed DINOv3 detection attempt** — hard gate **AUC ≥ 0.70 size-controlled, or stop**.
   `appearance_detection.py` already takes a feature array. One week, not two.
   ⚠️ Do not cite ConInfer's +2.80 as evidence this will work; it does context modelling, not
   residual-class detection. An earlier note in this project overstated that.
3. **A second dataset — non-negotiable.** Every number is one split of one dataset. OpenEarthMap
   is the cheapest second point (~25 min/pass). One dataset is a desk reject.

## How to work on this

- **Measure before deciding.** Every open question in ROADMAP has a cheap experiment attached.
  Run it rather than arguing from intuition.
- **Validation gates are hard stops.** Instrumentation changes must still reproduce 47.37 mIoU
  and 29.68% discard. If they don't, the patch changed behaviour.
- **Cache SAM 3 outputs.** Downstream stages get re-run hundreds of times during ablations.
  Never pay encoder cost for arithmetic on a saved confidence map.
- **Seed everything, log every config.** Ablation tables assembled from unlabelled runs are how
  projects die in week 11.
- Keep a `LOGBOOK.md` entry per working day: what was tried, what broke, what the number was.
- Push back when the plan is wrong. A correction now is cheaper than a rewritten results
  section in week 11.