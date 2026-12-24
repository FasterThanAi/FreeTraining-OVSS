# FreeTraining-OVSS

Final-year research project, IIITDM Kurnool (guide: Shounak Chakraborty). Goal: a publishable paper on
open-vocabulary semantic segmentation (OVSS) of remote-sensing images with SAM 3 and CLIP pipelines.

**This file is short on purpose (trimmed 6 Nov 2026).** The full history of every experiment, with every number and
every retired reading, is in `docs/PROJECT_HISTORY.md` (the old CLAUDE.md, verbatim). Read the relevant section there
before re-opening any direction. File references below are plain paths: open them when needed.

---

## 1. Rules for working in this repo (all of them are lessons from real mistakes)

**Measurement**
- **Pre-register before running.** Every experiment has `prereg/predict_<name>.md` committed BEFORE the run:
  predictions, bars, gates, branches. Nothing is changed after seeing results. A failed prediction is reported as failed.
- **Gates are hard stops.** A run first reproduces a recorded number (e.g. SegEarth-OV3 LoveDA 47.38 / 29.68% discard).
  If it does not, the code changed behaviour.
- **Every design choice records why, and why not the other way (user, 24 Nov 2026).** Each pre-registration has a
  "Why" section and, per decision, the alternative not taken with its reason and status (measured / argued /
  untested). The equal-label paper's decisions are collected in `docs/DECISIONS.md`; add a row with every new run.
- **Compute the peeking-oracle ceiling before building anything.** If perfect knowledge buys little, stop.
- **Before pre-registering, list the closed results that predict this experiment's failure** (search §5 and
  `docs/PROJECT_HISTORY.md`). If two or more already predict it, do not run it, unless the pre-registration names
  what is different this time. Idea 1 and Stage 0 both failed in ways that closed results had predicted (levers 3–5
  null, Week 3 detection near chance, MapCtx phase 1 image features +0.10 / +0.02).
- **Every failure gets a root cause before anything closes (user, 15 Nov 2026).** A failed gate or prediction is
  checked for a fault in our own code or logic first (code review, logs, an equivalence or rerun test), and the
  cause is written into the results folder. A stopped part may be re-opened, under a pre-registered amendment.
- **Scorecards are generated from the prediction list.** Hand-written verdict prose was wrong 8+ times. Read every
  verdict against its own table.
- **Report both metrics, always:** full mIoU and real-class (catch-all-excluded) mIoU. Label which one a number is.
- Never quote a mean without the per-class table when one or two classes carry it.

**Code and runs**
- Every script ships with a CPU **self-test** and a one-line check command for the workstation. Run it first.
- Test on the same Python as the workstation (3.11) and think about GPU-only paths (device, dtype, `inference_mode`).
- Long runs: `nohup bash scripts/run_X.sh > ~/logs/X.log 2>&1 &`, then `sleep 3; tail -F ~/logs/X.log`.
  Use `tail -F`, not `-f` (it races the background start).
- **Never `git pull` while a runner is running**: bash reads the script from disk while it runs.
- Runners commit their results, then `git pull --rebase --autostash` before `git push`.
- Cache model outputs; never pay encoder cost for arithmetic on a saved score map. Seed everything, log every config.
- Paper numbers come only from generated macro files (`paper_audit/numbers_*.tex`, written by `scripts/make_*_macros.py`).
  No number is typed by hand.

**Git**
- Work on branch `claude/sam3-eccv2026`. No pull requests unless the user asks.
- Never delete branch `history/pre-reimport-oct18`.
- Datasets, checkpoints, caches and venvs are gitignored; never commit them.
- If `README.md` looks wrong (the GitHub profile README overwrites it on Mac commits): `git checkout HEAD -- README.md`.

## 2. Environment — do not "helpfully" upgrade anything

| | |
|---|---|
| conda env `segov3` | Python 3.11 · torch 2.4.1+cu121 · mmcv 2.2.0 (prebuilt torch2.4/cu121 wheel) · mmsegmentation 1.2.2 with `MMCV_MAX` patched to `'2.3.0'` |
| conda env `coninfer` | ConInfer / SegEarth-OV / CLIP methods (its own env; `scripts/setup_coninfer.sh`) |
| hardware | RTX 2000 Ada, 16 GB, power-capped at 70 W. A full LoveDA val pass ≈ 24 min |

- **Never install into `segov3`**, never `pip install -U`, never mmcv-lite, never build mmcv from source
  (system nvcc 13.3 vs torch's 12.1).
- `~/SegEarth-OV-3` (baseline clone) ships a **vendored `sam3/`** that shadows `~/sam3`. Do not edit it; patch only
  by monkeypatching from our scripts.
- In the SegEarth-OV3 segmentor, the SAM 3 model lives in `model.processor.model`; it is not a registered submodule.
  `Sam3Processor.set_image` runs under `torch.inference_mode`.
- The instrumented segmentor is `reference/segearthov3_segmentor.py`; runners copy it into `~/SegEarth-OV-3`.
- **Two machines, one remote** (`github.com/FasterThanAi/FreeTraining-OVSS`):
  - the Linux workstation (`~/FreeTraining-OVSS`) does all measurement (GPU, data, `~/outputs`);
  - the Mac does docs and planning.
  - `~/final year pro/Final_year_project` on the workstation is a dead folder.
  - HTTPS push from the workstation needs a GitHub PAT.

## 3. Writing rules (from three peer reviews of the October draft, "review v6": 4 / 3 / 3)

1. Never call a method "training-free" if it needs target-domain labels; say **few-label** and show the label-budget
   curve (5/25/50/100/200) in the main text. Never call this work "unsupervised": the vocabulary is given.
2. A contribution sentence must name something NEW; known parts plus "we do not claim them" reads as no novelty.
3. Every reported limitation needs an analysis or a mitigation next to it.
4. Any per-class score adjustment must be compared against post-hoc logit adjustment (Menon et al. 2021) and an
   additive bias, on the same labels and objective.
5. Every input-side change (context window, TTA, extra model) needs a cost table: s/tile, GPU memory, forward passes.
6. A component whose gain varies by dataset needs a stated, tested rule for when it helps, or it is a sensitivity.
7. Show generality across sensors/resolutions for every inference-protocol claim.
8. Write for a reader who has never seen this repo: define each term once, one story per section, fewer numbers.
9. Any new architecture must report a cross-domain arm, unseen-class mIoU and the label curve.

**Wording and citations that are fixed:**
- Write "selection of the published threshold is not reported", never "they tuned it on labels".
- Never put "unreported" in the paper TITLE.
- Never claim "first to observe tile isolation" (Lim et al., IEEE Access 2026).
- Do not name the target venue in repo docs.
- Required citations:
  - the threshold condition q = IoU/(1+IoU) is the IoU form of Lipton et al. (2014);
  - per-class logit scaling is prior correction (Menon et al. 2021);
  - predicting on a larger window is U-Net's overlap-tile (Ronneberger 2015);
  - extending keys/values across windows is GLA-CLIP (CVPR 2026) and OV-Stitcher (CVPRF 2026).
- SegEarth-OV3's "training-free" means annotation-free; SimFeatUp is trained on unlabelled images.

## 4. Baseline (SegEarth-OV3, arXiv 2512.08730). Full table: `BASELINE_NUMBERS.md`

| dataset | published | ours | note |
|---|---|---|---|
| LoveDA | 47.4 | **47.38** | the primary gate |
| Potsdam | 57.8 | 57.83 | |
| Vaihingen | 60.8 | 60.76 | |
| UAVid | 54.7 | 56.86 | +2.16, unexplained (published protocol: test split in 1020 crops; ours: 70 val frames) |
| OpenEarthMap | 42.9 | 44.16 | 384 of 500 tiles, anchor only |
| DLRSD | — (no row) | 37.89 | no reproduction gate |

- **ConInfer:**
  - published LoveDA 39.33 / Potsdam 49.99;
  - ours 39.79 / 50.52 at its published batch 50;
  - at batch 8 it reads 36.99 / 47.32.
- `cfg_gid.py`, `cfg_gf7-building.py`, `cfg_gf-road.py` ship no vocabulary file and are unusable.

## 5. What is settled (details and every number in `docs/PROJECT_HISTORY.md`)

**The co-occurrence prior is dead.** It adds +0.2 over a neighbour vote, and +0.3 with a perfect matrix. Do not revive
it. PMI facts that stand:
- use `PMI_bnd` (boundary marginals), 0.574 bits vs a 0.003 permutation floor;
- signed and Dirichlet-smoothed;
- "road is a hub" is refuted.

**Lever 1, per-class threshold τ, fitted on ~200 labelled tiles; no weights trained.**
- Gains: LoveDA +1.18 ± 0.45 (5-fold); Potsdam +0.75; UAVid +1.34; DLRSD +2.37; ConInfer-LoveDA +2.51.
- Verified end to end by `eval.py` on 5 datasets.
- It is a rural result on LoveDA (rural +2.77, urban +0.10). It does not transfer across domains, and must be
  calibrated on the distribution evaluated.

**Lever 2, per-class scale before the argmax.**
- Gains: LoveDA +1.16; Potsdam +4.92; UAVid +5.89 (64% of it was a bad prompt; the method's UAVid gain is +3.22);
  DLRSD +5.84; Vaihingen ~0 (fails its permutation control); ConInfer-Potsdam +1.77, ConInfer-LoveDA −0.10.
- The variation is unexplained: the opportunity rule failed its first extension.
- The levers are independent, not substitutes.
- Levers 3–5 (head fusion, presence power, affine) are null.
- The scale is an additive log-score bias. Fitted-t Menon logit adjustment does not reproduce it (C − LAt +0.21 to
  +6.65; see the audit-finish scorecard).

**The threshold law.**
- The IoU-optimal τ sits where local precision = IoU/(1+IoU). It holds on 6 of 7 caches and both backbones.
- Aggregate precision misses that target 5.2–29.8×, which diagnoses 12 failed label-free rules.
- **Label-free threshold estimation is closed:** the curve must be within ±0.05; the best of four hand-made
  estimators reached 0.111.
- Closed with reasons: label-shift transfer (appearance shift), cross-model agreement (correlated errors), click
  calibration, vocabulary search.

**Vocabulary is the largest lever, and no rule picks it.**
- The same rule gives UAVid +3.53 and Potsdam −2.71; LoveDA `barren` synonyms are worth +4.94.
- A fitted vocabulary substitutes for the scale.

**Context (the real orthophoto around a tile).**
- SAM 3, verified by `eval.py`: Potsdam +4.25, Vaihingen +2.82, both label-free. It adds to the levers: Potsdam
  57.60 → 65.79.
- Controls: scale alone ≈ 0; the right neighbourhood (vs another image's) carries the gain.
- Four pipelines on Potsdam all gain. Not general:
  - SegEarth-OV loses on Vaihingen through resolution (+0.61 at matched scale);
  - ConInfer loses at matched scale;
  - on LoveDA (1024 tiles) the window's resolution cost cancels the content gain: c − f +2.19, c − a +0.67 n.s.,
    full mIoU −2.26.
- Hazard: SAM 3 / ProC-SAM3 paint the surround's class onto the tile (spillover); ConInfer erases it (contrast).
- Presence swap: the gain is dense evidence plus a matching gate, not presence alone.
- Prior art for tile isolation: Lim et al., IEEE Access 2026.

**The audit (the paper's current line, `paper_audit/`).**
- Price list: a typical published method step is worth a handful of labelled calibration tiles (17 of 22 steps
  ≤ 200, median 5, nested intervals).
- The SAM 3 backbone gap is > 200 tiles everywhere. Label-free protocol choices (context, one word) are > 200.
- Equal calibration: the CLIP ranking survives (Kendall +0.81 to +1.00). No 2026 challenger keeps a resolved
  land-cover lead.
- ConInfer depends on batch size and order:
  - batch 50 vs 8 is worth +2.8 / +3.2;
  - the sorted order beats all 23 random orders.
- Statistical unit: scene-level DEFF 3.23–8.24. 7 of 26 tile-significant steps lose significance at the scene unit.
  LoveDA id blocks are not spatial.
- Prices only hold for labels from the evaluated distribution (S2 ⛔).
- 200 labelled tiles are worth more as student training data than as calibration (SegFormer-B2 fused beats
  calibrated SAM 3).

**Other closed directions:** scene-adaptive calibration; adaptive fusion; cross-dataset student; prototype head;
height prior (label-free refuted); joint grounding; self-exemplars; geographic disparity; certified precision;
benchmark resolvability (reporting recommendation only); MapCtx per-pixel view arbitration (phase 1, I1–I6 ⛔).

## 6. Current state (7 Nov 2026)

**SUBMISSION ITEMS 1-7 DONE 6 Dec (`docs/SUBMISSION_PLAN.md`, DECISIONS rows 21-32).** GPU runs, each pre-registered
and scored with generated causes for every failed prediction: FTES (E1 ✅ E2 ⛔ E3 ⛔), LoRA (L1 ⛔: LoRA beats FT on 4
of 5; L2 ⛔ L3 ⛔: it loses never-labelled classes more; L4 ✅), FSS-SAM3 (V1 ⛔ V2 ✅ V3 ✅), OpenEarthMap (O1-O4 ✅
O5 ⛔), LRS = LoRA fused (R1-R3 ⛔; halving costs more than the network adds). Recommended 25-tile arm by the
pre-registered rule: LoRA on all 25 tiles (best on 3 of 5; FTS best on LoveDA, FTES on UAVid). Paper rewritten
(`paper_equal/`, main 11 pp, supplement 21 pp, both compile clean); benchmark package has 12 arms. Our faults found
and fixed this round: LoRA OOM on empty-label steps (memory only), OEM data path, LRS budget clock, card formatting.
Disk clean-up 6 Dec (user-approved): old audit caches and closed fable_outputs deleted (list in the plan).
Open: labelling study (two annotators); release decision (authors).

**SECOND BASE MODEL (SegEarth-OV, CLIP ViT-B/16) SCORED 23 Dec (`prereg/predict_clip_base.md` + A1-A3, `results/clip_base/SCORECARD.md`,
DECISIONS rows 61-62): C1 ✅ C2 ✅ C3 ⛔ C4 ✅ C5 ✅ C6 ✅ C7 ✅ C8 ✅.** Same tiles, draws and seeds as SAM 3; ~33 GPU-hours.
- 25 tiles, fine-tune / LoRA − tuned rule: +4.91 to +25.08 on 5 of 5. With the network − frozen fusion: 4 of 5 (+1.39 to +6.48), UAVid tie.
- C3 ⛔: adapted CLIP alone beats the small network on DLRSD only (25 tiles); at 200 tiles the network leads on 5 of 5. Mostly `car`
  (−15 to −46 IoU points); cause file `C3_CAUSE.md`.
- Never-labelled classes: FT lowers 13 of 15 cells, LoRA 15 of 15; deferral within 1.0 on 30 of 30.
- One LoveDA region: adaptation loses, but the tuned rule gains +2.87 on CLIP. Say "nothing helps" of SAM 3 only.
- Speed trick: one upsampling matrix per window (`scripts/clip_adapt.py`, gate G-pub). Numbers: `scripts/make_clip_macros.py`.
  Benchmark: `benchmark/arms_clip/`.

**THE ADVICE TESTED ON OPENEARTHMAP, SCORED 24 Dec (`prereg/predict_oem_confirm.md` + A1-A2, `results/oem_confirm/SCORECARD.md`, DECISIONS rows 63-66):
A1 ✅ A2 ✅ A3 ⛔ A4 ✅ A5 ✅ A6 ✅ A7 ✅ A8 ✅ A9 ✅.** Two stops were faults in our code (graph kept on an empty step; missing 5-tile list), both fixed.
- 25 tiles: LoRA 56.36; − tuned rule +7.62, − frozen fusion +3.17; − fine-tune +0.99 [−0.35, +2.50] (A3; `water` in draw 1, `A3_CAUSE.md`). Never say LoRA is best here.
- A third of the classes never labelled (three groups): FT −4.43 to −17.31, LoRA −6.64 to −24.65 on them; deferral within 1.0 in 6 of 6; LoRA + deferral
  +4.09 to +7.12 over all land-cover classes. 5 tiles: FT / LoRA − tuned rule +4.22 / +3.95.
- Numbers: `scripts/make_oem_macros.py` (`--check`). Benchmark: LR at 25, and P_A, P_C, FT, LR at 5 on OpenEarthMap. No further recipe on these tiles.

**The paper.** `paper_audit/main.tex` is the audit paper, 22 pp, compiling clean (abstract 249 words).
- Review v6 items done:
  - R5: logit-adjustment table `tab:la`;
  - R6: cost sentence (window ×1.09–1.10 s/tile, 5.4 → 5.7–5.8 GB);
  - writing pass (abstract, jargon removed, few-label paragraph);
  - R3 (7 Nov): `sec:bound` has four routes without target labels, including learning from other benchmarks
    (amortcal, Stage 0 concept test). It shows the per-class τ is near all that the scores give (Stage 0 probe), and
    has a paragraph "Why calibration does not travel, and what to do" (cause plus three mitigations);
  - R4 (7 Nov): paragraph "When the scale pays, and how sensitive it is" (where it acts, the failed size rule, the
    four-dataset search-range sensitivity);
  - cross-tile attention is one paragraph in `sec:loveda` ("Neighbours inside the encoder"), with cost and the
    wrong-place control; it cites GLA-CLIP and OV-Stitcher (OV-Stitcher as an arXiv preprint: its CVPR Findings
    venue is unconfirmed).
- New macros come from `scripts/make_transfer_macros.py` → `numbers_transfer.tex`.
- Still open: venue and page length.

**EXTERNAL REVIEW OF THE EQUAL-LABEL PAPER (14 Nov, branch `fable/research`): plan `docs/REVISION_PLAN.md`, response
`paper_equal/RESPONSE.md`.**
- Valid points: the catch-all sentence was wrong (abstention raises land-cover mIoU); LoveDA is a random tile split
  (36% of evaluation tiles touch a labelled tile); fusion and unlabelled classes; intervals; tiles ≠ effort; 22-step
  table; visual-support few-shot SAM 3 papers (Tsai et al., Bai and Ni, Dabaja and Celik; read 14 Nov) missing.
- SAM 3 is ICLR 2026 (proceedings page). M2C: no MICCAI record found; stays arXiv.

**FINE-TUNED SAM 3 AT EQUAL LABELS (`prereg/predict_sam3_finetune.md`, F1-F9; `results/sam3ft/`).** Recipe: SAM 3's
released few-shot one on everything after the two encoders (40.5M parameters), 250 steps at 25 tiles.
- P1 (n = 25) scored 23 Nov (`8b968e2`): F1 ⛔ on 5 of 5. Fine-tuned SAM 3 beats the fused published model (FS − FT
  −0.93 to −2.07, intervals below 0), and the levers/prompts (F3, F4 ✅).
- Amendment A1 (fine-tuned halves fused with cross-fitted students, n = 25) scored 24 Nov (`bd0b5ed`,
  `SCORECARD_fuse.md`): A1-1 ⭐ ✅ (3 of 5) A1-2 ✅ (5 of 5) A1-3 ✅. FTS − FS +1.07 to +4.42, all intervals > 0: the
  new best use of 25 tiles. Reading (`FUSE_READING.md`, descriptive): the network adds to the fine-tuned halves on
  4 of 5, but halving the tiles costs 2.3-2.8 on LoveDA/Potsdam; UAVid's FTS − FT is mostly halves − full (+1.92);
  DLRSD α = 0 on 3 of 3; Potsdam full mIoU FTS − FT −1.86 (clutter).
- Phases P2-P6 (n = 5, 200; unseen-class unit; top-8-block arm; hindsight; n = 50, 100) running from 24 Nov 00:50,
  `scripts/run_sam3_finetune.sh`, log `~/logs/sam3ft.log`, ~48 GPU-hours. Prior art: Blushtein-Livnon et al.,
  arXiv 2512.15564 (cited).
- GPU queue after the phases (24 Nov, each pre-registered before running; one job at a time by wait patterns):
  1. ensemble control `prereg/predict_sam3ft_ensemble.md` (E1-E6, ~6-7 h, `~/logs/sam3ft_ens.log`);
  2. FTS at 200 tiles `prereg/predict_sam3ft_fuse200.md` (B1-B5, user approved, ~22-30 h, stop at 45 h,
     `~/logs/sam3ft_f200.log`);
  3. FT with labels from one LoveDA region `prereg/predict_sam3ft_region.md` (R1-R4, ~3 h, `~/logs/sam3ft_region.log`);
  4. per-pixel transitions published × FT at 25 (saved weights) and 5 (same-seed retrain)
     `prereg/predict_sam3ft_pixels.md` (X1-X3, descriptive, user's request, ~4-6 h, `~/logs/sam3ft_pixels.log`);
  5. never-labelled classes after fine-tuning, phase 0 (the anchor's ceiling and the known remedies: scope = DitHub /
     FC-CLIP, WiSE-FT, calibrated stacking, deferral) `prereg/predict_sam3ft_scope.md` (Z1-Z6, user's go-ahead 25 Nov,
     ~11-12 h, stop at 20 h, `~/logs/sam3ft_scope.log`). Scope is prior art (`docs/PRIOR_ART_SCOPE.md`, full texts
     read 25 Nov); phase 1 (the anchor) only if Z1 passes and the user approves.
  6. never-labelled pixels as negatives for the labelled words (P3's unit, one change; user's go-ahead 25 Nov,
     "start with 1") `prereg/predict_sam3ft_neg.md` (N1-N5, ~8.5 h, stop at 12 h, `~/logs/sam3ft_neg.log`).
  7. concept-bank decoding, stage 1 peeking ceiling (`prereg/predict_concept_bank.md`, K1-K2; 133 non-legend SAM 3
     concept maps linearly combined, LoveDA + Potsdam draw 0; user's "start with preregistration" 27 Nov; ~3 h, stop
     at 8 h, `scripts/run_concept_bank.sh`, `~/logs/concept_bank.log`). Prior art: ConceptBank (arXiv 2602.06333,
     label-weighted synonym prompts on frozen SAM 3, LoveDA/Potsdam/Vaihingen) must be cited in the equal-label paper.
  8. legend-swap test (`prereg/predict_legend_swap.md`, S1-S2; specification vs recognition: merged class told by
     name / one-line definition / k tiles; LoveDA, Potsdam, Vaihingen draw 0; user's "do 1" 27 Nov; ~40 min GPU,
     stop at 3 h, `scripts/run_legend_swap.sh`, `~/logs/legend_swap.log`).
  Monitoring shells must not contain the runner names in their command line (the runners' `pgrep -f` would wait on them).
  ⚠️ **Queue stalled from 27 Nov 17:34 (pixels done) to at least 28 Nov 09:36:** every runner's second wait
  (`memory.used > 1500` MiB) never cleared, because desktop graphics (Xorg, browsers, the editor) held 1806 MiB with
  no compute process. It is a wait-logic fault, not a run fault. The fix (wait only while `--query-compute-apps`
  lists a process) needs the four waiting runners stopped, edited, committed and relaunched; stopping them was not
  permitted from the session on 28 Nov, so this is the user's call. Closing browser windows also clears it.
  9. definition queries (`prereg/predict_definition_queries.md`, M1-M5, amendment A0): activated 29 Nov (legend swap
     S1 ✅, concept bank read, user's "start the work don't wait"); UAVid only (the only one of five benchmarks with
     written class definitions, 28 Nov). `scripts/run_definition_queries.sh`, log `~/logs/definition_queries.log`,
     ~15-30 min GPU, stop at 2 h. Its wait is the fixed one (any compute process), not memory.used.
     ✅ SCORED 29 Nov 20:28 (`results/definition_queries/SCORECARD.md`): M1 ✅ M2 ✅ M3 ✅ M4 ✅ M5 ⛔. Gates exact
     (G-rec P_A 57.13 = record, G-max). D − P_A +4.92 [+2.82, +5.83] (car 63.3 → 72.0 via bus/truck, human 17.5 →
     37.6 via pedestrian/biker); benchmark names alone N − P_A +4.30 ("low vegetation": tree 53.1 → 67.8); D_only
     66.47 > P_C(200) 64.83 (descriptive); D_C(25) − P_C(25) +3.25; NOT vetoes −0.03. One dataset, 7 scenes: no
     method claim. First launch stopped by me at the smoke step: UAVid mask 0 is a class (`--gt-encoding zero`).
     In both papers (`numbers_spec.tex`).
  10. scope phase 1, the anchor (`prereg/predict_sam3ft_anchor.md`, A1-A5; user's "start phase 1" 30 Nov): on
     never-labelled training pixels the labelled words are trained towards the published score (soft BCE), scope at
     inference; control Ev = the same term on every pixel (ZiRa's form at the output). Bars: B (phase 0's best
     label-free arm, fixed from the record) and N (negatives). `scripts/run_sam3ft_anchor.sh`, log
     `~/logs/sam3ft_anchor.log`, ~17 GPU-hours (A then Ev), stop at 22 h; no weights kept. Self-test checks the
     loop equals train_ft (anchor off) and train_ft_neg (zero teacher) bit for bit.
     ✅⛔ SCORED 30 Nov 20:48 (`afafd43`, `results/sam3ft/SCORECARD_anchor.md`): A1 ✅ A2 ⛔ A3 ✅ A4 ✅ A5 ✅, all
     gates exact, ~18.7 GPU-hours. SA − B on H: LoveDA −0.30, Vaihingen +2.09, UAVid +6.34, DLRSD +4.36; SA − N:
     −1.40 / −0.20 / +11.40 / +10.09. Branch: both are training-time remedies, no method claim. Cause of A2
     (`ANCHOR_A2_CAUSE.md`): no code fault; scope at inference costs LoveDA (A − N +1.04, SA − N −1.40), as scope
     did in phase 0; Vaihingen a tie. Unscoped A vs N is descriptive only; an A-or-SA rule needs a new pre-registration.
  11. map-scale label propagation through SAM 3's tracker memory, phase 0 (`prereg/predict_memory_prop.md`, Q1-Q5;
     user's "start with the work go ahead" 30 Nov): a labelled tile is frame 0 of a path of half-overlapping crops; its
     masks are carried by the frozen tracker to targets 1-3 tiles away; arms P, TP (primary), T, J (jump), D (other
     area). Potsdam, Vaihingen, LoveDA (layout). Prior art read: `docs/PRIOR_ART_MEMORY.md`. Self-test with six-bug
     mutation check. `scripts/run_memory_prop.sh`, log `~/logs/memory_prop.log`, ~3 h, stop at 8 h.
     ✅ SCORED 1 Dec 00:17 (`d974f1b`, `results/memory_prop/SCORECARD.md`, `READING.md`): Q1 ✅ Q2 ✅ Q3 ✅ Q4 ⛔ Q5 ✅,
     gates exact (G-self 99.67-99.94, G-pub 1.000000). TP − P at d=1: Potsdam +7.00, Vaihingen +3.61, LoveDA +5.24 n.s.;
     d=2: −0.81 / −3.38 / −6.35; d=3 LoveDA −10.69 (decay, no code fault). Other-area anchor (D) far below P. Branch:
     phase 1 (in-area labels, FT/FTS at 5/25 tiles) needs its own pre-registration; propagation radius must be named.
  12. propagation phase 1 (`prereg/predict_memory_prop1.md`, M1-M5; user's "yes start" 1 Dec): labelled tiles drawn
     inside the map (n = 5, 25; 3 draws), radius one tile, propagation alone (PR) and on top of the recorded fine-tune
     (FTPR), targets and whole map. FTS not included (would pass a day). Self-test mutation-checked (nine bugs).
     `scripts/run_memory_prop1.sh`, log `~/logs/memory_prop1.log`, ~5 GPU-hours, stop at 10 h.
     ⛔ SCORED 1 Dec 05:40 (`4ed5c4c`, `results/memory_prop/SCORECARD_phase1.md`, `READING_phase1.md`): M1 ⛔ M2 ⛔
     M3 ✅ (+0.03/+0.04 whole map, negligible) M4 ⛔ M5 ⛔; gates exact; no code fault (PR reproduces phase 0, FT
     reproduces the record). On the same targets FT beats propagation (PR − FT −4.46 / −4.70 / −0.77), so FTPR − FT
     −1.52 / −2.08 / +0.73. Only 5 LoveDA tiles (where FT harms) gain +2.68. Direction CLOSED as a label use.
  13. does the specification still matter once SAM 3 is fine-tuned? (`prereg/predict_spec_ft.md`, F1-F6; user 1 Dec):
     only the query words differ (UAVid published words vs + definition nouns; six legend-swap cells name vs members),
     recorded fine-tune otherwise; UAVid 5/25 + never-labelled unit, legend swap 25. Gates G-zero (records), G-rep
     (recorded FT), G-restore. `scripts/run_spec_ft.sh`, log `~/logs/spec_ft.log`, ~19-20 GPU-hours, stop at 24 h.
     ⛔ SCORED 3 Dec 00:21 (`ccc37b2`, `results/spec_ft/SCORECARD.md`, `FAIL_CAUSE.md`): F1 ⛔ F2 ⛔ F3 ⛔ F4 ✅
     F5 ⛔ F6 ⛔; gates exact, no code fault. Gap after FT(25) −0.41 to +0.38, every interval contains 0 (zero-label
     +2.43 to +22.13): fine-tuning absorbs the specification. Never-labelled unit: D − P −10.07 never-labelled,
     −3.79 labelled. The extra untrained words drift (road takes clutter/building, vegetation takes tree 25% → 41%).
     Definitions for never-labelled classes are unsafe after fine-tuning. Anchor25 keeps the published words.
  14. anchor + scope at 25 tiles (`prereg/predict_sam3ft_anchor25.md`, Q1-Q5, G-room hard stop; written 2 Dec, `ab0feab`).
     Launched 3 Dec 09:04 (`73ffab5`); stopped at G-rep′ on DLRSD (−1.03, limit 1.0; other four within 0.46). Cause
     (`results/sam3ft/ANCHOR25_GREP_CAUSE.md`): no code fault. Recorded weights through our scoring path 43.20 vs 43.19;
     two same-seed retrains 42.16 / 43.35 (training noise 1.19 > tolerance, gate-design fault). Amendment A2 (`1b85146`):
     the W-probe decides DLRSD's G-rep′. Re-launched 10:58, budget 18 h, log `~/logs/sam3ft_anchor25_r2.log`.
     Second stop 14:02 at G-grad, FT_U25 DLRSD draw 1 (13 of 15 FT units done). Cause (`ANCHOR25_GGRAD_CAUSE.md`): its
     first training tile has no labelled pixel once 6 classes are ignored; G-grad checked only step 0 (our gate logic).
     Amendment A3: G-grad on the first labelled step (old = new bit for bit otherwise). Re-launch budget 15 h, log
     `~/logs/sam3ft_anchor25_r3.log`.
     ✅⛔ SCORED 3 Dec 21:10 (`310ffa5`, `results/sam3ft/SCORECARD_anchor25.md`, `ANCHOR25_FAIL_CAUSE.md`): G-room ✅
     (losing: LoveDA, Vaihingen, UAVid, DLRSD; FT_U25 − P on U −4.16 / −6.81 / −10.91 / −7.46; Potsdam +0.23).
     Q1 ✅ (SA − FT on H +3.72 / +5.14 / +13.78 / +6.23) Q2 ⛔ (1 of 4; UAVid +5.21, others ties) Q3 ✅ Q4 ⛔ (DLRSD
     SA − P −0.09, inside noise; scope costs DLRSD's never-labelled classes) Q5 ⛔ (3 of 5). Branch: per dataset, no
     general recipe. No code fault. Descriptive: SN ≥ SA on 3 of 5, SN − FT > 0 on 5 of 5 (known parts; no claim).
     ~11.9 GPU-hours (09:04-10:17, diagnostic 10:25-10:56, 10:58-14:02, 14:05-21:10).
  Scored 29 Nov: scope Z1-Z6 ✅ (`9b42cc1`); negatives N1-N3 ✅ N4 ⛔ N5 ✅ (`fa54567`); legend swap S1 ✅ S2 ✅
  (`49a86f4`); concept bank K1 ✅ K2 ✅ peeking only, split-half Cs_h − P_C −2.07 / +1.10 (`654b55d`; its card step
  had crashed on a JSON tuple/list bug in our code, fixed, no number changed).
- **Novelty round 2 (25 Nov, `docs/NOVELTY_ROUND2.md`):**
  - Result: no "never done before" task survived. Seven candidates were checked, and each has close prior work.
  - Read or searched: SAM 3 §A.3 (verification-based domain adaptation); Benenson & Ferrari (yes/no supervision);
    iSAGE (human-in-the-loop remote sensing); Lu et al. (area statistics); OmniOVCD and MemOVCD (change detection).
  - **Caveat on F6:** Stage B and P3 set never-labelled pixels to unlabelled for every word, so labelled words got no
    negatives there. A cheap retrain test is proposed, needing the user's go-ahead.
  - Yes/no verification at equal human time is new only as a measurement.
- **Prior art read 3 Dec (`docs/PRIOR_ART_CONTINUAL.md`):** Yan (arXiv 2611.11926, full text) already shows that
  training with some classes' pixels ignored collapses them into near labelled neighbours (Sec. 4.2): cite it, the
  diagnosis is not ours. The anchor is an LwF/MiB-type distillation (not new); negatives are the plain loss; AttrSeg's
  protocol covers "specify the rest". Equal-label paper now cites Yan, LwF, MiB, WiSE-FT, FC-CLIP, DitHub, Chao et al. Feasibility, descriptive:
    `scripts/verify_feasibility.py`, `results/verify/feasibility.json`.

✅ **REVISION CPU CHECKS SCORED 14 Nov (`6782fc7`, `results/revision_cpu/SCORECARD.md`): R1a–R1d ✅ R2a–R2d ✅ R3a–R3d ✅.**
- R1 LoveDA, evaluation tiles touching no labelled tile: fused − tuned at 25 +5.22 [+4.11, +6.36] (all tiles +5.53);
  200: +11.83 (+12.09). Amendment A1: 5 val tiles unplaced in the layout; none among labelled tiles at 5/25.
- R2 abstention: fused labels more pixels than tuned at 25 on 5 of 5; at matched coverage fused − tuned +2.08 to
  +6.40 (all intervals > 0); hindsight-best shift still +1.44 to +4.75 behind.
- R3: two-level (draws × scenes) interval of fused − tuned at 25 above 0 on 5 of 5 (LoveDA [+0.28, +9.78]); 15 of 15
  dataset-draws positive; textual-inversion paired interval > 0 on 3 of 3.
- R4 effort: a LoveDA tile 1.05 M pixels, DLRSD 0.07 M; 25 DLRSD tiles hold 13.7 of 17 classes.

⛔ **REVISION GPU PART T10 STOPPED AT GATE G-off 15 Nov (`results/label_curve/T10_GATE.md`).** Offloaded five-support
textual inversion vs record: LoveDA +0.33, Potsdam +0.71 (limit 0.5), Vaihingen +0.13. T3–T5 not scored; ten
support tiles not run. Whether +0.71 is offloading or rerun noise is unmeasured. Paper Limitations say so.
- **Re-opened 15 Nov (user's instruction; amendment A1 in `prereg/predict_revision_gpu2.md`).** Cause analysis: the
  offload patch copies values only; pre-training support fits are identical to the record on 3 of 3 datasets, final
  fits drift on all three (GPU non-determinism in training). `scripts/run_t10_reopen.sh` (log `~/logs/t10_reopen.log`)
  waits for the queue, then two plain reruns (noise ν), G-off′ = within max(0.5, ν), then the ten-tile runs whatever
  G-off′ says; `scripts/t10_diag.py` scores. Root causes of G3 and V2/V3 (descriptive): `results/label_curve/g3_diag.json`,
  `results/unseen25/v_diag.json`.

✅ **T10 TEN TILES SCORED 22 Nov (`ea1d4b9`, `results/label_curve/SCORECARD.md`): T1 ✅ T2 ✅ T3 ✅ T4 ⭐ ✅ T5 ✅.**
- TI 10 − 5 support tiles (seed 0): LoveDA +2.65, Potsdam +0.60, Vaihingen +0.62 (intervals > 0). Fused gain − TI10
  gain (3 support seeds): +4.66 / +1.88 / +0.89, all intervals > 0; smaller than at 5 (+6.31 / +2.32 / +1.41).
- 41–68 min per cell, peak 12.8 GB. One collapsed support fit (LoveDA d0 s2 forest 0.0001); see T10_GATE2.md note.
- End-semester report `report_end/` (5 pp, `scripts/make_report_macros.py`) updated with T10.
- History of the stop: G-chunk stopped 21 Nov 17:21, cause found, re-opened (`prereg/predict_revision_gpu2.md` A3).
- Step-1 gradient chunked vs one batch up to 12% (limit 2%); outcome check passed 3 of 3. GPU diagnostic
  (`HEO_CHUNK_DIAG`, `results/label_curve/ti_chunk_diag_*.txt`): in true fp32 (TF32 off) the split is exact (≤ 3.3e-4);
  their own bf16 step is 0.3–12% off true fp32. Gate-design fault (limit below bf16 precision). G-chunk′ ✅.
- `scripts/run_t10_ten.sh` (log `~/logs/t10_ten.log`): ten tiles, chunks of 7, budget stop 30 h (user approved).
- CPR-SAM3 audit DONE 21 Nov (`49816f6`, `results/audit_wave2/SCORECARD.md`): K0–K4 ✅ H ✅ E1 ✅ E2 ✅; FS(25) − CPR
  +4.92 / +8.04 / +1.45; price of CPR 5 / 5 / 25 tiles. OEM log line printed the wrong interval (variable reuse; JSON
  and scorecard right, +0.65 [−0.10, +1.40]); fixed.

✅ **G1 SCORED 20 Nov (`results/label_curve/SCORECARD.md`): L1 ✅ L2 ✅ L3 ✅ L4 ⛔ L5 ✅ L6 ✅; D1–D3 ✅ (ten draws).**
- In both papers 22 Nov (paper pass `55223f9` and later): Fig. 3 seven budgets, "The whole label curve", "Two halves or one
  network" (L4 failed suggestion), ten draws, supplement S12. α = 0 is NOT arm 2 exactly (fusion refits on 10,000 px/tile vs
  40,000): `results/label_curve/ALPHA0_NOTE.md`; paper corrected.
- History: G1 stopped at G-rep 19 Nov 05:18, re-opened (amendment A2, `results/label_curve/G1_GATE.md`).
- LoveDA d1 n25 fused 49.66 vs Stage C 52.48. Cause: alpha 0.25 / 0.5 tied on the calibration pixels (margin 0.01),
  the choice flipped; at Stage C's alpha the retrained networks give 52.66 (`scripts/g1_rep_diag.py`, CPU). Gate design.
- G-rep′ scores this run's fit at Stage C's recorded alpha. `scripts/run_revision_gpu_g1reopen.sh` (log appended to
  `~/logs/revision_gpu.log`) waits for T10, then G1 budgets 25 (LoveDA d1, d2), 200, 5 (~30 h); L4, L5 still open.
  The CPR runner waits for it (name matches `run_revision_gpu`).
- Paper pass owes: the scorecard's n = 25 row now uses this run's FS (alpha refitted), not Stage C's record; state
  the alpha-fit fragility at small budgets (LoveDA 25: 49.6–53.0 over alpha 0.25–1).

✅ **CPR-SAM3 AUDIT SCORED 21 Nov; in both papers 22 Nov** (equal-label Sec. V-D + S13; audit Table XI rows, OEM sentence).
Wording rule: at C CPR spends the 200 labels only on its output family ("equal labels, not equal levers"), never "both
calibrated". History: queued 16 Nov (user's go-ahead; `prereg/predict_audit_wave2.md` amendment A1, `d056063`).
- CPR-SAM3 (Chen et al., unpublished, `Libai247/CPR-SAM3` pinned `9ab2f54`; upstream `906c511` differs by one README
  line): frozen SAM 3 heads/decoder layers/rotated view as candidates, DINOv3 prototypes to choose, zero labels;
  per-dataset output family and a bank from evaluation images (its own docs).
- The 31 Oct stop was our wrapper (`cpr_cache.py` imported CPR before `setup()` put SegEarth-OV3 on the path); fixed,
  `--check-imports` passes on 4 of 4 datasets. No CPR output existed before A1.
- `scripts/run_cpr_audit.sh` (log `~/logs/cpr_audit.log`) waits for the revision queue AND the T10 re-open, then a
  10-tile smoke test; **> 24 GPU-hours or too little disk prints ASK_USER and stops.** Then K0–K4/H (primary
  Vaihingen, Potsdam, LoveDA), OEM rung A only (no full-score OEM cache), and arm E: E1 ⭐ FS(25) − CPR-pub > 0 with
  interval > 0 on ≥ 2 of 3, E2 the same at 5 tiles, E3 the price of CPR in labelled tiles.

**REVISION GPU PART V (classes never labelled at 25 tiles) SCORED 15 Nov (`e90ab84`, `results/unseen25/SCORECARD.md`):
V1 ✅ V2 ⛔ V3 ⛔ V4 ⛔ V5 ✅ V6 ✅.**
- Third unit, neutral − reference: unlabelled kept on 4 of 5 (UAVid −8.21); labelled lose on UAVid −12.26, DLRSD −3.70.
- Near-synonym unit: the partner collapses only on UAVid (tree −35.72); gains on LoveDA +13.57, Potsdam, Vaihingen.
- Gated rule (pre-registered second rule): partner and held ≥ −1.0 on 4 of 5 (LoveDA held −1.19); land-cover above
  the reference 5 of 5 (syn) and 3 of 5 (third; UAVid, DLRSD intervals contain 0).
- Descriptive (`scripts/v_diag.py`, `results/unseen25/v_diag.json`): DLRSD partner `mobile home` IoU 0 under the
  reference (V4/V5 empty there); α = 0 in 3 of 30 unit-dataset-draws.
- Paper: Sec. V paragraph "At 25 tiles, with a second rule", recommendation (gated rule), limitation, failed
  predictions, conclusion; supplement Table S7. Main now references supplement labels through `xr-hyper`.

⛔ **REVISION GPU PART G3 (LoveDA regions) SCORED 15 Nov (`d9291f7`, `results/label_curve/SCORECARD.md`): X1 ⛔ X2 ⛔ X3 ✅.**
- Labels (pool 200, subset 25) from one connected region of the reassembled layout, evaluation on the others.
- Gains over zero labels at 25: tuned −1.61, network alone −20.32, fused −3.41; fused − tuned −1.80 [−2.72, −0.85]
  (200: −1.09 [−2.56, +0.20]). Nothing beats zero labels.
- Descriptive (`scripts/region_domain.py`, `results/label_curve/region_domain.json`): regions are all-rural (2) or
  all-urban (1); 52–74% of evaluation tiles are the other domain, but on same-domain tiles fused − tuned is still
  −1.01 (25) / +0.05 (200). The network learns the labelled region's look.
- Paper (branch applied, `54c11d0`): abstract, intro bullet, Sec. V-C "Labels from one region of LoveDA",
  recommendation "label tiles of the area to be mapped", limitation, failed predictions, conclusion.

✅ **FUSION EXTENSION PART K SCORED 14 Nov (`12b850e`, `results/fusion_ext/SCORECARD.md`): K1 ✅ K2 ✅ K3 ✅ K4 ✅ K5 ✅.**
- 25 tiles, SegEarth-OV (CLIP) scores, Stage C's networks retrained (G-rep within 0.93; G-clip within 0.25%).
- Fused − tuned on CLIP: LoveDA +10.43, Potsdam +14.73, Vaihingen +28.17, UAVid +20.38, DLRSD +4.46 (intervals > 0).
- **Reading:** on CLIP the fused model ≈ the network alone (+0.44 / +1.10 / −0.75 / −0.85; DLRSD −8.09: one α cannot
  pick "network alone"). Fused SAM 3 − fused CLIP +3.49 to +6.21 on 4 of 5, LoveDA −1.19 [−2.16, −0.15].
- Paper: Sec. V-C "Another foundation model", supplement S9 (Table S9); example maps by rule in S10
  (`scripts/make_qual_fig.py`; LoveDA draw 0 has α = 0, so its fused map has no network term).
- Revision GPU queue (`scripts/run_revision_gpu.sh`, parts G3 V T10 G2 D G1, ~145 h) launches after the lever fits.

**FUSION EXTENSION PART U SCORED 14 Nov (`f2e86bb`): U1 ✅ U2 ✅ U3 ✅ U4 ✅ (4-of-5 rule).** Neutral rule keeps unlabelled
classes on 4 of 5; UAVid fails (−9.39): `tree` labelled, `vegetation` not; 89% of tree pixels go to vegetation, tree
56.4 → 1.6 (`scripts/u_diag.py`, `results/fusion_ext/u_diag.json`, descriptive). DLRSD same, smaller (trees → field).
Part K (CLIP pipeline) running. Revision GPU runs pre-registered (`prereg/predict_revision_gpu.md`, ~84 h, need the
user's go-ahead): budgets 10/15/50/100, full-pool network, LoveDA regions, textual-inversion support draws.

⚠️ **CROSS-TILE ATTENTION SCORED 7 Nov (`df22578`, `results/xtile/SCORECARD.md`): K1 ✅ K2 ✅ K3 ⛔ K4 ✅ K5 ⛔ K6 ✅.**
- All gates pass: arm a equals the record on all three datasets, G-dup ≥ 0.9986.
- k − a, real-class: LoveDA +1.15 [+0.45, +1.84] (full +0.68, CI touches 0); Potsdam +1.52; Vaihingen +1.29.
- It stays far below the window where the window helps (k − c: Potsdam −3.53, Vaihingen −2.22). On LoveDA it avoids
  the window's full-mIoU loss (k − c full +2.94).
- **Reading (the generated branch sentence overstates it):**
  - **K3 ⛔ on 0 of 3:** another image's tiles (ke) do as well as the true neighbours. Nothing shows that
    location-specific context carries the gain.
  - **K2 passes by its 2-of-3 rule only.** On LoveDA, flat neighbours do as well: k − kf −0.26, kf − a +1.41, and
    kf has the best full mIoU. The LoveDA gain is extra keys, not content.
  - On LoveDA, ke raises real-class mIoU +2.09 but full only +0.10: the catch-all falls 47.5 → 35.7 and water rises
    +10 (spillover). k shows the same trade, smaller (catch-all −2.1).
  - k12 ≤ k everywhere: RoPE range is not the limit.
- Cost: Potsdam 0.58 → 0.64 s/tile (+10%), plus 0.27 s per neighbour encode; peak 8.8 GB. LoveDA 0.88 → 0.94 s.
- **Consequence:** this is an empirical observation (extra real-image keys in the global blocks give about +1.2 to
  +1.5, training-free), not a context method. The mechanism is prior art (GLA-CLIP, OV-Stitcher).
- Stage 2 (a learned context adapter) is not justified: its premise, that the right neighbourhood carries the gain,
  is what K3 failed to show.
- Any follow-up needs its own pre-registration: do generic extra keys explain the gain (constant tokens, random real
  tiles, shuffled tokens)?

⛔ **STAGE 0 SCORED 7 Nov (`b839ae1`, `results/stage0/SCORECARD.md`): S1 ⛔ C1 ⛔ C2 ⛔ S2 ⛔ Z ⛔. Stage 1 on score maps is
CLOSED.**
- Gates: our A equals the recorded A on all 15 draws.
- **C1 ⛔:** even an in-domain probe, thresholded with peeking, adds +0.51 / +1.03 / −0.13 / +1.92 / +0.05 over the
  peeking per-class τ (LoveDA / Potsdam / Vaihingen / UAVid / DLRSD). That is 2 of 5 at ≥ 1.0.
  - Perfect abstention (W) would reach 54–85 real-class (LoveDA 72.3 vs 49.2; DLRSD 53.8 vs 41.0), so the room exists in principle.
  - The score-map features cannot find it.
- C2 ⛔: leave one dataset out loses on LoveDA (−2.18) and DLRSD (−3.22).
- Z ⛔: median −0.17 vs +0.55 needed.
- S2 ⛔ (2 of 5 at ΔAUC ≥ 0.03). It moves single classes both ways, e.g. UAVid vegetation 0.62 → 0.86, DLRSD court
  0.98 → 0.71.
- **S1 ⛔:** the concept curve is closer than the pooled one (0.156 vs 0.198; shuffle p 0.005), so the class name
  carries some signal. It misses ≤ 0.10 and the 0.75 ratio.
  - For SegEarth-OV3 alone, the identity curve is best (0.125).
  - Thresholds from concept curves: median gain +0.60 vs labelled +3.20 on 48 cells.
- **Consequence:**
  - the decision-and-context head is closed on both stages as proposed;
  - label-free calibration stays closed, now also for per-pixel probes and class-name transfer;
  - a revival needs image features and its own pre-registered ceiling (W is the absolute bound).

⛔ **IDEA 1 SCORED 6 Nov (`5f4ce36`, `results/amortcal/SCORECARD.md`): P1 ⛔ P2 ⛔ P3 ⛔ P4 ⛔ P5 ✅. CLOSED.**
- Setup: learned zero-target-label calibration. kNN maps a class's unlabelled score histogram to its
  local-precision curve, trained leave one dataset out.
- Data: 49 cells (11 absent); gate VA exact on all 147 draws.
- Held-out curve error 0.18–0.22 on all 5 datasets (bar 0.05). The identity null is as good (0.18–0.24), so the
  learned model does not beat it reliably (P3 3 of 5).
- Gains: published-τ gain is positive on 41 of 49 cells but small (median +0.64 vs the bar of +1.60, half of
  lever 1's median). Only 1 cell loses more than 1.0 (P5 ✅). Across backbones, 3 of 7 SAM 3 cells gain
  (Potsdam SegEarth-OV3 −3.30).
- Descriptive: the true curve under the pre-registered approximations (20 bins, K = N(0)) reaches only ~70–85% of
  lever 1 (oracle-curve column). The curve is the failure, not the threshold rule.
- **Reading:** unlabelled score histograms do not determine a class's precision curve across datasets. This adds a
  learned estimator to the four hand-made ones of the threshold law; label-free calibration stays closed.
- Do not try a second model, feature set or k (pre-registered).
- Not affected: TMPA/UGDMoE are now prior-art questions only for any future zero-label calibration claim.

⛔ **POINT BUDGET SCORED 11 Nov (branch `fable/research`, `f6bdd94`, `results/pointbudget/SCORECARD.md`): P1 ⛔ P1b ✅
P2 ✅ P3 ✅ P4 ✅ P5 ✅ P6 ✅. Direction B is CLOSED as a method (no B1).**
- Setup: CPU only, SegEarth-OV3 recorded caches, three fair-eval draws; labelled points sampled from the 200
  calibration tiles replace the dense fit of τ (rung B) and scale + τ (rung C). 10 repetitions per draw.
- Gates exact on all 15 draws: the dense fit reproduces the recorded τ and scale, and A, B, C equal the record.
- **P1 ⛔ (1 of 5):** 1000 stratified points reach 50% / 92% / 78% / 84% / 81% of the dense rung-C land-cover gain
  (LoveDA / Potsdam / Vaihingen / UAVid / DLRSD); the bar was 90%. Dense − points: +0.49 to +1.25, every scene
  interval above 0.
- P1b ✅: 90% is reached at 1000 (Potsdam), 3000 (DLRSD) and 10,000 points (LoveDA, Vaihingen, UAVid).
- P2 ✅ (4 of 5): 1000 points vs 25 dense tiles: LoveDA +1.60, Potsdam +0.52, Vaihingen +0.13, DLRSD +4.56;
  UAVid −1.08. On LoveDA and DLRSD this is mostly because 25 dense tiles are bad (rung C − A: −0.49, +0.16).
- P3 ✅ (4 of 5): stratifying by predicted class beats uniform at 1000 points (+0.70 to +1.43), not on LoveDA (−0.35);
  the difference is gone by 10,000 points.
- P4 ✅ (4 of 5; predicted to fail): at 1000 points, 200 tiles × 5 points beat 25 tiles × 40 by +0.93 to +3.82
  (UAVid +0.13 n.s.). Spreading labels over tiles matters more than their count.
- P5 ✅ (4 of 5): the worst 1000-point fit stays above the published setting, except LoveDA (−0.30).
- **P6 passes by its rule, but the generated branch sentence overstates it.** The exact K helps on LoveDA (85% vs
  43%) and UAVid (99% vs 83%); on Potsdam it is worse than K = N(0) (60% vs 107%).
- **Reading:** the calibration fit needs about 3000–10,000 labelled points spread over many tiles, not 1000.
  Points are a usable label unit (one paragraph in the audit paper, no method claim). Small budgets are unsafe:
  100 points lose on 3 of 5.
- Limits: points are simulated from dense masks; no annotation-time claim; one pipeline; UAVid's three draws are
  one calibration set (separate calibration cache), so its mean is one draw.

**SPECIALIST ROOM SCORED 11 Nov (branch `fable/research`, `75c0732`, `results/specialist/SCORECARD.md`): O1 ✅ O2 ⛔
O3 ⛔ O4 ✅. A ceiling only: no specialist model was run.**
- Setup: CPU, recorded caches, three draws. One class is decided by a specialist *simulated from the ground truth*
  (IoU q on our tiles; misses plus an equal number of uniformly placed false positives); SAM 3 decides the rest with
  that class removed from its argmax. Base C = the record's scale + thresholds. Gates exact on all 15 draws.
- **O1 ✅ (4 of 5), mostly arithmetic** (specialist IoU − SAM 3 IoU, over the number of classes). At q = 0.80 over C,
  land-cover: LoveDA `forest` +7.27, Potsdam `tree` +7.35, UAVid `road` +3.05, DLRSD `water` +3.81; Vaihingen best
  is `tree` +1.72 (fails).
- O2 ⛔: on LoveDA `forest` (+7.27) has more room than `agricultural` (+6.14); the assessment said fields.
- O3 ⛔ (predicted to hold): building passes "below +1.0" on 3 of 5, road on 2 of 4. LoveDA road +4.38 and building
  +2.53, UAVid road +3.05: "little room for building and road specialists" is wrong on LoveDA and UAVid.
- O4 ✅ (18 of 18): a perfect specialist never lowers the other classes. An imperfect one does: at q = 0.80 the other
  classes lose on Potsdam road (−1.77), Vaihingen building (−2.33), UAVid building (−2.55).
- **Specialist IoU needed for +2.0 over C** (on our tiles, our label definition): LoveDA forest 0.53, road 0.67,
  agricultural 0.67, water 0.76, building 0.78; Potsdam tree 0.65, road 0.87, building 0.93; Vaihingen tree 0.81,
  road 0.84, building 0.96; UAVid road 0.76, tree 0.84, building not reachable; DLRSD field 0.57, water 0.59.
  A specialist below SAM 3's own IoU for the class loses (break-even sits just above it).
- Classes with the most room have no obvious specialist: LoveDA `barren`, UAVid `human`, DLRSD `chaparral`,
  `mobile home`.
- Scorecard labelling: "IoU needed 0.50" means ≤ 0.50 (the grid's lower end).
- Branch: A1 may be pre-registered (public specialists as released, on our tiles, GPU after Stage C, separate
  environments). Open risks, untested: whether a released model reaches these IoUs under *our* label definitions,
  and results 1–4 of the pre-registration's §3.

⛔ **TREE SPECIALIST SCORED 11 Nov (branch `fable/research`, `results/specialist_tree/SCORECARD.md`): T1 ⛔ T2 ⛔ T3 ⛔
T4 ⛔ T5 ⛔ T6 ⛔. Direction A (integrating released specialists) is CLOSED for the only specialist with room.**
- Setup: `restor/tcd-segformer-mit-b5` (OAM-TCD, arXiv 2407.11743, main text read) as released, on the draw-0
  evaluation tiles of five datasets; composed with SegEarth-OV3 by A0's rule. R = resampled to 10 cm/px (primary),
  N = native pixels. Z = threshold 0.5, nothing fitted; H = hindsight threshold. Gates exact (A, C; ground truth as
  specialist equals A0). The first run stopped at G-grid (one UAVid frame is wider); fixed before any scoring.
- **T1 ⛔ (1 of 5):** hindsight ceiling over base C, land-cover: LoveDA −0.15, Potsdam +2.83 [+1.36, +3.91],
  Vaihingen −2.12, UAVid −3.41, DLRSD −0.02.
- **T3 ⛔ (1 of 5), the published premise (Das and Saha):** specialist tree IoU vs SAM 3's at C: LoveDA 36.4 vs 36.5,
  Potsdam 62.8 vs 57.6, Vaihingen 56.1 vs 74.1, UAVid 67.1 vs 74.1, DLRSD 66.1 vs 68.4. Out of its training domain a
  released specialist beats calibrated SAM 3 on one dataset of five.
- **T6 ⛔:** deferring by class name with zero labels loses −4.55 on Vaihingen (infrared bands; tree 74.1 → 56.1) and
  −3.45 on UAVid (`vegetation` 63.0 → 49.3: the specialist paints low vegetation as tree).
- T2 ⛔: zero-label gain over C only on Potsdam (+1.71 [+0.26, +2.82]).
- T4 ⛔ (predicted to hold): resampling to 10 cm/px gives −3.4 / +2.7 / +3.1 IoU points (Potsdam / LoveDA / DLRSD);
  on Potsdam native pixels are better.
- T5 ⛔ (3 of 5 within 1.0): A0's uniform-error model is close on Potsdam, UAVid, DLRSD and too pessimistic on
  LoveDA and Vaihingen.
- **Descriptive, not a prediction:** against the *published* setting A on Potsdam the zero-label composition gives
  +7.21 [+5.45, +8.75] land-cover (full +5.92); the fitted scale already recovers most of that (tree 37.0 → 57.6).
- Cost: 0.02–0.40 s/tile native; LoveDA at 10 cm/px 3.48 s/tile (9 passes); peak 0.8–2.2 GB.
- **Reading:** "route a known class to its specialist" is not safe against a strong open-vocabulary model. This is a
  measured negative for the audit paper (one paragraph), not a method. One specialist, one class, one draw.

⛔ **STAGE C SCORED 11 Nov (branch `claude/sam3-eccv2026`, `1511db7`, `results/promptc/SCORECARD.md` there): C1 ⛔ C2 ⛔
C3 ⛔ C4 ✅. Learned prompts are CLOSED as a method (pre-registered branch); they stay in the audit.**
- C1 ⛔ (1 of 5), 25 tiles, L_B − SS: LoveDA −5.11, Potsdam −2.05, DLRSD −3.64 (all intervals below 0); UAVid +2.75;
  Vaihingen +1.33 (interval touches 0). A SegFormer-B2 student trained on the same 25 tiles matches or beats prompts.
- C2 ⛔ (2 of 5), 25 tiles, LFS − FS: Potsdam +0.79, Vaihingen +0.73; LoveDA −1.78. C3 ⛔ (2 of 5) at 200 tiles.
- C4 ✅ (4 of 5): at 200 tiles the student alone beats prompts (LoveDA +10.96, DLRSD +18.29).
- **Read from its tables, not a prediction:** published SAM 3 fused with the cross-fitted student beats both levers
  at 25 tiles on 5 of 5 (FS − P_C: +5.53 / +5.42 / +4.46 / +1.96 / +3.36, intervals above 0), and is never clearly
  below at 5 tiles (−0.10 / +0.76 / +1.97 / −0.21 / +0.49). At 200: +12.09 / +8.59 / +7.36 / +4.17 / +25.47.
- The fusion fit still cannot choose "student alone" when that is better: DLRSD 200, SS 72.21 vs FS 69.38.
- The earlier "student loses badly at 25 tiles (LoveDA −21.28)" was a ResNet-18; SegFormer-B2 at 25 tiles is 53.28
  against P_C 46.93 on LoveDA.

⛔ **ZERO TARGET LABELS SCORED 11 Nov (branch `fable/research`, `results/zero_label/SCORECARD.md`): Z1 ⛔ Z2 ✅ Z3 ✅
Z4 ⛔ Z5 ⛔ Z6 ✅ Z7 ✅. No zero-label claim; the pipeline's claims start at 25 labelled tiles.**
- Setup: published SegEarth-OV3 pseudo-labels every unlabelled tile; SegFormer-B2 students (Stage C's recipe; T =
  all tiles of the evaluated split, 2 seeds; I = only tiles not evaluated); fused rule argmax of log s + log p
  (alpha 1, nothing fitted), published threshold. Draw-0 evaluation tiles. Gates exact on 5 of 5.
- **Z1 ⛔ (1 of 5; bar +1.0 with interval above 0):** fused − published, land-cover: LoveDA +0.98 [+0.63, +1.35],
  Potsdam +0.99 [+0.73, +1.33], Vaihingen +0.80 [+0.57, +1.08], UAVid −0.31 [−0.65, +0.11], DLRSD +1.02
  [+0.62, +1.44]. Two datasets miss the bar by 0.01–0.02; it is still a failed kill line.
- **What is true:** a small, consistent zero-label gain on 4 of 5 (intervals above 0), about +0.8 to +1.0, also in
  full mIoU (Z2 ✅: +0.87 / +0.79 / +0.62 / −0.33 / +1.02) and without seeing the evaluated images (Z3 ✅, 4 of 5).
- **Z5 ⛔ (0 of 5):** it is far below 200 labelled calibration tiles: −1.25 / −4.94 / −1.30 / −7.98 / −4.95.
- Z4 ⛔ (3 of 5): on Potsdam and Vaihingen the student alone is as good as the fused rule.
- Z6 ✅: alpha 1 is within 0.23 of the hindsight-best alpha everywhere. Z7 ✅: seeds agree in sign.
- The student inherits the teacher's errors: Potsdam `tree` 37.0 → 36.3 (the class the scale fixes with labels).
  Pseudo-label accuracy 63–88%; LoveDA coverage 59.9%.
- Cost: 3–20 min per student, peak 7.1 GB, 0.02–0.20 s per tile per student.
- Pre-registered: no second teacher, student or alpha is tried on these tiles.
- **Reading:** propagation without a specification adds about one point. The information that 200 tiles carry is
  not recoverable from the unlabelled images; this is the same finding as label-free calibration, by another route.

**CONFLICT RULES SCORED 12 Nov (branch `fable/research`, `results/conflict/SCORECARD.md`): F1 ⛔ F2 ✅ F3 ✅ F4 ✅ F5 ⛔.
The guide's question (11 Nov): SAM 3 with NO labelled tile and a specialist disagree; who wins, with no labels?**
- Setup: CPU, the tree-cover maps of A1 against *published* SegEarth-OV3 (base A). Five zero-label rules. Gates exact
  (A; override reproduces A1 on 5 of 5).
- **F1 ⛔ by its bar** (≥ +2.0 with interval above 0 on ≥ 2 datasets): add-only and quantile reach it on Potsdam only;
  UAVid is +3.36 [−0.25, +6.46] (7 scenes).
- **What the tables show (descriptive; the rule was not fixed in advance as primary):** land-cover gain over A,
  LoveDA / Potsdam / Vaihingen / UAVid / DLRSD:
  - override (A1): +0.34 / +7.21 / **−3.52** / +2.26 / +0.15;
  - add-only (specialist may add tree, never remove SAM 3's tree): +0.42 / +8.44 / −0.04 / +3.36 / +0.48;
  - quantile arbitration: +0.44 / +7.98 / +0.46 / +3.13 / +0.46 (intervals above 0 on 4 of 5);
  - fill (only catch-all pixels): +0.02 to +0.22, safe and nearly useless; veto-only: −0.16 to −3.52.
- **The asymmetry:** the specialist's "yes" is reliable, its "no" is not. Where SAM 3 says tree and the specialist
  says no, the truth is tree on 64–78% of pixels (Potsdam, Vaihingen, UAVid). Where the specialist says tree against
  another SAM 3 class, it is right 81% / 65% / 73% (Potsdam / UAVid / DLRSD), 47% vs 47% on Vaihingen, 36% vs 39% on
  LoveDA. Vaihingen's whole loss under override came from the veto.
- On Potsdam zero-label add-only (+8.44) exceeds what 200 labelled tiles buy (C − A +5.94, draw 0).
- F5 ⛔: the label-free agreement statistic does not predict where the specialist helps (rho −0.10).
- **Next (needs a pre-registration with add-only fixed as the primary rule):** released specialists for other
  classes (building, road, water) on untuned SAM 3; conflicts between two specialists. Until confirmed on a class
  not used here, add-only is a rule chosen on one specialist.

⛔ **SPECIALIST PANEL SCORED 12 Nov (branch `fable/research`, `results/specialist_panel/SCORECARD.md`): M1 ⛔ M2 ⛔ M3 ✅
M4 ⛔ M5 ⛔ M6 ⛔. "Specialists add, never veto" does NOT carry over to other classes and models. Closed as a method.**
- Setup: published SegEarth-OV3 (no labelled tile) plus released specialists: IGN FLAIR-INC ResNet-34 U-Net (building,
  water, field, grass, bare soil; one model, five channels), the fAIr road U-Net, and A1's tree maps. Gates exact
  (A, C, tree alone = conflict scorecard; FLAIR class order confirmed by the switched-off classes carrying ~0 mass).
  The scoring stage crashed once before any result (forked workers shared one archive); fixed, no design change.
- **M1 ⛔ (0 of 5; every dataset loses):** new classes, add-only, land-cover: LoveDA −10.55, Potsdam −6.16,
  Vaihingen −5.07, UAVid −1.71, DLRSD −5.32 (all intervals below 0).
- **M2 ⛔ (6 of 23 cells):** the specialist's "yes" is usually wrong against SAM 3 (LoveDA building 1% vs 88%,
  Potsdam road 3% vs 84%). The six cells where it is right: Potsdam, UAVid, DLRSD and LoveDA second-tree channel,
  DLRSD field (81% vs 15%) and DLRSD grass.
- M3 ✅: adding is far safer than overriding on 4 of 5. **Routing a class to its specialist (override) loses
  −22.36 / −20.11 / −27.91 / −20.01 / −2.75.** A specialist's "no" is wrong wherever SAM 3 says the class (51–94%
  of those pixels are the class on 24 of 27 cells).
- M4 ⛔, M5 ⛔: the whole panel with the tree model: Potsdam +1.88 n.s. (quantile +5.92), UAVid +1.68 n.s.; LoveDA,
  Vaihingen and DLRSD lose 4–10. M6 ⛔ (0 of 5 reach 200 labelled tiles).
- **Reading:** the specialists are simply weaker than SAM 3 on our images (specialist vs SAM 3 IoU: building 32–73
  vs 62–91; road 8–31 vs 54–76; LoveDA barren 0.6 vs 35.9). The exceptions are the cells where the specialist is
  truly better: DLRSD field 79.3 vs 13.2 (+0.91 alone, one class of 17), the tree model on Potsdam and UAVid.
  This is A0's condition again: a specialist helps only where it beats SAM 3 on that class, and nothing label-free
  tells us where that is (conflict scorecard F5).
- Pre-registered: no further rule is tried on these tiles. One land-cover model stood in for five specialists.
- Cost: FLAIR 0.01–0.62 s/tile, road ≤ 0.50 s/tile, peak 0.2–3.0 GB.

**TILE SELECTION SCORED 12 Nov (branch `fable/research`, `77ff241`, `results/tile_select/SCORECARD.md`): S1 ✅ S2 ⛔ S3 ✅
S4 ⛔ S5 ⛔ S6 ⛔ S7 ⛔. Which 25 calibration tiles are labelled matters on 3 of 5; no simple label-free rule finds them.**
- Setup: CPU, recorded SegEarth-OV3 caches, three draws; 200 random 25-tile subsets of the calibration set per draw,
  scale + thresholds fitted on each, scored exactly. Gates exact on all 15 draws (and the nested 25 tiles reproduce
  the point-budget fit). Amendment A1 before scoring: UAVid calibration scenes read from the train-cache names.
- **S1 ✅ (3 of 5), the ceiling:** the best subset chosen on half the evaluation scenes beats the average random
  subset on the other half by LoveDA +1.81, Potsdam +1.17, Vaihingen +0.82, UAVid −0.25, DLRSD +4.51. This is about
  what all 200 tiles buy over random 25 (+1.71 / +1.00 / +0.52 / +0.18 / +5.22).
- S3 ✅: a good subset is good on other scenes (split-half rank correlation 0.62–0.93; UAVid −0.01).
- Random 25 tiles are a risk: 27% of subsets on LoveDA and 38% on DLRSD end below the published setting; sd 1.15
  and 2.43 (S2 ⛔: sd ≥ 1.0 on 2 of 5 only; Potsdam 0.99).
- **S5 ⛔, S4 ⛔, S7 ⛔:** scene spread: −0.12 / +0.32 / +0.10 / +0.03; predicted-class balance: **LoveDA −4.99**,
  Potsdam +0.71, DLRSD +1.61; representative mix: Potsdam +0.98, others ≈ 0 or negative. No rule helps on 3 of 5.
- S6 ⛔: no label-free statistic of a subset predicts its score (|rank correlation| ≤ 0.17 on all five).
- Potsdam's 200 calibration tiles come from 2 scenes, so scene spread could do little there.
- **Reading:** the room is real but small against what a student buys at 25 tiles (Stage C: +2 to +5.5), and the
  simple rules do not find it. Pre-registered: no further selector on these tiles without a new pre-registration
  that names what is different (image features; the active-learning literature is unread). One paragraph in the
  paper: the risk of small random calibration sets.

⛔ **JOINT-QUERY CONSISTENCY, STAGE 1 SCORED 12 Nov (branch `fable/research`, `results/joint_fill/CEILING.md`): K1 ⛔ K2 ✅
K3 ✅. The guide's zero-label combination question (12 Nov notes) stops at its ceiling; the joint query is NOT run.**
- The guide's frame: SAM 3 per class word gives M_B, M_S, M_R; SegEarth-OV3's argmax + threshold already is the
  combination M̄_C; its gaps are the below-threshold pixels; a joint prompt (all class names) can only say "something
  is here". Tested form: fill the gaps where a selector fires. No labelled tile anywhere.
- Setup: CPU, recorded caches, draw-0 evaluation tiles, gates exact on 5 of 5.
- **K1 ⛔ (2 of 5; bar +3.0):** filling exactly the right gaps (peeking oracle) gains LoveDA +9.00, UAVid +4.19,
  Vaihingen +2.66, Potsdam +1.52, DLRSD +0.83 land-cover.
- Why: gaps are 38.9% of labelled pixels on LoveDA and 16.5% on UAVid, but only 5.7–7.8% on Potsdam, Vaihingen and
  DLRSD, and the best class is right on only 19–45% of gap pixels. Outside LoveDA and UAVid the baseline's errors
  are wrong classes, not gaps.
- K2 ✅: filling every gap loses (LoveDA −6.32, UAVid −2.80; others ≈ 0). K3 ✅ (4 of 5): a selector that finds half
  the right gaps breaks even at 22% / 48% / 54% / 25% / 40% wrongly filled gaps.
- Pre-registered: stage 2 (GPU joint prompt, fill / veto / both, matched-amount control) is not run. A revival
  restricted to LoveDA and UAVid would need a new pre-registration.
- CrossEarth (TPAMI 48(5), 2026; main text read 12 Nov, tables not extracted): a domain-generalisation model trained
  on source labels (frozen DINOv2 + adapters + Mask2Former, style injection, masked-image task), tested on unseen
  domains; closed-set, not open-vocabulary. Relevant as a source-trained baseline that could be priced like RSKT-Seg.

⛔ **JOINT QUERY ON LOVEDA AND UAVID SCORED 13 Nov (branch `fable/research`, `results/joint_query/SCORECARD.md`): Q1 ⛔ Q2 ⛔
Q3 ⛔ Q4 ⛔ Q5 ✅ Q6 ✅. A prompt of all class names does not find the gaps. The joint-query direction is CLOSED.**
- Setup: published SegEarth-OV3, no labelled tile, draw-0 evaluation tiles; the joint phrase goes through the same
  pipeline as a class word. Gates exact (A; a single word reproduces the cache, difference 0.0000). Two setup stops
  before any joint map (segmentor not registered; UAVid's `max_side=1008` not set); no design change.
- **Q1 ⛔ (0 of 2):** fill − A, land-cover: LoveDA +0.00, UAVid −0.44 [−0.92, −0.03].
- **Why:** the joint map hardly fires. LoveDA, comma phrase: above the published threshold on 0.0% of labelled
  pixels (median per-tile maximum 0.086; 50 of 1469 tiles reach 0.3 anywhere). UAVid: 29.2% of pixels, 17% of the
  right gaps against 13% of the wrong ones (needed: 50% and under 25%).
- Q2 ⛔: lowering the threshold by the same number of pixels is better than the joint map (UAVid −1.02).
- Q5 ✅: veto by the joint map destroys the result (−47.87, −41.90). Q6 ✅: the " or " wording changes nothing
  (−0.20, +0.43).
- **Reading:** SAM 3 answers one concept per query; a list of names is not read as "any of these". With the
  five-dataset ceiling (K1 ⛔) this closes the guide's zero-label combination question in the form "stay close to a
  joint query". Pre-registered: no other wording, rule or threshold on these tiles.
- Cost: one extra query, 0.48 s/tile (LoveDA), 0.75 s/tile (UAVid), peak 5.3 GB.

**STAGE D SCORED 13 Nov (branch `fable/research`, `results/heo/SCORECARD.md`): D1 ✅ D2 ⛔ D3 ✅ D4 ⛔ D5 ✅ D6 ⛔.
Textual inversion (Heo & Park, released code, unmodified) on Stage B's tiles: it beats scale + thresholds on Potsdam
and Vaihingen, and stays below the fused student at 25 tiles.**
- Setup: their code at `d542a36` in its own environment; LoveDA, Potsdam, Vaihingen; 3 draws; 5 and 25 labelled
  tiles; support at most 5 tiles per class (10 does not fit 16 GB); gains compared over each pipeline's own base.
  Their zero-shot scorer equals the record within 0.04 on all 9 draws.
- **Amendment A1 (before any score):** the scorer first stopped at G-rec because Stage B/C scored 300 evaluation
  tiles per draw and Stage D all of them. Predictions are on those 300 tiles; all tiles are a second table
  (same signs).
- **D1 ✅ (3 of 3), 25 tiles:** (FS − P_A) − (H_A − Z_A) = LoveDA +6.31, Potsdam +2.32, Vaihingen +1.41.
- **D2 ⛔ (1 of 3):** scale + thresholds are behind textual inversion on Potsdam (−3.09 [−4.52, −1.72]) and
  Vaihingen (−3.04 [−3.92, −2.08]); LoveDA +0.78 n.s. Textual inversion over zero-shot at 25 tiles: LoveDA −1.58,
  Potsdam +8.24, Vaihingen +4.97 (Potsdam tree 38.2 → 67.7).
- D3 ✅: LoveDA with 5 tiles, −5.53 [−7.01, −4.11] (their paper: 42.9 vs 47.4). On LoveDA it is below zero-shot at
  25 tiles too.
- D5 ✅ (2 of 3): at 5 tiles it beats scale + thresholds on Potsdam (+3.19) and Vaihingen (+2.40), loses on LoveDA
  (−2.44). **Read from the table, not a prediction:** at 5 tiles it is also above the fused student on Potsdam
  (+7.20 vs +4.77) and Vaihingen (+3.30 vs +2.87).
- D4 ⛔: refitting thresholds on the same 25 tiles adds only on Vaihingen (+0.80); Potsdam −0.84.
- D6 ⛔ (0 of 3): input tokens against our output-side prompts, (H_B − Z_A) − (L_B − P_A): LoveDA −2.07, Potsdam
  +3.77, Vaihingen +1.90. Their method is the better prompt learner on 2 of 3.
- **Reading (pre-registered branch):** textual inversion is the strongest label-only use of a frozen SAM 3 here,
  not an absorbed step; the fused student is still the best use of 25 tiles on 3 of 3. "A published step is worth a
  handful of calibration tiles" does not hold for this one on Potsdam and Vaihingen.
- Limits: 5 support tiles per class, not their 10; one trainer seed per cell; three datasets; Stage B/C arms enter
  as recorded means (no paired interval for D1, D6).
- Cost: 16–33 min training per cell, 0.61–0.72 s/tile, peak 9.0–11.3 GB.

⛔ **IMAGE-AWARE COMBINER SCORED 13 Nov (branch `fable/research`, `a7170b6`, `results/combiner/SCORECARD.md`): H0 ✅
X1 ⛔ X2 ⛔ X3 ⛔ X4 ⛔ X5 ⛔ X6 ⛔ X7 ⛔ X8 ⛔ X9 ⛔. A combiner trained on other labelled datasets makes published SAM 3
worse on every dataset. Target-label-free combination is CLOSED in both readings (fixed rule; source-trained).**
- Setup: SegFormer-B2, 5 input channels (image, SAM 3's score of the queried class, best other score), class-agnostic,
  output = network + a · logit(score) + b; X trained on the four other datasets (2 seeds), N the same without the
  image, W on the target's own 200 calibration tiles. Decision: argmax, below 0.5 to the catch-all. Draw-0
  evaluation tiles. Gates exact (A and C equal the record for all 20 models).
- **H0 ✅ (3 of 5), in-domain bound, W − A land-cover:** LoveDA −1.57, Potsdam +9.17, Vaihingen +5.77, UAVid +8.88,
  DLRSD +1.56. Against scale + thresholds on the same 200 tiles (W − C): −3.80 / +3.23 / +3.67 / +1.21 n.s. / −4.41.
- **X1 ⛔ (0 of 5), X − A land-cover:** LoveDA −5.72 [−6.91, −4.35], Potsdam −2.13 [−2.67, −1.58], Vaihingen −4.08
  [−4.84, −3.35], UAVid −0.27 [−3.85, +3.79], DLRSD −1.56 [−2.22, −0.88]. Full mIoU: −7.86 / −2.80 / −3.98 / −2.95 /
  −1.56. The matched pair did not help: Potsdam and Vaihingen both lose.
- X5 ⛔: none of the in-domain gain transfers (X − W: −4.15 / −11.31 / −9.85 / −9.15 / −3.11).
- X6 ⛔ (1 of 5): below zero-label self-training everywhere but UAVid. X7 ⛔: 6 to 8 below 200 calibration tiles.
- **X4 ⛔ (1 of 5; predicted to hold):** the image helps only on LoveDA (+5.00); on Potsdam, Vaihingen and DLRSD the
  network without the image is better (−2.55 / −1.13 / −1.77), and it is near the published setting there (N − A:
  +0.41 / −2.95 / +0.21). Source-trained image features hurt on the new dataset.
- X8 ⛔ (predicted to hold): the seeds differ in sign on UAVid (+0.01 / −0.54) and by up to 2.9 (Potsdam).
- X9 ⛔: the output is miscalibrated on the target; the hindsight-best threshold is 0.2 to 0.6 and even with it the
  gain is LoveDA −5.03, Potsdam +0.39, Vaihingen −0.47, UAVid +1.28, DLRSD −0.67. Calibration does not travel, again.
- Classes hit hardest: LoveDA background 45.8 → 25.1, barren 35.9 → 18.6; Vaihingen grass 52.1 → 33.4; DLRSD sea
  41.0 → 27.0.
- Cost: 25–32 min per model, peak 7.1 GB, 0.17–1.01 s/tile for all class queries.
- Pre-registered: no second architecture, input, loss, recipe or threshold on these tiles. One pipeline; one seed
  for N and W.
- **Reading:** what a network learns about correcting SAM 3 on four datasets does not carry to a fifth; the same
  finding as Stage 0 C2, the cross-dataset student and RSKT-Seg, now with a class-agnostic dense network. It predicts
  that adapting SAM 3 itself on source datasets would fail the same way (untested).
- Papers on SAM 3's limits read 13 Nov: `docs/SAM3_GAPS.md`.

**RSKT-SEG PRICED 12 Nov (branch `claude/sam3-eccv2026`, `results/rskt/SCORECARD.md` there): T1 ✅ T2 ✅ T3 ⛔ T4 ✅.**
- G-env: RSKT-Seg (released DLRSD ViT-L weights) scores 33.68 on its own LoveDA test set (README 31.43). Three
  setup stops before any score (label values, a missing cache metadata file, a full disk); no design change.
- T1: SAM 3 A − RSKT-Seg A, land-cover: LoveDA +12.80, Potsdam +20.57, Vaihingen +25.16, UAVid +28.64.
- T2: unseen classes, 9 cells, mean +20.34, positive on 8. T3 ⛔: the lead is not smaller on seen classes (+22.63).
- T4: at equal calibration +13.98 / +20.89 / +23.40 / +35.28; RSKT-Seg → SAM 3 is > 200 tiles everywhere.
- RSKT-Seg wins two class cells at A: LoveDA `agricultural` (49.83 vs 47.65), Potsdam `tree` (43.68 vs 37.20).
- One trained model, one set of weights.

**Done (kept for reference): pricing a trained open-vocabulary segmenter, RSKT-Seg (AAAI 2026).**
- Pre-registration `prereg/predict_rskt_price.md`; setup `scripts/setup_rsktseg.sh` (its own env `rsktseg`, Python 3.8;
  never segov3); runner `scripts/run_rskt_price.sh`; results `results/rskt/SCORECARD.md`.
- RSKT-Seg uses the released DLRSD ViT-L weights on the SAM 3 records' tiles (LoveDA, Potsdam, Vaihingen, UAVid; DLRSD
  excluded because it is the training set). It gets the same draws, both prices via `label_value.py --steps`, and
  seen/unseen classes by the strict concept map.
- T1 ⭐ SAM 3 A beats RSKT-Seg A on ≥ 3 of 4; T2 ⭐ also on unseen classes.

✅ **STAGE A SCORED 7 Nov (`6b0d945`, `results/prompt/SCORECARD.md`): A1 ✅ A2 ✅. Learned concept prompts on frozen SAM 3
have room, and with the same 200 tiles they beat both levers.**
- Gates exact on all 5 datasets: the cache path reproduces the record's A, B and C exactly; G-init 1.00000 / 0.0000;
  G-surr 0.985–1.000.
- A1 (hindsight, L_O − P_O, land-cover): LoveDA +4.66, Potsdam +10.79, Vaihingen +4.47, UAVid +9.54, DLRSD +16.26.
- A2, learned prompts + τ vs published + τ: +0.66 / +8.68 / +3.40 / +8.83 / +13.89. Vs published + τ + scale:
  +0.19 / +3.17 / +3.45 / +2.18 / +9.76.
- Split-half (trained on PEEK, scored on other tiles): +0.78 / +6.74 / +3.75 / — / +13.10.
- **Caveats:**
  - one draw (seed 0), 300 evaluation tiles, no intervals;
  - LoveDA, the primary benchmark, gains almost nothing at 200 tiles (+0.19 over the levers);
  - it is a few-label method (about 8k parameters per query word);
  - at 200 tiles a supervised SegFormer-B2 student is still stronger (STUDENT_RESULTS.md, land-cover vs C: LoveDA
    +10.78, Potsdam +7.12, Vaihingen +5.94, on other evaluation tiles), but the student loses badly at 25 tiles
    (LoveDA −21.28).
- Branch: Stage B under its own pre-registration (label curve 5/25/50/100/200 over 3 draws with scene intervals,
  unseen classes, cross-domain arm, student at equal labels, prompts + student fusion, cost).
- Cost: 0.9–2.1 s per training step, 4.6–4.9 GB peak; scoring is the published pipeline (0.6–1.2 s/tile).

✅ **STAGE B SCORED 9 Nov (`822da2c`, `results/promptb/SCORECARD.md`): B1 ✅ B2 ✅ B3 ✅ B4 ✅ X ⛔ (X expected).**
- Gates exact: G-lev 15 of 15 draws; G-init 1.00000 / 0.0000 on all 5 datasets; draw-0 P_B/P_C at 200 equal Stage A's.
  Draw-0 L_B(200) is within 0.5 of Stage A's (same budget, other tile order): training randomness ~±0.5, not in the
  intervals.
- **B1 passes by the narrowest margin (3 of 5).** n = 25, L_B − P_C (land-cover, mean of 3 draws, scene CI):
  - pass: LoveDA +1.25 [+0.17, +2.33], Vaihingen +1.94 [+1.46, +2.41], DLRSD +1.47 [+0.20, +2.79];
  - fail: UAVid +0.51 (CI spans 0); Potsdam −1.51 [−2.28, −0.67], significantly worse (tree −9.14).
- B2 4 of 5 (LoveDA −0.13). B4 3 of 5: Potsdam +2.46, Vaihingen +3.03, DLRSD +10.00; LoveDA +0.46 and UAVid +2.26
  have CIs spanning 0.
- B3 5 of 5, unseen classes L − P: LoveDA +1.31, Potsdam −0.01, Vaihingen −0.44 (bar −0.5), UAVid +3.46, DLRSD +4.00.
- X ⛔: Potsdam→Vaihingen −1.03 [−2.02, −0.11]; Vaihingen→Potsdam +2.37 [+1.79, +2.97].
- **Reading (the generated branch sentence overstates it):**
  - LoveDA's B1 pass is isolated. n = 50 −0.53, n = 100 +0.50 n.s., n = 200 +0.46 n.s.
  - At 25 tiles the levers are below the base on LoveDA (P_B − P_A −0.38), so L_B − P_A is only +0.45 there.
  - Potsdam: the scale beats prompts at 5–25 tiles; prompts lead from 50 (+0.81, +1.34, +2.46).
  - Consistent wins:
    - Vaihingen at every budget (+1.94 to +3.08);
    - DLRSD, rising to +10.00;
    - LoveDA water loses at every budget (n = 200 −6.19), as in Stage A.
  - **Descriptive, post hoc:** with 5 tiles, refitting τ hurts (P_B − P_A: LoveDA −2.33, Potsdam −1.42, DLRSD −5.83).
    Learned prompts at the published τ (L_A − P_A) give Potsdam +4.68, Vaihingen +3.43, UAVid +8.02, DLRSD +0.78,
    LoveDA −0.68.
  - **Unseen classes are mostly an argmax-competition effect.** The unseen classes that were stealing pixels lose
    about 1 IoU each: LoveDA road −1.07, Potsdam building −0.92, Vaihingen car −0.89, UAVid road −1.00, DLRSD bare
    soil −0.89. Unseen classes that were being starved gain (UAVid vegetation +7.91, DLRSD ship +13.48), because the
    improved seen classes stop taking their pixels. DLRSD seen `dock` −14.18 in that unit.
  - X: one direction gains with zero target labels, the other loses, so there is no transfer rule (as with words).
- Cost: 0.91–2.00 s per training step, 0.62–1.22 s per tile scored, peak 4.6–5.1 GB.
- Scenes: Potsdam 12, Vaihingen 17 and UAVid 7, so their intervals are wide.
- Branch: Stage C, under its own pre-registration (student and student fusion at equal labels, on the same tiles).
  - Warning from `STUDENT_RESULTS.md` (other tiles, ResNet-18, vs C at 25 tiles): student fusion gives Potsdam
    +6.25, Vaihingen +2.89 and LoveDA +0.00, against prompts' −1.51 / +1.94 / +1.25.
  - Stage C may therefore favour fusion over prompts. A prior-art search (SAM 3 prompt tuning) is owed before any
    contribution sentence.

**Queued (GPU, H0 ~4–5 h, then ~30–35 h): Stage C, `prereg/predict_prompt_stagec.md`.**
- Script `scripts/prompt_stagec.py` (it reuses Stage B and `student_distill.py`); runner `scripts/run_prompt_stagec.sh`;
  results in `results/promptc/`.
- Design: SegFormer-B2 students (the recorded recipe) on Stage B's exact tiles, n = 5 / 25 / 200, three draws.
- Arms:
  - SS: a student on all n tiles, alone;
  - FS / LFS: published / learned SAM 3 scores fused with cross-fitted students (`student_distill`'s rule, α
    refitted).
- Gates: G-B (P_A, P_C exact vs Stage B), G-L (L_B within 0.05), G-sub, G-pix, G-gt.
- H0 first (draw 0, n = 25, α with hindsight): LFS − FS ≥ +0.5 on ≥ 3 of 5, else the run stops.
- Predictions:
  - C1 ⭐ L_B − SS > 0 at 25 (interval > 0, ≥ 3 of 5);
  - C2 ⭐ LFS − FS > 0 at 25;
  - C3 the same at 200;
  - C4 SS − L_B > 0 at 200.

⛔ **PRIOR ART FOR LEARNED PROMPTS (search 9 Nov, `docs/PRIOR_ART_PROMPTS.md`; abstracts only, full texts owed).**
- M2C (MICCAI 2026) learns a vector added to SAM 3's text concept embedding from a few labels (medical).
- Heo & Park, arXiv 2607.25563 (Jul 2026), learn the text query by textual inversion on a frozen model, few-shot, on
  eight remote-sensing datasets, with our own motivation.
- Learned SAM 3 prompts are therefore NOT a new method. Student fusion is not new either (FoMA).
- What remains new is the equal-label analysis (thresholds / scales / prompts / student / fusion, same tiles, label
  curve, scene intervals, unseen classes). It belongs in the audit line.
- **Full texts read 10 Nov.**
  - Heo & Park use a **frozen SegEarth-OV3** (our model) on LoveDA, Potsdam, Vaihingen and UAVid (plus four more).
    They learn 2 pseudo-word input tokens per class from 1 / 5 / 10 support masks, at the published τ. LoveDA 5-shot
    gives 42.9 vs 47.4 zero-shot. They fit no τ or scale on the same labels and train no student on the same shots.
  - M2C adds E to SAM 3's text-encoder output, the same form as our residual.
- Next (needs a pre-registration): audit Heo & Park with their released code on our tiles at equal labels, against
  the levers and a student (the audit's absorption test).

**Owed to the user.**
- TMPA and UGDMoE were read in full on the workstation (6 Nov; amendment A1 in `prereg/predict_amortcal.md`). Neither
  learns per-class thresholds or precision curves across datasets.
  - TMPA trains nothing: it fits text-prompt weights per image (3 Adam steps, entropy minimisation).
    - Its paper says "without relying on labeled data". Its released code sets per dataset: `prob_thd` (nine values,
      0.00–0.42), the learning rate (1e-5 to 2e-2) and further weights. The paper does not report these values.
    - This is one sentence in `paper_audit/main.tex`, macros in `numbers_audit.tex`: "their selection is not
      reported".
    - Its LoveDA τ is 0.1 against the recorded SegEarth-OV's 0.3. That may mix into its +2.8 (untested).
  - UGDMoE (Remote Sens. 18:1349) is a decoder supervised on one source. Its "annotation-free" covers only the `U0`
    cue, and its PELC is per-pixel, shared across classes. MDPI's page gives 403; its PDF is on `mdpi-res.com`.
- The trainable proposal (decision-and-context head) is closed by Stage 0 and xtile K3; see above. The user still
  wants a trainable direction.
- The cloud sessions' default network blocks MDPI/CVF/arXiv; environment `FreeTraining-OVSS` allows them, and the
  workstation has open internet.
- **Remind the user:** ConInfer's CVPR Findings 2026 DOI needs the IEEE Xplore page; `10.1109/CVPRF71909.2026.00711`
  stays out until seen there.

## 7. Where things are

| what | where |
|---|---|
| full history of every experiment (old CLAUDE.md) | `docs/PROJECT_HISTORY.md` |
| narrative summary for reviews | `PROGRESS_SINCE_LEVERS.md` |
| problem framing, PMI measurements | `ANALYSIS.md` · roadmap `ROADMAP.md` · first measurements `WEEK1_RESULTS.md`, `WEEK3_RESULTS.md` |
| how τ and w are fitted (viva answers) | `HOW_THE_FIT_WORKS.md` |
| per-topic results | `*_RESULTS.md` in the repo root (e.g. `THRESHOLD_LAW_RESULTS.md`, `CONTEXT_PADDING_RESULTS.md`, `SPILLOVER_RESULTS.md`, `PRICE_LIST_RESULTS.md`, `CALIB_DRAWS_RESULTS.md`) |
| pre-registrations | `prereg/` |
| scorecards and records | `results/<topic>/` (fair-eval records: `results/fair/*.json`) |
| the paper | `paper_audit/` (macros `numbers_*.tex`, supplement `supplementary.tex`) |
| the equal-label paper (draft, 14 Nov 2026, 9 pp) | `paper_equal/main.tex`; numbers generated by `scripts/make_equal_macros.py` (`--check` is its self-test); owed items in `paper_equal/README.md` |
| full research record 10 Oct - 30 Nov (80 pp; Part I = the 5 Nov progress report, Part II new) | `report_full/main.pdf`; `check_numbers.py` checks every Part II number against its chapter's sources; `make_figs.py` |
| ConInfer setup | `CONINFER_RUNBOOK.md` |
