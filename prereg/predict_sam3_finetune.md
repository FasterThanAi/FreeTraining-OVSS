# Pre-registration: fine-tuned SAM 3 at equal labels

**Written 23 Nov 2026, before `scripts/sam3_finetune.py train` has scored any evaluation tile.** The commit hash is
the timestamp. Branch `fable/research`. Script `scripts/sam3_finetune.py`, runner `scripts/run_sam3_finetune.sh`
(log `~/logs/sam3ft.log`), outputs `~/fable_outputs/sam3ft/`, results `results/sam3ft/`.

What has touched the GPU so far (feasibility only, no evaluation tile):
- `timing`: LoveDA draw 0, the 25 calibration tiles, 12 steps, seed 1.
  - Everything after the two encoders: 40,547,382 trained parameters, 2.28 s/step, peak 5.7 GB.
  - With the top 8 ViT blocks also trained: 151,808,054 parameters, 2.78 s/step, peak 8.7 GB.
  - The training loss fell (0.38 → 0.20 and 0.37 → 0.19), and the weights came back bit for bit.
- **The first timing call stopped at G-grad, and the cause was our gate.** It counted a parameter that received no
  gradient on that tile as "non-finite". The scoring head gets no gradient when no instance passes the keep
  threshold. I traced 4 calibration tiles × 11 queries, both directly and through the leaf path: every gradient is
  finite. The gate now separates "no gradient" from "non-finite". Nothing else changed.

The CPU self-test passes (`python scripts/sam3_finetune.py selftest`):
- the schedule equals SAM 3's `InverseSquareRootParamScheduler`;
- the tile order and seeds equal Stage B's `train_residual`;
- the parameter groups follow SAM 3's recipe: lr 8e-5 / 2.5e-5, weight decay 0.1, none on biases and norms, and
  layer decay 0.9^(31 − block);
- dropout is on only in trained modules;
- the weights restore bit for bit;
- the leaf path (each query's backward stops at the backbone output, then one backward through the neck) gives the
  same gradients as direct backpropagation;
- the scorecard turns synthetic units into the expected verdicts.

## 1. Why

Our recommendation is to fuse published SAM 3 with a small student cross-fitted on the labelled tiles (Stage C,
G1). Reviewers can ask **"why not fine-tune SAM 3 itself on the same tiles?"**, and the equal-label paper never
tests it. Stage A/B trained ~8k prompt numbers through the frozen model; textual inversion (Stage D, T10) trained
input tokens. Neither trains SAM 3's weights. SAM 3's release ships a few-shot fine-tuning recipe (100 images per
dataset, `sam3/train/configs/roboflow_v100/roboflow_v100_full_ft_100_images.yaml`), so fine-tuning is the obvious
competitor.

**Closed results that bear on it** (CLAUDE.md rule):

| prediction | closed results that predict its failure | what is different here |
|---|---|---|
| F1 ⭐ FS > FT at 25 | Stage D D5 (descriptive): at **5** tiles, textual inversion was above the fused student on Potsdam (+7.20 vs +4.77) and Vaihingen (+3.30 vs +2.87). Adapting SAM 3 itself can win on ISPRS at small budgets. | At **25** tiles, D1 had the fused student ahead of textual inversion on 3 of 3 (+6.31 / +2.32 / +1.41), and T4 the same with ten support tiles. One closed result points each way; F1 is a test, not a formality. |
| F2 FS > FT at 200 | none: the student grows strongest at 200 (Stage C C4, SS − L_B up to +18.29) | — |
| F6 ⭐ fine-tuning harms classes never labelled | Stage B B3: learned prompts did not harm them (L − P −0.44 to +4.00). Unseen classes that were starved even *gained*, because improved seen classes stopped stealing their pixels (an argmax-competition effect). | Prompts trained a per-word residual plus one shared vector, and every network weight stayed as published. Here the shared decoder and heads move, and they are what reads every class's prompt. Only one closed result predicts failure. |
| F7 the top encoder blocks add (predicted to FAIL) | — | — |

## 2. The method (fixed now)

**Inputs.** Everything is per dataset (LoveDA, Potsdam, Vaihingen, UAVid, DLRSD) and recorded draw d ∈ {0, 1, 2},
with no new tiles:
- Stage B's nested calibration subsets (`cal_subset`), checked against Stage B's files (gate G-sub);
- Stage B's EV300 evaluation tiles (UAVid: all 70 frames);
- Stage B's training tile order (the same seed as the learned-prompt unit of the same budget).

**FT(n).** SAM 3 fine-tuned in place on the n labelled tiles:
- **Trained:** everything after the two encoders: vision neck (`backbone.vision_backbone.convs`), fusion encoder and
  decoder (`transformer`), `segmentation_head`, `dot_prod_scoring`, `geometry_encoder`. That is 40.5M of 840.5M
  parameters.
- **Frozen:** the ViT trunk (446M) and the text encoder (354M). Full fine-tuning with AdamW needs about 14 GB for
  weights, gradients and optimiser state alone, more than the 16 GB card leaves.
- **Recipe:** SAM 3's released few-shot config with lr_scale 0.1, as shipped:
  - AdamW; lr 8e-5 outside the backbone, 2.5e-5 on the neck;
  - weight decay 0.1, and 0 on biases and normalisation layers;
  - `InverseSquareRootParamScheduler` (warmup 20, cooldown 20, timescale 20);
  - gradient clip 0.1;
  - bf16 autocast;
  - dropout 0.1 in the trained modules.
  - The model stays in eval mode structurally: no one-to-many queries and no auxiliary outputs, which belong to their
    DETR matching loss.
- **Objective and steps:** Stage B's. The BCE of each query's fused score against its class mask on labelled
  pixels, averaged over queries, one optimiser step per tile. 250 steps at n = 5 / 25, 500 at 50, 1000 at 100 / 200.
  Their instance-matching losses are not used: the segmentor decides from the fused per-class score, so this
  objective trains what is scored. FT and the learned prompts L_B therefore differ only in what is trained.
- **Decision:** per-class τ refitted on the same n tiles (Stage B's `fit`), scored through the published segmentor
  end to end (mmseg `inference_model`) with the fine-tuned weights in place. FT_A (published τ) is also recorded.

**Other arms:**
- **FTE(25):** FT plus the top 8 of the 32 ViT blocks, with SAM 3's layer decay (lr 2.5e-5 × 0.9^(31 − block)) and
  drop-path 0.1 in those blocks. 151.8M parameters.
- **FT_U:** n = 200, Stage B's unseen unit:
  - a fixed third of the real classes is never labelled (their pixels are ignored);
  - their queries are not trained;
  - their τ stays published.
  - Compared with P_U, and with the learned-prompt unit L_U (Stage B).
- **H (descriptive hindsight, draw 0, n = 25):** lr × 0.25, lr × 4, and 1000 steps at lr × 1. The best of these
  three and FT is chosen **on the evaluation tiles**, so it is an upper bound for a better-tuned fine-tune, not a
  result.

**Recorded arms on the same EV300 tiles** (read, not recomputed):
- P_A, P_C and L_B from Stage B;
- SS and FS from Stage C (n = 5 / 25 / 200);
- FS at 50 / 100 from G1.

**Statistics:** the land-cover mIoU difference, mean of three draws, 95% scene-bootstrap interval (draw-paired, 1000
resamples), exactly as Stage B/C. Full mIoU is reported too.

## 3. Gates (hard stops)

- **G-cls, G-init:** the published path with original weights reproduces the cache on 5 evaluation tiles (agreement
  ≥ 0.999, max |Δ| ≤ 0.02).
- **G-sub:** calibration subsets and EV300 equal Stage B's.
- **G-grad:** at the first step, a finite, nonzero gradient reaches the transformer, the segmentation head and the
  neck (plus the trunk blocks for FTE), and every gradient that exists is finite.
- **G-loss:** the training loss of the last fifth is below that of the first fifth. Otherwise this is an optimisation
  fault, not a result.
- **G-restore:** after every unit the original weights are back bit for bit, and G-init passes again.
- **G-gt:** score and label grids align.
- **Budget:** after phase 1 the runner projects all phases from the measured time. Above 80 GPU-hours it prints
  ASK_USER and stops before phase 2. The user gave a free hand for this experiment on 23 Nov 2026, with an estimate
  of 55–68 h.

## 4. Predictions

| | | prediction |
|---|---|---|
| F1 | ⭐ | with 25 labelled tiles, the fused student beats SAM 3 fine-tuned on the same 25: FS − FT > 0 with its scene interval > 0 on ≥ 3 of 5 |
| F2 | | the same at 200 tiles |
| F3 | | fine-tuning is a real competitor: FT − P_C > 0 with interval > 0 at 25 on ≥ 3 of 5 |
| F4 | | training the weights beats training the prompt: FT − L_B > 0 with interval > 0 at 25 on ≥ 3 of 5 |
| F5 | | with 5 tiles fine-tuning does no harm: FT − P_A ≥ 0 on ≥ 3 of 5 |
| F6 | ⭐ | fine-tuning costs the open vocabulary: on classes never labelled (200 tiles), FT_U − P_U < −0.5 on ≥ 3 of 5 |
| F7 | | training the top 8 ViT blocks adds: FTE − FT > 0 with interval > 0 at 25 on ≥ 3 of 5 (**predicted to fail**) |
| F8 | ⭐ | the fused student also beats the deeper fine-tune: FS − FTE > 0 with interval > 0 at 25 on ≥ 3 of 5 |
| F9 | | tuning does not change F1: draw 0, 25 tiles, FS − (best of the four settings, chosen on the evaluation tiles) > 0 on ≥ 3 of 5 (point estimates) |

The 50 / 100 units are descriptive (the label-curve figure gets a fine-tuning line). No prediction depends on them.

## 5. Branches (fixed now)

- **F1 ✅ F8 ✅:** the fused student stays the best use of 25 labelled tiles, also against fine-tuning SAM 3 itself.
  The equal-label paper adds fine-tuned SAM 3 as an arm (main table and text), and the recommendation is unchanged.
- **Only one of F1 / F8:** the recommendation holds against one form of fine-tuning only. The paper names which,
  with both numbers.
- **F1 ⛔ F8 ⛔:** fine-tuned SAM 3 matches or beats the fused student at 25 tiles.
  - The recommendation changes, and the abstract says so.
  - "Fine-tuned SAM 3 fused with the student" needs its own amendment before any run. The n = 25 fine-tuned weights
    are kept (`W_*_n25.pt`) for that.
- **F6:** reported next to F1 as the cost (or not) of fine-tuning for classes nobody labelled.
- **Pre-registered limits:**
  - no other optimiser, loss, step count or trained-module set is tried on these tiles, beyond H, which is labelled
    hindsight;
  - a failed prediction is reported as failed.

## 6. Order (the runner)

0. Self-tests, paths, Stage B / C / G1 files present, disk.
1. Smoke test: first dataset, draw 0, 3 tiles, 3 steps.
2. Phases, each followed by a scorecard, commit and push:
   1. n = 25 on all five datasets (F1, F3, F4);
   2. n = 5 and 200 (F2, F5);
   3. FT_U (F6);
   4. FTE(25) (F7, F8);
   5. H (F9);
   6. n = 50 and 100 (descriptive).


## Amendment A1 — fine-tuned SAM 3 fused with the student (FTS) (written 23 Nov 2026, before any FTS run)

**What triggered it.** §5 names this follow-up for the branch in which fine-tuned SAM 3 matches or beats the fused
student at 25 tiles. Phase 1 (n = 25) has scored (`results/sam3ft/SCORECARD.md`): **F1 ⛔ on 5 of 5**, FS − FT = LoveDA −1.96, Potsdam −1.06,
Vaihingen −0.93, UAVid −2.07, DLRSD −1.85, every interval below zero. F8 needs phase 4, a day away. **Change of the
trigger, stated here:** §5 tied the follow-up to F1 ⛔ **and** F8 ⛔. It is run now on F1 ⛔ alone, because F1 already
decides that the recommendation changes, and the follow-up decides what it changes to. F8 is still scored as
pre-registered. The run is written down now, before any FTS number exists.

**The arm.** For each dataset and draw at n = 25, on Stage C's tiles, halves and pixels:
- **Students:** SegFormer-B2 on each half of the 25 tiles, retrained with Stage C's recipe and seeds
  (`sc.student_seed`).
- **Fine-tuned copies:** SAM 3 fine-tuned on each half, with this pre-registration's recipe, objective and 250
  steps; seeds 9000 + 100 d + {0, 1}.
- **Fit:** Stage C's fusion rule (α from {0, ¼, ½, 1, 2, 4}, with w and τ refitted for each α) on Stage C's
  calibration pixels (generator [0, d, 25, 17], 10,000 per tile). Every pixel is scored by the fine-tuned copy and
  the student that did **not** see its tile: cross-fitting on both sides, as Stage C did for the student alone.
- **Test:** the mean of the two fine-tuned copies' scores, and the mean of the two students' probabilities.
- **Arms written:**
  - FTS, the fused rule;
  - FTh, the α = 0 option of the same fit (the fine-tuned halves with scales and thresholds, no network);
  - FSr, published scores fused with the retrained students.
- Script `scripts/sam3ft_fuse.py` (CPU self-test passes); outputs `FTS_<ds>_d<d>_n25.npz`.

**Gates:**
- G-init and G-restore, as in §3;
- G-sub: halves and EV300 equal Stage C's;
- G-loss for each fine-tuned half;
- **G-rep′:** FSr at Stage C's recorded α is within 1.0 of Stage C's FS, the tolerance G1 used for retrained
  networks.

**Predictions** (land-cover, mean of three draws, scene intervals as §2):

| | | prediction |
|---|---|---|
| A1-1 | ⭐ | the student adds to fine-tuned SAM 3: FTS − FT > 0 with interval > 0 on ≥ 3 of 5 |
| A1-2 | | the fused fine-tune beats the fused published model: FTS − FS > 0 with interval > 0 on ≥ 3 of 5 |
| A1-3 | | halving the tiles costs the fine-tune little: FT − FTh < 1.0 on ≥ 3 of 5 (descriptive check of the cross-fit price) |

**Branches:**
- **A1-1 ✅:** the recommendation at 25 tiles becomes "fine-tune SAM 3 after its encoders, and fuse a small network
  with it", with FTS as the paper's best arm.
- **A1-1 ⛔:** the recommendation becomes "fine-tune SAM 3" on the datasets where FT leads; the paper reports FTS as
  measured.

**Cost:** about 45 min per dataset-draw on LoveDA (two 250-step fine-tunes, two students, 25 + 600 scoring passes),
so about 10 h for 15 units. The phase runner was stopped at the start of phase 2, before any phase-2 unit was written. The
follow-up runs now (`scripts/run_sam3ft_fuse.sh`, log `~/logs/sam3ft_fuse.log`). It then restarts the phase runner,
which skips finished units and continues with phases 2–6 unchanged.
