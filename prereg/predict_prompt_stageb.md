# Pre-registration: Stage B, learned concept prompts on frozen SAM 3 — label curve, unseen classes, cross-domain

**Written 7 Nov 2026, before `scripts/prompt_stageb.py train` has touched a GPU.** The commit hash is the timestamp.

The CPU self-test passes (`prompt_stageb.py selftest`):
- `fair_eval.py` itself runs on fake caches with unequal class scales; our published arms reproduce its τ_b, w and
  τ_c **exactly on all three draws** (w ≠ 1). A record with a changed w is stopped by G-lev.
- The calibration subsets are nested (5 ⊂ 25 ⊂ … ⊂ 200) and disjoint from the evaluation tiles. Draws differ.
- Per-tile confusions add up to the confusion of the summed histogram. The batched IoU equals `tau_oracle.per_class_iou`.
- The scene bootstrap resamples scenes as units, and its first row is the point estimate.
- Training with a stand-in model lowers the loss and is deterministic. An unseen class's query residual stays exactly zero.
- The scorer turns synthetic units into the expected verdicts, the per-class table and the cost line.

Stage A's code is reused unchanged: the residual, the `forward_text` wrapper, the training copy, and its self-tests
(CPU, and real SAM 3 code with random weights). The runner runs those self-tests first.

## 1. Why

Stage A scored ✅ ✅ (`6b0d945`, `results/prompt/SCORECARD.md`). With 200 labelled tiles, learned prompts + τ beat
published + τ + scale by +0.19 / +3.17 / +3.45 / +2.18 / +9.76 (LoveDA / Potsdam / Vaihingen / UAVid / DLRSD). It
left four gaps:
1. **One draw, no intervals.**
2. **Only 200 tiles.** At 200 tiles a supervised SegFormer-B2 student is stronger (`STUDENT_RESULTS.md`), but the
   student collapses at 25 (LoveDA −21.28). A prompt method is worth writing only if it pays where labels are few.
3. **No unseen classes.** An open-vocabulary method must not damage classes it was never shown (writing rule 9).
4. **No cross-domain arm** (writing rule 9).

**Closed results that bear on it** (CLAUDE.md rule):

| prediction | closed results that predict its failure | what is different here |
|---|---|---|
| B1, B2 (few labels) | (a) The supervised student collapses at 25 tiles (LoveDA −21.28, Vaihingen −2.35). (b) Lever 1 turns positive only from ~25 tiles on UAVid, from ~100 on DLRSD (n = 10 and 25 negative) and at ~200 on LoveDA (`docs/PROJECT_HISTORY.md`). (c) Stage A gives LoveDA only +0.19 at 200 tiles. | (a) concerns a whole network. Here SAM 3 is frozen and about 8k numbers per query word are learned. Stage A's split-half shows a 150-tile fit generalising to other tiles (+0.78 / +6.74 / +3.75 / — / +13.10). (b) hits both arms: L_B and P_C refit τ on the same n tiles, and L_A − P_A (published τ) is reported to separate the prompts from τ noise. (c) is why B1 needs 3 of 5, not 5 of 5: LoveDA is expected to fail. |
| B3 (unseen classes) | S2 ⛔: class-name transfer moves single classes both ways. The word rule: one vocabulary rule gives UAVid +3.53 and Potsdam −2.71. Both say a text-side change can hurt some classes. | An unseen class's own residual is exactly zero, so it changes only through the shared 256-vector. Its pixels are never labelled, and its τ stays published in both arms. The bar is "no harm" (≥ −0.5), not a gain. |
| X (cross-domain) | S2 ⛔; the cross-dataset student; the word rule; lever 1 does not transfer across domains (§5: calibrate on the distribution evaluated). Four closed results predict failure. | **Nothing material.** It is run because writing rule 9 requires a cross-domain arm for any new architecture. It is cheap (scoring only, ~1 h). It is pre-registered **as expected to fail**, and no branch depends on it passing. |

## 2. The method (Stage A's, with these fixed changes)

**Unchanged from Stage A** (`prereg/predict_prompt_ceiling.md` §2):
- the residual: `delta[q]` (32 × 256 per query word) plus `shared` (256), on real tokens only, initialised at 0, with
  every SAM 3 weight frozen;
- the loss: BCE of each query's fused score against its class mask, at mask resolution, over labelled pixels;
- the optimiser: Adam, learning rate 1e-3, no weight decay;
- bf16 autocast;
- scoring only through the published segmentor end to end (mmseg `inference_model`, wrapped `forward_text`), with the
  record's config, threshold, `confidence_threshold` and UAVid `max_side` 1008.

**Changed, fixed now:**
- **A step budget instead of epochs.** Steps per n: 5 → 250, 25 → 250, 50 → 500, 100 → 1000, 200 → 1000. That is
  50 / 10 / 10 / 10 / 5 epochs. n = 200 equals Stage A's few-label budget (200 tiles × 5 epochs). Smaller n get more
  epochs, with a 250-step floor so that the residual moves.
- **Tile order:** a concatenation of seeded permutations, seed 10·d + u (draw d, unit index u = 0…5).
- **Unseen-class unit (n = 200).** A fixed third of the real classes is never labelled.
  - Rule: every third real class, starting from the second.
  - LoveDA: road, forest. Potsdam and Vaihingen: building, car. UAVid: road, vegetation. DLRSD: bare soil,
    chaparral, field, pavement, ship, water.
  - Their pixels are set to unlabelled before training, so they are neither positives nor negatives for any query.
  - The residual rows of their query words get zero gradient and are zeroed at the end (gate G-unseen). They change
    only through `shared`.
  - Their τ stays published. The other classes' τ are fitted on the 200 tiles with the unseen classes' ground-truth
    rows removed, in both arms.

## 3. Tiles (per dataset and recorded draw d = 0, 1, 2; digests checked)

- **CAL_d**: the record's 200 calibration tiles of draw d (seeds 0, 1, 2), from the train split for Vaihingen and
  UAVid, as recorded.
- **Subsets**: the first n of a seeded permutation (seed [0, d, 7]) of the sorted CAL_d, so 5 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 200.
  n = 200 is all of CAL_d.
- **EV300_d**: 300 of draw d's evaluation tiles (UAVid: all 70).
  - Draw 0 is Stage A's EV300 (seed 0).
  - Draws 1 and 2 use seed [0, d].
- **Scenes** (bootstrap unit):
  - LoveDA: `results/loveda_blocks/scene_map_block4.json`;
  - Potsdam: `^(\d+_\d+)_`;
  - Vaihingen: `(area\d+)(?=_)`;
  - UAVid: `([a-z]+[0-9]+)(?=[-_][0-9]+$)`;
  - DLRSD: each tile is its own scene.
  - These are the units of the recorded bootstrap (`run_boot2000.sh`). The `published` stage checks them before any GPU time.

## 4. Arms (per dataset, draw d and n; all scored on EV300_d)

P = published prompts, L = learned prompts.

| arm | prompts | decision rule | role |
|---|---|---|---|
| P_A | published | published τ | reference |
| P_B(n) | published | per-class τ fitted on the n tiles (lever 1: `tau_cv.fit`, 3 rounds, real objective) | lever 1 |
| P_C(n) | published | per-class scale + τ fitted on the n tiles (levers 1 + 2) | both levers |
| L_B(n) | learned on the n tiles | per-class τ refitted on the n tiles | **the method** |
| L_A(n) | learned on the n tiles | published τ | descriptive |
| P_U / L_U | published / learned with unseen classes unlabelled (n = 200) | τ fitted on seen classes; published τ on unseen | B3 |
| L_X | learned on the other ISPRS dataset (n = 200, same draw index) | published τ | X, against P_A |

P_C(n) follows `fair_eval.py`'s rule exactly:
- the scale is fitted on fair_eval's 40,000-pixel-per-tile subsample of the n tiles (one generator, seed 12345, in
  sorted order over the union of the three draws' calibration tiles);
- the grid is 11 values from 0.4 to 2.5 (log-spaced), with 3 rounds and the real objective;
- τ_c is then fitted on the subsample's scaled histogram.

At n = 200 this reproduces the record (gate G-lev).

**Statistics.**
- Each number is the land-cover (real-class) mIoU difference on the summed confusion of EV300_d, averaged over the three draws.
- Interval: a scene bootstrap with 1000 resamples per draw. The evaluation scenes are resampled with replacement,
  with the same weights for both arms. Resample b's difference is averaged over the three draws, and the interval is
  the 2.5th to 97.5th percentiles.
- The interval covers the sampling of evaluation scenes, and draw-to-draw variation only through the three draws. It
  does not cover training randomness beyond the seeds above.
- Full mIoU is reported beside every land-cover number.

## 5. Gates (a failed gate stops the run; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | Stage A `selftest` and `selftest --real --device cuda`, and Stage B `selftest`, pass on the workstation |
| V0 | each draw reproduces the record's digests |
| G-lev | for every dataset and draw, the published arms at n = 200 (all of CAL_d) give exactly the record's τ_b, w and τ_c |
| G-cls | the config's classes, catch-all and published τ equal the record's |
| G-init | the wrapped pipeline at zero residual, on 5 EV300 tiles, matches the cached scores: argmax agreement ≥ 0.999 of labelled pixels, max \|Δ\| ≤ 0.02 (once per dataset) |
| G-grad | on the first step of every unit, a finite nonzero gradient reaches `delta` and `shared` |
| G-unseen | after training, the unseen classes' query residuals are exactly zero |
| G-gt | every scored grid (evaluation and calibration) has the cache ground truth's shape |
| G-xwords | the cross-domain arm runs only if both datasets have the same query words |

G-surr (training copy vs cache) is not re-run. The training copy is Stage A's unchanged code, which passed it on all
five datasets (0.985–1.000).

## 6. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **B1** | with 25 labelled tiles, learned prompts + τ beat both levers fitted on the same 25 | L_B(25) − P_C(25) > 0 with its scene interval > 0, on ≥ 3 of 5 |
| B2 | with 5 tiles they do no harm | L_B(5) − P_B(5) ≥ 0 on ≥ 3 of 5 |
| ⭐ **B3** | the open vocabulary survives | on the unseen classes, L_U − P_U ≥ −0.5 on ≥ 4 of 5 |
| B4 | Stage A replicates over three draws | L_B(200) − P_C(200) > 0 with its interval > 0, on ≥ 3 of 5 |
| X | zero target labels across domains (Potsdam ↔ Vaihingen) | L_X − P_A > 0 in both directions |

**Reported, descriptive only:**
- the whole curve, n = 5 / 25 / 50 / 100 / 200;
- L_B − P_B, P_B − P_A and L_A − P_A at every n;
- full mIoU;
- the seen classes of the unseen unit;
- per-class tables at n = 25 and 200, and for the unseen unit;
- training-loss curves;
- cost (s/step, exact s/tile, peak GPU memory).

**My expectation, stated so it can be wrong:**
- B4 holds (Potsdam, Vaihingen, DLRSD; LoveDA fails).
- B1 is a coin flip: Potsdam and DLRSD likely, LoveDA unlikely.
- B2 holds.
- B3 holds, because unseen classes move only through `shared`.
- X fails.

## 7. Branches (fixed now; generated by the scorer)

| outcome | what follows |
|---|---|
| B1 ✅ | Learned prompts pay with 25 labelled tiles, beyond both levers. **Stage C**, under its own pre-registration: a supervised student and student fusion at equal labels, on the same tiles, then the method write-up. |
| B1 ⛔ B4 ✅ | The gain needs about 200 tiles, where a supervised student is already stronger. Reported as a section of the audit (what labels buy when spent on prompts), not as a method paper. Stage C is not built. |
| B1 ⛔ B4 ⛔ | Stage A's 200-tile gain does not hold over three draws with intervals. Reported as failed. **Learned concept prompts are CLOSED**: no other parameterisation, schedule or loss is tried. |
| B3 ⛔ (with any of the above) | Learned prompts harm classes never labelled. Any write-up is closed-vocabulary and says so. |
| X | Wording only: either the prompts transfer across the ISPRS pair, or (expected) they must be learned on the target domain. |

**Why the student is not in Stage B.**
- `STUDENT_RESULTS.md` already has a scene-disjoint student curve at 25 / 50 / 100 / 200 (Potsdam, Vaihingen,
  LoveDA), but on other tiles and other splits. Stage B makes no student comparison.
- A student at equal labels on the same tiles is Stage C, and only if B1 passes.

No setting, bar, gate, tile set, step budget or unseen-class rule is changed after the run. A failed prediction is
reported as failed.

## 8. Limits stated now

- **Three draws.** The interval covers evaluation scenes. It does not cover training randomness beyond the fixed seeds.
- **UAVid** has 70 evaluation frames in 7 scenes, so its intervals are wide.
- **DLRSD** has no scene structure (each tile is its own scene), so its intervals are narrower than the others'.
- **At n = 5, τ is fitted on five tiles.** This is noisy for every arm that refits it. L_A − P_A (published τ) shows
  the prompts alone.
- **One parameterisation and one schedule** (Stage A's). A fail bounds this residual at these step budgets.
- **The unseen-class rule is positional, not chosen for difficulty.** On Potsdam and Vaihingen it removes building,
  a large class.
- **Calibration tiles and evaluation tiles** come from the same pool on LoveDA, Potsdam and DLRSD. They are split by
  the record's group rules (LoveDA id blocks of 100, Potsdam source images, DLRSD stratified by category). Vaihingen
  and UAVid calibrate on their train split.

## 9. Run (workstation, GPU; the smoke stage prints s/step and an ETA)

Expected time ≈ 32 h:
- training ≈ 22 h: 4000 steps per dataset and draw, at Stage A's 0.9–2.1 s/step;
- scoring ≈ 9 h: about 2400 published-pipeline passes per dataset and draw, at 0.6–1.2 s;
- cross-domain ≈ 1 h.

The runner is resumable: finished units are skipped.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs && conda activate segov3
python scripts/prompt_stageb.py selftest | tail -n 1                 # PROMPT-STAGEB-SELFTEST PASS
nohup bash scripts/run_prompt_stageb.sh > ~/logs/promptb.log 2>&1 &
sleep 3; tail -F ~/logs/promptb.log
```
