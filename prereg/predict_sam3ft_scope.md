# Pre-registration: keeping never-labelled classes after fine-tuning SAM 3, phase 0 (the ceiling)

Written 25 Nov 2026, before any run and before any score of these arms exists. User's go-ahead 25 Nov ("read the
full ZiRa and DitHub papers, then pre-register phase 0 and queue it behind the pixel run"). Proposal:
`docs/NOVELTY_PROPOSAL.md`; prior art read in full: `docs/PRIOR_ART_SCOPE.md`. Follows phase P3 of
`prereg/predict_sam3_finetune.md` (F6). Script `scripts/sam3ft_scope.py`; runner `scripts/run_sam3ft_scope.sh`
(log `~/logs/sam3ft_scope.log`); results `results/sam3ft/SCORECARD_scope.md`, `results/sam3ft/sam3ft_scope.json`.

## 1. Why

Phase P3 measured that SAM 3 fine-tuned on 200 tiles, with a fixed third of the classes never labelled, loses those
classes (F6 ✅, `results/sam3ft/SCORECARD.md`). FT_U − P_U, land-cover IoU, mean of 3 draws:

| | never labelled | labelled classes | never-labelled classes |
|---|---|---|---|
| LoveDA | road, forest | +13.47 | −10.48 [−12.29, −8.64] |
| Potsdam | building, car | +17.98 | +0.65 [−0.85, +2.26] |
| Vaihingen | building, car | +6.65 | −18.41 [−21.27, −15.46] |
| UAVid | road, vegetation | +8.71 | −4.89 [−7.60, −2.59] |
| DLRSD | bare soil, chaparral, field, pavement, ship, water | +7.48 | −4.81 [−6.70, −3.01] |

The proposal was a new method: (1) **scope** (labelled words use the fine-tuned weights, other words the published
ones) plus (2) an **anchor** (a training loss that keeps labelled classes' scores at the published scores on pixels
nobody labelled). Reading the prior art in full (25 Nov) settled part of it:
- scope is not new: DitHub selects class-specific modules by the query's class names (NeurIPS 2025, Sec. 4.3), and
  FC-CLIP's class-dependent ensemble with α = 0, β = 1 is the same rule (NeurIPS 2023, Eq. 7, Tab. 8);
- weight interpolation (WiSE-FT, α = 0.5) and a shift of the labelled classes' scores (calibrated stacking, Chao et
  al.) are the known post-hoc remedies.

So the only possible method contribution is the anchor, and it is worth building only if a perfect anchor would beat
the best known, label-free remedy by a clear margin. CLAUDE.md: compute the peeking-oracle ceiling before building.
**Phase 0 measures that ceiling**, with every known remedy on the same fine-tuned models, and the routes by which the
never-labelled classes are lost. No new training objective is run in phase 0.

**Why not the other way:**
- *Build the anchor first and compare*: 8-10 GPU-hours on a method whose room is unknown; the rule above forbids it.
- *Reuse P3's models*: their weights were not kept; P3 saved only confusion matrices. The 15 U units are retrained with
  P3's exact tiles, seed, tile order, recipe and steps. GPU training is not bit-reproducible (T10), so the retrain is
  a second model; G-rep bounds its distance to P3's record.
- *A GPU pass of the published model*: the recorded cache holds the published scores that P_U was computed from;
  using them makes the published arm equal P_U exactly (G-pub) and saves a third of the GPU time.
- *Sweeping WiSE-FT's α or FC-CLIP's α, β on the evaluation tiles*: peeking. Each is run once at its authors'
  setting (WiSE-FT: "we recommend α = 0.5 when no domain knowledge is available"; FC-CLIP: α = 0.4, β = 0.8).
- *ZiRa's zero-interference loss or DitHub's per-class modules as arms*: both are training-time remedies with their
  own architecture (parallel branches; a LoRA library). They are the baselines the anchor must beat if phase 1 runs
  (ZiRa's loss first, as the closest: "keep the output near the original"); they cannot bound a post-hoc ceiling.
- *25 tiles*: P3's unit is at 200 tiles, where F6 was measured. 25 tiles is phase 2 of the proposal.
- *Fitting γ (calibrated stacking) on the calibration tiles*: the fine-tuned model was trained on them, so its scores
  there are in-sample. γ is fixed on the evaluation images without labels (transductive: a user has the images to map).

## 2. Closed results that bear on it (CLAUDE.md rule)

- Stage B (B3 and its reading): changes on never-labelled classes under learned prompts were argmax competition.
  Expects competition to be the main route here too, i.e. room for the anchor (Z2). Supports, does not predict failure.
- Unseen-25 part U / V2-V3: on UAVid the published `vegetation` takes `tree` pixels (P_U gives never-labelled classes
  15.1% of UAVid's labelled pixels, DLRSD 25.6%; `results/sam3ft/unseen_flow.json`). Predicts that deferring to the
  published model costs labelled classes on UAVid and DLRSD (Z4). Not a prediction of Z1's failure.
- Threshold law and Idea 1 (label-free calibration is closed): an aggregate label-free statistic does not find the
  right operating point. Predicts the label-free γ of calibrated stacking is a weak rule. It is a baseline, not the
  method; the peeking γ is reported beside it.
- Specialist panel M3 (routing a class to a weaker model loses): the deferral arm routes never-labelled decisions to
  the published model, which is the reference for those classes; different condition.
- Fewer than two closed results predict that Z1 fails.

## 3. Design

- Datasets LoveDA, Potsdam, Vaihingen, UAVid, DLRSD; recorded draws 0-2; P3's U unit: 200 calibration tiles, the
  never-labelled classes `sb.unseen_classes(real)` (positions 1, 4, 7, ... of the real list), ignored in training
  (their pixels unlabelled, their queries not trained), their τ = published in every arm. EV300 tiles (UAVid 70 frames).
- One fine-tune per unit (P3's recipe, 1000 steps), then per tile: fine-tuned scores (`G.exact`, all words), published
  scores (recorded cache). Second GPU pass: the WiSE-FT weights. τ of labelled classes refitted on the 200 calibration
  tiles for each arm's own scores (P3's rule: histograms with never-labelled rows zeroed); never-labelled τ = published.
- Every decision is the segmentor's rule (float16 scores, argmax, binned confidence ≥ τ, else catch-all / DLRSD sink),
  per pixel (`sam3ft_pixels.decide_px`).

**Arms** (U = never-labelled classes; "labelled classes" in the score rules = every class not in U, so the catch-all
is one where it is a class, since it was trained; DLRSD's sink is not a class):

| arm | scores / decision | labels used |
|---|---|---|
| P | published scores, P_U's τ: **equals recorded P_U** | 200 tiles (τ) |
| FT | fine-tuned scores for all words, τ_F (P3's FT_B rule) | 200 tiles |
| S (scope) | fine-tuned rows for labelled classes, published rows for U; τ refitted | 200 tiles |
| E (FC-CLIP ensemble) | s_ft^(1−α) · s_pub^α for labelled classes (α = 0.4), s_ft^(1−β) · s_pub^β for U (β = 0.8); τ refitted | 200 tiles |
| W (WiSE-FT) | weights 0.5 · published + 0.5 · fine-tuned (the 40.5M trained parameters), all words; τ refitted | 200 tiles |
| D (deferral) | where P's decision is a class in U keep it, else S's decision | 200 tiles |
| CSf (calibrated stacking, label-free γ) | S's scores, labelled classes' scores × e^(−γ) in the argmax only (τ reads the raw score, as lever 2); γ from the grid 0, 0.1, ..., 3.0 so that the share of evaluation-image pixels (all pixels, no labels) given to U is closest to P's share; ties to the smaller γ | 200 tiles |
| CSp (peeking bound) | the same, γ chosen per draw to maximise H (below) with the evaluation labels | evaluation labels (bound) |
| O (anchor ceiling, peeking) | where the true class is in U, P's decision; elsewhere S's decision | evaluation labels (bound) |

O is what scope + a perfect anchor would give: never-labelled pixels decided as by the published model (no labelled
class rising there), every other pixel as by scope.

**Metrics** (per draw from the summed confusion; dataset value = mean of 3 draws): U-mIoU (never-labelled classes),
Lab-mIoU (real classes not in U; catch-all excluded), **H = 2·U·Lab/(U + Lab)** (Xian et al. 2017, Eq. 16), land-cover mIoU (real classes)
and full mIoU (all classes; both metrics, always). Intervals: 95% scene bootstrap, draw-paired, 1000 resamples
(`prompt_stageb.boot_weights`), on differences of the per-draw metric.
Fractions (on dataset means): loss = U(P) − U(FT); recovered(A) = (U(A) − U(FT)) / loss; gain = Lab(FT) − Lab(P);
kept(A) = (Lab(A) − Lab(P)) / gain. **Losing datasets**, fixed now from the record (F6 < −0.5): LoveDA, Vaihingen,
UAVid, DLRSD. **B** = the label-free arm (S, E, W, D, CSf) with the highest H on that dataset (chosen with hindsight,
which makes Z1 harder to pass).

## 4. Gates (hard stops unless marked)

- **G-init / G-restore**: as P3 (published weights reproduce the cache; restored bit for bit after each unit).
- **G-sub**: calibration tiles equal P3's unit (`F_*_U.npz` meta); evaluation tiles equal P3's unit and Stage B's.
- **G-pubτ**: P's τ, refitted from the cache, equals Stage B's recorded P_U τ (`pub_*.npz` meta).
- **G-pub**: on every tile, P's per-pixel decisions summed equal the recorded P_U matrix exactly.
- **G-px**: on every tile, the per-pixel FT and S decisions summed equal `conf_of(hist_of(L), τ)` exactly; and the
  CS decision at γ = 0 equals S's exactly.
- **G-scope**: on every tile, S's never-labelled rows equal the published scores exactly.
- **G-W**: after mixing, sampled parameters equal 0.5 · (published + fine-tuned) exactly; restore exact afterwards.
- **G-loss**: the retrain's loss falls.
- **G-rep**: per unit, the retrained FT's land-cover mIoU is within **2.0** of P3's recorded FT_B (hard stop beyond;
  the distance is reported for every unit). At the scorecard, **G-F6**: the retrained FT − P on never-labelled classes
  is < −0.5 on ≥ 3 of the 4 losing datasets; otherwise no verdict is scored and the cause is written first.
- **G-gt**: score and label grids align; cache labels equal the scored labels.
- Budget: stop at **20 GPU-hours** (ASK_USER). Disk ≥ 3 GB free at start.

## 5. Predictions

| id | prediction | why expected |
|---|---|---|
| Z1 ⭐ | **room for a learned anchor**: O − B on H ≥ +2.0 with its interval above 0, on ≥ 3 of the 4 losing datasets | no label-free arm should get both: deferral gives back P's over-prediction of never-labelled classes (15.1% / 25.6% of labelled pixels on UAVid / DLRSD, `unseen_flow.json`), and scope cannot stop labelled classes taking never-labelled pixels; the margin is +2.0 because a real anchor will not reach O, and scene intervals here are about ±1 |
| Z2 | the main route is competition: S recovers less than half of FT's never-labelled loss on ≥ 3 of 4 losing datasets | Stage B B3; the flow table (never-labelled pixels given to labelled classes rise 3.6 → 22.9% on Vaihingen, 19.0 → 33.1% on DLRSD; LoveDA's "discarded" includes the labelled catch-all) |
| Z3 | scope is nearly free for labelled classes: kept(S) ≥ 0.9 on ≥ 3 of 5 | labelled classes keep their fine-tuned scores; only the never-labelled rows change. A guess on UAVid and DLRSD |
| Z4 | deferral restores never-labelled classes but costs labelled classes where the published model over-predicts them: recovered(D) ≥ 0.8 on ≥ 3 of 4 losing datasets, and kept(D) < 0.9 on both UAVid and DLRSD | D keeps every published never-labelled decision by construction; P gives U 15.1% / 25.6% of labelled pixels on UAVid / DLRSD |
| Z5 | WiSE-FT pays for retention with adaptation: kept(W) < 0.9 on ≥ 3 of 5 | a guess: WiSE-FT kept reference accuracy for CLIP classification; here the few-label gain is large (+6.65 to +17.98) and lives in the same weights |
| Z6 | one global shift cannot replace a spatial constraint: O − CSp on H ≥ +2.0 on ≥ 3 of 4 losing datasets, even with γ chosen by peeking | a shift moves every labelled pixel too; Z2's competition is local |

Reported for every dataset (no prediction): all arms' U, Lab, H, land-cover and full mIoU; recovered and kept
fractions; per-class IoU; the seen–never-labelled curve over γ (Chao et al.'s curve); γ_free and γ_peek; the
never-labelled pixel shares; G-rep distances; E (FC-CLIP's ensemble); cost.

## 6. Branches (fixed now)

- **Z1 ✅**: there is room. Phase 1 (scope + anchor, anchor weight fixed in advance, ZiRa's loss as the training-time
  baseline, B as the bar) gets its own pre-registration and is run only after the user's approval (~8-10 GPU-hours).
- **Z1 ⛔**: no room. The anchor is not built. The paper reports the measured trade-off and the best label-free remedy
  per dataset (B), with every remedy credited to its source (DitHub / FC-CLIP, WiSE-FT, calibrated stacking); no
  method claim.
- G-F6 fails: no verdict; the retrain's difference to P3 is root-caused first (CLAUDE.md).

## 7. Cost

Per unit: P3's training (1000 steps at 1.0-2.1 s; 6.2 h for all 15 units in P3's log) plus two scoring passes (FT,
WiSE-FT) over 200 calibration and 300 evaluation tiles (P3's one pass took about 2 h for all units). About 11-12
GPU-hours; budget stop at 20 h. Fine-tuned weights kept in bf16 (`W_<ds>_d<d>_Uscope.pt`, ~80 MB each) for phase 1.

## 8. Limits stated now

- One fine-tune per unit (a same-seed retrain of P3), one budget (200 tiles), one choice of never-labelled classes per
  dataset (Stage B's fixed rule).
- O and CSp use evaluation labels: they are bounds, not methods.
- CSf's γ uses the unlabelled evaluation images (transductive).
- WiSE-FT and FC-CLIP are run at one setting each (their authors'); a sweep would be peeking.
- E's scores are SAM 3's per-word probabilities, not softmax class probabilities as in FC-CLIP.

No gate, rule or prediction is changed after the run. A failed prediction is reported as failed.
