# Pre-registration: keeping never-labelled classes after fine-tuning SAM 3, phase 1 (the anchor)

Written 30 Nov 2026, before any run and before any score of these arms exists. User's approval 30 Nov ("start phase
1"), as the phase-0 branch requires (`results/sam3ft/SCORECARD_scope.md`, Z1 ✅). Script `scripts/sam3ft_anchor.py`
(CPU self-test `python scripts/sam3ft_anchor.py selftest`); runner `scripts/run_sam3ft_anchor.sh` (log
`~/logs/sam3ft_anchor.log`); results `results/sam3ft/SCORECARD_anchor.md`, `results/sam3ft/sam3ft_anchor.json`.

## 1. Why

Phase 0 measured, on P3's never-labelled unit (200 labelled tiles, a fixed third of the real classes never labelled),
that a perfect anchor would beat the best label-free remedy B by a wide margin (Z1 ✅; O − B on H, the harmonic mean
of never-labelled and labelled mIoU): LoveDA +4.74 [+3.97, +5.55], Vaihingen +5.42 [+4.83, +6.16], UAVid +13.54
[+11.59, +15.45], DLRSD +8.18 [+6.35, +10.28]. It also showed the loss is competition (Z2 ✅: scope alone recovers
nothing), and that a global shift cannot do what a spatial constraint does (Z6 ✅).

O is a bound: it decides the never-labelled pixels as the published model would, using the evaluation labels to
know where they are. **The anchor is the trainable version:** on the pixels nobody labelled in training, the labelled
words' fused scores are trained towards the published model's scores, so that a labelled class does not start firing
there. With scope (never-labelled words keep the published weights), such pixels are then decided much as the
published model decides them, which is what O does with labels.

**What is different from the closest closed result (negatives, `results/sam3ft/SCORECARD_neg.md`).** N used the same
pixels with target 0 for every labelled word. Its harmonic mean against B, computed 30 Nov from the recorded
per-tile confusions (N's `F_*_U.npz`, phase 0's `Z_*.npz`): LoveDA 53.04 vs 51.93, Potsdam 80.09 vs 78.35,
Vaihingen 80.65 vs 78.36, UAVid 58.25 vs 63.31, DLRSD 31.28 vs 37.01. So N already beats B on LoveDA and Vaihingen
and loses on UAVid and DLRSD. It lost there in two ways:
- **UAVid, labelled classes −7.95.** Target 0 says "tree is absent" on vegetation pixels, which look like tree, and
  that spreads to tree pixels.
- **DLRSD, never-labelled classes −6.13 against P.** With no scope, the never-labelled words' own scores drifted, and
  those pixels were discarded (27.7%).

The anchor changes both: the target is the published score, not 0 (tree keeps its published, ambiguous score on
vegetation pixels), and scope keeps the never-labelled words exact. N is therefore the bar on the training side
(A2), and A − N isolates the target.

**Why not the other way:**

| decision | why | not taken, and why | status |
|---|---|---|---|
| anchor target = the published model's fused score, soft BCE | the distillation form: no free target; with scope it is what O does | one-sided (penalise only rises above the published score): a second free choice, and its decisions are not O's; target 0 is arm N (recorded) | argued |
| anchor pixels = pixels of the never-labelled classes in training tiles (as N) | A − N then differs only in the target | also the benchmark's no-data pixels (a real user cannot tell them apart): a second change from N; on 4 of 5 datasets there are none or few | argued |
| anchor weight 1: each anchored pixel counts as a labelled pixel in the same per-query mean | no free weight (the proposal fixed 1.0, `docs/NOVELTY_PROPOSAL.md` §5); N had the same weighting | a sweep: peeking; a hindsight sweep would cost 8 more GPU-hours and only bounds | argued |
| teacher = published weights, computed once per unit before training (eval mode, no dropout), held on the CPU | the published model is fixed, so its scores on the 200 tiles are too; no second model copy on the GPU | an online teacher (a second copy of the 40.5M trained parameters): same values, more memory and time | argued |
| ZiRa's loss as the keep-close-everywhere control (arm Ev) in its output form: the same teacher term on every trained pixel, labelled ones too | ZiRa (NeurIPS 2024) keeps the output near the original everywhere; Ev ⊃ A, so SA − SEv isolates "only where nobody labelled" | ZiRa itself (a reparameterisable dual branch, an L1 penalty on the branch's output, λ = 0.1): an added architecture, and its λ is in feature units, which do not map onto our scores. Ev is the form, not ZiRa; it is named so in any text | argued |
| the bar B = phase 0's best label-free arm per dataset, fixed now from the record: LoveDA CSf, Potsdam D, Vaihingen CSf, UAVid E, DLRSD E | B was chosen with hindsight, which makes A1 harder | re-choosing B after this run: no | – |
| 200 tiles, P3's unit, three draws | phase 0 measured the room there | 25 tiles (headline budget): phase 2, only if A1 and A2 pass | – |
| weights not kept | 9.2 GB free on the workstation | keep bf16 weights (2.4 GB for both arms): not needed for any prediction | argued |

## 2. Closed results that bear on it (CLAUDE.md rule)

- **Negatives (N1 ✅ N3 ✅ N4 ⛔):** training on the never-labelled pixels does generalise to the evaluation tiles (the
  competition route closed on 3 of 3), which supports the mechanism. It beat B on only 2 of 4 losing datasets, which
  predicts A1 fails if A behaves like N. What differs this time is named in §1 (target, scope).
- **Phase 0, Z3 (scope costs labelled classes on Vaihingen, kept 0.30, and Potsdam, 0.78):** the published
  never-labelled rows take labelled pixels under scope. The anchor does not touch those rows, so SA keeps that cost.
  This is a risk for A3 on Vaihingen, not a prediction that A1 fails (O has the same rows and is far above B).
- **Unseen-25 part U / V (UAVid: tree labelled, vegetation not):** near-synonyms collide on UAVid. A risk for UAVid
  under any rule.
- Combiner X1, Stage 0 C2 (cross-dataset learning fails): not this condition. Everything here is learned on the
  target's own labelled tiles.
- One closed result (N) partly predicts failure, so the rule of two does not stop this run; §1 names what is
  different.

## 3. Design

Held fixed, as P3, phase 0 and N:
- the 15 U units: 5 datasets × draws 0-2, with 200 calibration tiles;
- the never-labelled classes `sb.unseen_classes(real)`;
- the tile order and seed `sb_seed(d, 'U')`;
- SAM 3's released few-shot recipe, 1000 steps;
- the never-labelled words skipped in training;
- τ refitted for labelled classes with the never-labelled rows zeroed, with the published τ for the others;
- the EV300 evaluation tiles (UAVid 70 frames);
- every decision made by the segmentor's rule per pixel (`sam3ft_scope.decide_grid`).

**Training arms** (one change each from N's loop; `train_ft_anchor`, a copy of `sam3_finetune.train_ft` whose only
change is the per-query loss, checked bit for bit in the self-test):

| arm | per query q (labelled words only), over the tile's pixels |
|---|---|
| A (anchor) | mean BCE over labelled pixels (target 1[class = q]) ∪ never-labelled pixels (target = published score T_q) |
| Ev (keep close everywhere, ZiRa's form) | A's terms, plus BCE(P_q, T_q) on the labelled pixels too, in the same sum, divided by the same pixel count |

The self-test checks three things:
- with the anchor switched off, `train_ft_anchor` equals `train_ft` exactly;
- with T = 0, A equals N's `train_ft_neg` exactly;
- the Ev loss equals its formula.

**Scored arms**, per trained model X ∈ {A, Ev}:

| arm | decision |
|---|---|
| X | X's scores for every word, τ refitted (P3's rule) |
| SX (the method) | scope: X's rows for labelled classes, published rows for never-labelled ones; τ refitted |
| DX (descriptive) | deferral on top: where P decides a never-labelled class keep it, else SX |
| OX (descriptive bound) | where the true class is never labelled, P's decision; else SX's |

The comparators come from records, on the same tiles, paired by tile:
- P, FT and B from phase 0's `Z_*.npz`;
- N from `~/fable_outputs/sam3ft_neg/F_*_U.npz`;
- P3 from `~/fable_outputs/sam3ft/F_*_U.npz` (noise only).

**Metrics** are phase 0's:
- U = never-labelled mIoU;
- Lab = labelled land-cover mIoU;
- H = 2·U·Lab/(U + Lab);
- land-cover and full mIoU;
- recovered = (U(X) − U(FT)) / (U(P) − U(FT));
- kept = (Lab(X) − Lab(P)) / (Lab(FT) − Lab(P)), with FT and P from phase 0.

Each value is computed per draw from the summed confusion; the dataset value is the mean of 3 draws. Intervals are
95% scene bootstraps, draw-paired (Stage B's resamples). The losing datasets are fixed from P3's record: LoveDA,
Vaihingen, UAVid and DLRSD.

**Noise.** ν_H = |mean over draws of H(phase-0 retrain FT) − H(P3 FT)|, computed 30 Nov from the files:

| LoveDA | Potsdam | Vaihingen | UAVid | DLRSD |
|---|---|---|---|---|
| 0.22 | 0.18 | 0.24 | 0.04 | 0.82 |

ν_H is the size of a same-seed retrain difference, which the scene interval does not contain.

## 4. Gates (hard stops)

- **G-self**: the self-test passes (the equivalences above, relabelling, G-skip, the teacher with dropout off, the
  scorecard on mock files).
- **G-sub / G-pubτ / G-pub**: as phase 0, run on CPU before the GPU part (`sam3ft_scope.py precheck`). Also checked:
  phase 0's `Z_*` and N's `F_*` cover the same evaluation tiles in the same order.
- **G-init / G-restore**: as P3.
- **G-teacher**: after the published weights are restored, the teacher recomputed on 2 training tiles equals the
  stored teacher within 0.02 (bf16 rounding), and the stored teacher is finite in [0, 1].
- **G-skip**: a never-labelled word reaching training stops the run.
- **G-scope / G-px**: as phase 0 (scoped rows exactly published; per-pixel decisions equal the histogram route).
- **G-loss**: the training loss falls.
- **Budget**: stop at **22 GPU-hours** (ASK_USER); A runs first (all 5 datasets), then Ev. Disk ≥ 2 GB free.

## 5. Predictions

| id | prediction | my expectation |
|---|---|---|
| A1 ⭐ | **the anchor beats the best known label-free remedy**: SA − B on H ≥ +1.0, interval above 0, and above ν_H, on ≥ 3 of the 4 losing datasets | toss-up. N cleared B on LoveDA and Vaihingen; it needs UAVid or DLRSD, where N lost |
| A2 ⭐ | **the anchor beats the free negatives**: SA − N on H > 0, interval above 0, on ≥ 3 of the 4 losing datasets | likely on UAVid and DLRSD (scope, soft target); uncertain on LoveDA and Vaihingen, where N is already near the published U |
| A3 | the anchor keeps the labelled gain: kept(SA) ≥ 0.9 on ≥ 4 of 5 | Vaihingen at risk (scope's own cost, Z3) |
| A4 | on UAVid the soft target avoids the negatives' labelled cost: A − N on Lab ≥ +3.0, interval above 0 | expected (N − FT was −7.95) |
| A5 | only where nobody labelled: SA − SEv on H > 0, interval above 0, on ≥ 3 of the 4 losing datasets | expected: Ev also pulls labelled pixels towards the published scores, which costs adaptation (as WiSE-FT, Z5) |

Reported for every dataset, with no prediction:
- every arm's U, Lab, H, land-cover and full mIoU;
- recovered and kept;
- per-class IoU;
- never-labelled pixel flow (kept / to labelled / discarded);
- A − N (target only);
- SA − FT and SA − P;
- DA and OA;
- Potsdam (not a losing dataset) in the same table;
- cost.

## 6. Branches (fixed now)

- **A1 ✅ and A2 ✅**: the anchor is a method candidate.
  - Before any "new" sentence: read in full the distillation work it resembles (MiB, Cermelli et al. CVPR 2020;
    PLOP, Douillard et al. CVPR 2021; LwF, Li and Hoiem 2017). Until then it is "an anchor loss" with no novelty
    claim.
  - Phase 2: 25 tiles and the LoveDA region arm, under its own pre-registration.
  - The paper: a paragraph and table rows in Sec. VI-C next to deferral.
- **A1 ✅, A2 ⛔**: the anchor is no better than the free negatives. The paper reports both as training-time remedies,
  with no method claim.
- **A1 ⛔**: a trained anchor does not beat the post-hoc remedies. The paper's recommendation stays deferral (B), the
  anchor is reported as tried, and phase 2 is not run.
- **A failed gate**: no verdict. The root cause comes first (CLAUDE.md) and is written to `results/sam3ft/`.

## 7. Cost

Phase 0 took 29-57 min per draw, including a WiSE-FT pass that is not run here, so about 8-9 GPU-hours per training
arm and about 17 h for both. Peak memory is about 6.8 GB on the GPU plus up to ~0.6 GB of teacher maps in RAM. No
weights are kept, so disk use is small.

## 8. Limits stated now

- One fine-tune per unit and arm, one budget (200 tiles), one choice of never-labelled classes per dataset (Stage
  B's rule), one anchor weight (1).
- B and N come from other training runs on the same tiles. A same-seed retrain moves H by ν_H (above), and the
  paired scene interval does not contain that.
- OX uses evaluation labels: it is a bound.
- Ev is ZiRa's form at the output, not ZiRa.

No gate, rule or prediction is changed after the run. A failed prediction is reported as failed.
