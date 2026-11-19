# Pre-registration: revision runs on the GPU — label curve, full-pool network, LoveDA regions, textual-inversion draws

Written 14 Nov 2026, before any student of these runs is trained. Branch `fable/research`. Script
`scripts/label_curve.py`; textual inversion through `scripts/heo_audit.py` (new option `--support-seed`, default
unchanged). Results `results/label_curve/`. Plan `docs/REVISION_PLAN.md`. Answers the external review's
Experiment C (budgets 5–200), its "full-budget deployment" suggestion, W1/Experiment B (LoveDA) and W5.

## 1. Why

1. **Budgets.** Stage C has the fused model at 5, 25 and 200 tiles only. Is 25 a transition point, or is the lead
   there at 50 and 100 too, and where does it start?
2. **Full-pool network (FD).** The fused model averages two networks, each trained on half the tiles, so that the
   fusion weight can be fitted on tiles a network did not see. A deployed model could keep that fit and use one
   network trained on all n tiles.
3. **LoveDA regions.** LoveDA's evaluation tiles touch labelled tiles (R1 measured little effect: +5.22 on clean
   tiles against +5.53). A stronger test: labels from one spatially separate region, evaluation on the others.
4. **Textual inversion.** One support draw per cell. In its authors' protocol a seed selects the support set.

## 2. Closed results that bear on this

Predict failure of L4/L5 (FD): Stage C's fused fit already fails to pick "network alone" where that is better
(DLRSD 200); a network trained on twice the tiles is more confident than the halves the weight was fitted on, so
the fitted weight may be too high for it. Predict failure of X1 (regions): calibration draws S2 ⛔ (labels from other
LoveDA regions priced 3 of 5 published steps above 200 tiles); thresholds do not travel (threshold law, combiner X9).
For X1 the difference is that the fused model's gain comes mostly from the network (fused − tuned 12.09 at 200),
which learns appearance, not a threshold. Fewer than two closed results predict failure of L1.

## 3. Design

**G1 label curve (all five datasets, Stage B/C's three draws and 300 evaluation tiles).** Budgets 5, 10, 15, 25, 50,
100, 200, nested (Stage B's `cal_subset`: the first n of one seeded permutation of the 200-tile pool).
- Tuned (P_C) at 10 and 15: Stage B's lever fit, run with the extended budget list (CPU); gate: its values at 5,
  25, 50, 100, 200 equal Stage B's record exactly.
- Per budget three SegFormer-B2 networks with Stage C's recipe: halves a, b and the full pool f. Seeds: Stage C's
  for 5, 25, 200 (100·draw + 10·index + part, index in [5, 25, 200]); new budgets continue the index (10 → 3,
  15 → 4, 50 → 5, 100 → 6).
- Arms: network alone (SS, network f), fused (FS, Stage C's rule: halves averaged, alpha and scales and thresholds
  fitted on 10,000 pixels per labelled tile with the out-of-fold half), **FD** (the same fitted rule with network
  f's log-probabilities in place of the halves' average; nothing refitted).
- Learned words at 10 and 15 are not run (the learned-word curve stays 5/25/50/100/200); textual inversion is not
  extended past 25 (it uses at most 5 support tiles per class, so its input stops growing).

**G3 LoveDA regions.** The layout (`results/context_check/loveda_map.json`) has four large connected regions (621,
320, 304, 285 placed tiles). Draw d (0, 1, 2) takes its 200-tile labelled pool at random (seed [0, d, 4040]) from the
(d+1)-th largest region; 25 ⊂ 200 by one seeded permutation; evaluation: 300 tiles at random (seed [0, d, 4041])
from all placed tiles outside that region. Arms on the same tiles: P_A, P_C (Stage B's lever fit on these tiles,
own pixel sample, seed [0, d, 4042]), SS, FS, FD at 25 and 200. Intervals over 4×4 spatial blocks. Networks: seeds
5000 + 100·d + 10·index + part.

**G2 textual inversion.** Two more support draws (seeds 1 and 2) per cell at 25 tiles, LoveDA, Potsdam, Vaihingen,
three draws, scored on Stage B's 300 tiles. At 5 tiles every class's candidate tiles number at most 5, so the support
is the same for every seed; 5 tiles is not rerun. Their code is unchanged; `--support-seed 0` reproduces the record.

## 4. Gates (hard stops)

- CPU self-test passes (`LABEL-CURVE-SELFTEST PASS`); `heo_audit.py selftest` passes.
- G-lev: tuned fits at 5/25/50/100/200 equal Stage B's record exactly (all draws).
- G-sub: labelled and evaluation tiles equal Stage B's (G1); G-reg: no G3 evaluation tile is in the labelled region.
- G-A: published SAM 3 on the evaluation tiles equals Stage B's P_A exactly.
- G-rep: at 5, 25, 200 the retrained fused model is within 1.0 land-cover of Stage C's FS, per dataset and draw.
- G-pix: the per-pixel fused decision equals the histogram path.
- G-ti: support seed 0 selects the recorded support tiles for every cell.

## 5. Predictions (land-cover mIoU unless marked)

- **L1 ⭐** The lead is not special to 25: FS − P_C > 0 with its scene interval above 0 on ≥ 4 of 5 datasets at
  each of 50 and 100 tiles.
- **L2** The lead starts by 15 tiles: FS − P_C interval above 0 on ≥ 4 of 5 at 15.
- **L3** At 10, 15, 50 and 100 the fused model is within 2.0 of the best of tuned and network alone on ≥ 4 of 5.
- **L4 ⭐** At 200 tiles FD − FS > 0 with its interval above 0 on ≥ 3 of 5.
- **L5** At 25 tiles FD is not worse: FD − FS ≥ −0.5 on ≥ 4 of 5.
- **L6** FS rises with the budget: FS(n) − FS(previous n) ≥ −0.5 at every step, on ≥ 4 of 5.
- **X1 ⭐** LoveDA regions, 25 tiles: FS − P_C ≥ +1.0 with its interval above 0.
- **X2** LoveDA regions: FS − P_A interval above 0 at 25 and at 200.
- **X3** Labels from another region are worth less: FS − P_A at 25 is below the random-split value (+4.73).
- **T1** Textual inversion's gain over its zero-label score at 25, averaged over three support draws, is within
  1.0 of the recorded single draw on ≥ 2 of 3 datasets.
- **T2** With three support draws, (FS − P_A) − (H_A − Z_A) at 25 keeps its interval above 0 on ≥ 2 of 3 (R3d gave
  +6.31 / +2.32 / +1.41).

My expectation, stated so it can be wrong: L1 ✅, L2 ✅, L3 ✅, L4 ⛔ (FD over-trusts the full network), L5 ✅,
L6 ✅; X1 ✅ narrowly, X2 ✅, X3 ✅; T1 ✅, T2 ✅ with Vaihingen the narrowest.

## 6. Branches

- L1 ⛔: the recommendation names the budgets where fusion leads instead of "from 25 tiles".
- L4 ✅: the paper recommends deploying the full-pool network with the out-of-fold fit; ⛔: halves stay the rule,
  and FD is reported as a failed suggestion. No refit of alpha for FD is tried on these tiles.
- X1 ⛔: the paper states that with labels from another LoveDA region the fused model does not beat tuning, and the
  recommendation adds "label tiles of the region to be mapped".
- T2 ⛔ on a dataset: the textual-inversion comparison names it as not distinguishable.
- G-rep fails: the run stops; nothing is claimed from those networks.

## 7. Cost (estimated from part K's measured training times: 3.2 / 12 / 12 / 12.6 / 21.3 min per network on
DLRSD / Potsdam / Vaihingen / UAVid / LoveDA)

G1 about 70 h (105 cells × 3 networks plus scoring); G3 about 5 h; G2 about 9 h. Total about 84 h. Order: G3, G2,
then G1 by budget (10, 15, 50, 100, then FD at 25, 200, 5), so the cheapest decisions come first.

## 8. Limits

One network seed per half; one fusion rule; G3 regions are connected components of a reassembly, not
georeferenced districts; textual inversion stays at 5 support tiles per class (10 do not fit 16 GB).

## Amendment A2 — part G1 re-opened (19 Nov 2026, after gate G-rep stopped it; before any further G1 score)

**What stopped.** G1 stopped at G-rep on LoveDA draw 1, 25 tiles (19 Nov 05:18): fused 49.66 against Stage C's 52.48
(tolerance 1.0); network alone 51.59 against 51.56. Budgets 10/15/50/100 and 13 of 15 cells at 25 were scored;
LoveDA draws 1–2 at 25 and all of 200 and 5 (L4, L5 and G-rep there) were not.

**Cause (`scripts/g1_rep_diag.py`, `results/label_curve/g1_rep_diag.json`; CPU, descriptive, written before this
amendment).** The gate design, not the networks and not the code:
- the fusion objective on the calibration pixels reproduces Stage C at every alpha within 0.04 (run 52.91 54.69 54.68
  54.68 53.70 52.12; Stage C 52.91 54.67 54.70 54.68 53.64 52.13). Alpha 0.25 and 0.5 are tied (margins 0.01–0.03);
  Stage C chose 0.5, this run 0.25;
- on the 300 evaluation tiles with this run's networks: fused at alpha 0.25 49.63 (the CPU path reproduces the
  logged 49.66), at Stage C's alpha 0.5 **52.66 vs Stage C 52.48 (|diff| 0.18)**; network alone 51.60. Fused by
  alpha: 0: 46.25, 0.25: 49.63, 0.5: 52.66, 1: 52.95, 2: 53.38, 4: 52.93;
- G-rep compared fused scores, which include the alpha choice; a near-tie flips alpha under the GPU training noise
  that G-rep tolerates, and the flip alone moved the score by 3.0. Of 74 G1 fits, 4 had a best − runner-up margin
  ≤ 0.05.

**Change (only this).**
- **G-rep′** (replaces G-rep at 5, 25, 200): the fused score computed with this run's fit *at Stage C's recorded
  alpha* is within 1.0 of Stage C's FS, per dataset and draw. This tests what G-rep was meant to test (the retrained
  networks reproduce Stage C). The original comparison (fused at this run's own alpha vs Stage C) is still logged
  and reported, with both alphas.
- Arms, fits and predictions are unchanged: FS and FD use this run's own fitted alpha, as pre-registered (L4, L5).
- The LoveDA draw-1 networks already trained are reused (the runner skips trained networks); G1 resumes with
  budgets 25 (LoveDA draws 1, 2), 200, 5.
- Descriptive, reported with the scorecard: the alpha selection is fragile on LoveDA at 25 tiles (calibration
  objective flat over 0.25–1, evaluation 49.6–53.0 over the same range). The paper states the fused score's
  sensitivity to the alpha fit at small budgets.
- If G-rep′ fails anywhere, the part stops again and the cause is found before anything else changes.

Cost: about 30 GPU-hours (25 cells × 3 networks plus scoring), after the T10 re-open; the CPR-SAM3 audit follows.
