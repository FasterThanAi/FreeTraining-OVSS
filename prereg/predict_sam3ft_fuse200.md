# Pre-registration: fine-tuned SAM 3 fused with the student at 200 tiles (FTS, n = 200)

Written 24 Nov 2026, before any FTS run at 200 tiles. Approved by the user on 24 Nov ("yes complete the 35-40 hr run").
Follows `prereg/predict_sam3_finetune.md` (P1, amendment A1 at n = 25, scored `bd0b5ed`).
Script `scripts/sam3ft_f200.py`; runner `scripts/run_sam3ft_f200.sh`; results `results/sam3ft/` (`*_f200*`).

**What was known when this was written** (so a reader can judge the predictions):
- A1 at 25 tiles: FTS − FS +1.07 to +4.42 on 5 of 5 (intervals > 0); FTS − FT > 0 on 3 of 5; halving costs FT 2.3-2.8
  on LoveDA and Potsdam.
- Phase P2 FT at 200 tiles on LoveDA, Potsdam and Vaihingen (plain means of three draws, no interval): FT − FS −1.38 /
  +0.53 / +0.34. UAVid and DLRSD at 200 were not yet scored. No FTS at 200 existed.

## 1. Why

The paper's recommendation at 25 tiles is now "fine-tune SAM 3 and fuse it with the cross-fitted student" (A1).
The phases show the fine-tune's lead over the fused published model shrinking with budget (LoveDA +2.57 at 5 tiles,
−1.38 at 200). Whether the recommendation holds at 200 tiles, or reverses to the fused published model, is unknown,
and a recommendation tested at one budget is what review rule 1 (the label curve) forbids.

**Why not the other way:**
- *Report FT at 200 only*: FT at 200 is not the recommended method; the reader would not know whether fusing still
  adds at 200, where the student alone is strong (Stage C SS at 200: 78.9 Potsdam, 72.2 DLRSD).
- *One full-tile FT fused with cross-fitted students*: its scores on the calibration pixels are in-sample, which biases
  α toward the fine-tune (`docs/DECISIONS.md` C7, C13). Cross-fitting on both sides is A1's design, kept here.
- *Fewer datasets or draws to save GPU*: the label curve and A1 use 5 datasets × 3 draws; the same intervals are needed.
- *n = 5*: at 5 tiles each half has 2-3 tiles; Stage C's halves at 5 are already fragile (FS at 5 never clearly above
  the levers). Left out (a limitation), the user approved the 200-tile run.
- *Steps per half*: each half gets the full budget's step count (1000), as each half got 250 at n = 25 in A1. The
  alternative (500, scaled by tiles) would mix a schedule change with the budget change.

**Closed results that predict failure** (CLAUDE.md rule):
1. At 200 tiles FT is level with or below FS (P2: −1.38 / +0.53 / +0.34), so FTS must gain more from the student than
   FS does. At 25, FT led FS by 0.9-2.1 before fusing.
2. At 200 the student carries most of FS (Stage C: SS within 1.7 of FS on Potsdam, above FS on DLRSD), so the scores
   it is fused with matter less.
3. Halving cost 2.3-2.8 on LoveDA and Potsdam at 25 (A1-3).
Three closed results predict a small or no B1 effect. **What is different:** each half now has 100 tiles, so halving
should cost less (B4), and the run is a measurement the recommendation needs whichever way it goes. The primary
prediction is written in the direction we expect, with that risk stated.

## 2. Design (per dataset and recorded draw d, n = 200)

A1's design with n = 200, nothing else changed:
- **Students**: SegFormer-B2 on each half of Stage C's 200 tiles (Stage C's halves, recipe, 2000 iterations, seeds
  `sc.student_seed(d, 200, part)`), retrained.
- **FT halves**: SAM 3 fine-tuned on each half (100 tiles), P1's recipe and objective, 1000 steps (unit `n200`'s
  step count), seeds 9000 + 100 d + 50 + {a: 0, b: 1} (distinct from A1's).
- **Fit**: Stage C's fusion rule (α grid 0, 0.25, 0.5, 1, 2, 4; scale w and τ) on Stage C's calibration pixels
  (generator `[0, d, 200, 17]`, 10,000 px per tile), every tile scored by the FT copy and student that did not see it.
- **Test**: mean of the two FT copies' scores; mean of the two students' probabilities; EV300 tiles (UAVid 70).

**Arms**: FTS (fused), FTh (the α = 0 option: halves with scale + τ, no network), FSr (published scores with the
retrained students). Recorded: FT (phase P2, `F_<ds>_d<d>_n200.npz`), FS, SS, P_C (Stage C, n = 200).

## 3. Gates (hard stops)

- **G-init / G-restore**: published weights reproduce the record on 5 tiles; restored bit for bit after each copy.
- **G-sub**: halves equal Stage C's at 200; evaluation tiles equal Stage C's and P2's.
- **G-loss**: each FT half's loss falls.
- **G-rep′**: FSr at Stage C's recorded α within 1.0 of Stage C's FS (as A1 and G1).
- **G-gt**: score and label shapes agree.
- **Budget**: the runner stops and prints ASK_USER if it passes 45 GPU-hours.

## 4. Predictions (land-cover mIoU, mean of three draws, scene-bootstrap intervals, draw-paired)

| id | prediction | bar |
|---|---|---|
| B1 ⭐ | The 25-tile recommendation holds at 200: FTS − FS > 0 with interval > 0 | ≥ 3 of 5 |
| B2 | The student adds to fine-tuned SAM 3 at 200: FTS − FT > 0 with interval > 0 | ≥ 3 of 5 |
| B3 | Fusing beats the student alone: FTS − SS > 0 with interval > 0 | ≥ 3 of 5 |
| B4 | Halving costs less at 200 than at 25: FT − FTh at 200 below A1's FT − FTh at 25 | ≥ 3 of 5 |
| B5 | B1 in full mIoU: FTS − FS > 0 with interval > 0 | ≥ 3 of 5 |

## 5. Branches

- **B1 ✅**: the recommendation is "fine-tune and fuse" at 25 and 200 tiles; the paper's label curve shows FTS at both.
- **B1 ⛔**: the recommendation depends on budget: fine-tune and fuse at 25, the fused published model (or whichever
  arm leads at 200) at 200. The paper states the crossover and does not generalise A1.
- **B2 ⛔**: at 200 the student adds nothing to the fine-tune; fine-tuning alone is the 200-tile baseline.
- **B5 ⛔ with B1 ✅**: stated with the per-class table (catch-all), as for Potsdam at 25.

## 6. Cost

A1 took about 12 GPU-hours at n = 25. At 200 the FT halves train 4× longer (2 × 1000 steps, ~1.35 s/step) and score
175 more calibration tiles. Estimate 22-30 GPU-hours; budget stop at 45 h. Runs after the ensemble control.

## 7. Limits stated now

- n = 200 only (no 5, 50, 100); one fine-tune seed per half; Stage C's single student recipe.
- In-sample FT at 200 (P2) is the comparison arm; its τ is fitted on its own training tiles (C12).

No arm, fit, gate, bar or seed is changed after the run. A failed prediction is reported as failed.
