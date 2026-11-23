# Pre-registration: what carries the fused fine-tune's gain (fine-tuned SAM 3, n = 25)

Written 24 Nov 2026, before any run. Follows `prereg/predict_sam3_finetune.md` (P1 and amendment A1, scored).
Script `scripts/sam3ft_ens.py`; runner `scripts/run_sam3ft_ens.sh`; results `results/sam3ft/` (`ens_*`).

## 1. Why

Amendment A1 found FTS (fine-tuned halves fused with cross-fitted students) above FT (one fine-tune on all 25 tiles)
on 3 of 5 datasets, and FTh (the halves, no network) above FT on UAVid (+1.92 [+1.21, +2.25]). FTh differs from FT
in four ways at once:
1. **two copies averaged** (an ensemble) instead of one;
2. **a per-class scale** before the argmax (FTh is the α = 0 option of Stage C's rule: scale + τ); FT has τ only;
3. **half the tiles** per copy;
4. **cross-fitted calibration**: FTh's scale and τ are fitted on pixels its copies did not train on; FT's τ is
   fitted on its own training tiles.

The paper cannot say what the fused fine-tune's gain is, or recommend it, until these are separated. Point 2 is also
a fairness question for P1: FS (the fused published model) has scale + τ, FT has τ only. A reviewer can ask whether
FT lost to FS only for lack of the scale.

**Why not the other way:**
- *Re-run A1 with full-tile copies*: their scores on the calibration pixels are in-sample, which biases α (the reason
  for cross-fitting, `docs/DECISIONS.md` C7, C13). This control does not fuse; it measures 1-3 with full-tile copies.
- *Separate 3 from 4*: impossible without extra labelled tiles held out from both copies; they stay one term,
  stated as such.
- *Retrain copy 1*: GPU training is not bit-reproducible (T10, G1). Copy 1 is the phase-1 fine-tune, reloaded from
  its saved weights (bf16), so FT itself is the reference.
- *Other budgets*: weights were saved only at n = 25 (phase 1, `--save-weights`). Other budgets would need new
  fine-tunes (out of scope here; a limitation).

**Closed results that predict failure** (CLAUDE.md rule):
- Training noise was about ±0.5 for learned prompts at 200 tiles (Stage B): if fine-tuning noise is that small, an
  ensemble of two copies gains little (against E2).
- On published SAM 3 the scale gains on 4 of 5 datasets (lever 2), not Vaihingen; there is no result for a
  fine-tuned model.
Neither predicts E1's failure directly.

## 2. Design (per dataset and recorded draw d, n = 25, phase 1's tiles)

- **Copy 1**: the phase-1 FT weights, `W_<ds>_d<d>_n25.pt`, loaded into the trained modules.
- **Copy 2**: a new fine-tune on the same 25 tiles, the same recipe and steps (250), seed 9500 + 100 d.
- Both copies score the 25 calibration tiles and the EV300 tiles (UAVid: 70), through the published segmentor.
- **Fits, all in-sample on the 25 tiles (as FT's):**
  - τ only: Stage B's histogram fit (`pc.fit`), as phase 1;
  - scale + τ: Stage C's α = 0 rule (`student_distill.fit_rule`, α = 0) on Stage C's calibration pixels (same
    generator `[0, d, 25, 17]`, 10,000 px per tile) as FTh. These are the pixels A1 used, now scored in-sample.

**Arms** (EV tiles, land-cover mIoU; full mIoU also reported):

| arm | scores | fit |
|---|---|---|
| FT1 | copy 1 | τ only (must reproduce FT: gate G-W) |
| FT2 | copy 2 | τ only |
| FTm | mean of copies 1, 2 | τ only |
| FT1C | copy 1 | scale + τ |
| FTmC | mean of copies 1, 2 | scale + τ |

Recorded: FT (phase 1, `F_*_n25.npz`), FTh and FTS (A1, `FTS_*_n25.npz`), FS (Stage C).

Decomposition: FTh − FT = (FTm − FT1) [ensemble] + (FTmC − FTm) [scale] + (FTh − FTmC) [half tiles + cross-fitted
calibration], with FT1 ≈ FT by G-W.

## 3. Gates (hard stops)

- **G-init / G-restore**: as phase 1 (published weights reproduce the record; restored bit for bit).
- **G-W**: FT1 within 0.30 land-cover of phase-1 FT on every draw. The weights were saved in bf16, so exact equality
  is not expected; a larger gap means the reload or the scoring path changed. The gap is recorded.
- **G-loss**: copy 2's loss falls.
- **G-sub**: calibration tiles equal phase 1's; evaluation tiles equal phase 1's and A1's.
- **G-gt**: score and label shapes agree.

## 4. Predictions (scene-bootstrap intervals, draw-paired, mean of three draws)

| id | prediction | bar |
|---|---|---|
| E1 ⭐ | Full-tile copies explain UAVid's FTh − FT: FTmC − FT1 on UAVid ≥ +1.5 (most of +1.92), interval > 0 | UAVid only |
| E2 | The ensemble adds: FTm − FT1 > 0 with interval > 0 on ≥ 3 of 5 | 3 of 5 |
| E3 | The scale adds to a fine-tune: FT1C − FT1 > 0 with interval > 0 on ≥ 3 of 5 | 3 of 5 |
| E4 | Half tiles + cross-fitted calibration cost on LoveDA and Potsdam: FTmC − FTh ≥ +1.0, interval > 0, on both | 2 of 2 |
| E5 | Fine-tune seed spread is small: mean over draws of abs(FT2 − FT1) ≤ 1.0 on ≥ 4 of 5 | 4 of 5 |
| E6 | P1's order survives the scale: FS − FT1C < 0 with interval < 0 on ≥ 3 of 5 | 3 of 5 |

## 5. Branches

- **E1 ✅**: UAVid's FTh − FT is averaging and/or scale, not cross-fitting. The paper says so and reports FTS − FT
  as "network plus averaging"; E2/E3 say which.
- **E1 ⛔**: the residual (half tiles + cross-fitted calibration) carries it. In-sample calibration of the fine-tune
  is then suspect: stated as a limitation of FT at every budget.
- **E3 ✅**: the levers still add after fine-tuning. The paper adds FT1C as the fine-tuned baseline at n = 25, and
  states that other budgets have FT with τ only (no saved weights).
- **E6 ⛔**: P1's F1 failure (FS below FT) depended on FT lacking the scale; the paper rewrites that comparison.
- **E5 ⛔**: one fine-tune per draw is not enough; seed spread enters every FT comparison as a stated limitation.

## 6. Cost

Per draw: one fine-tune (250 steps, about 2.2-2.4 s/step) plus 2 × (25 + 300) scoring passes (UAVid 70). About
20-30 min per draw, about 6-7 GPU-hours for 15 draws. It runs after `run_sam3_finetune.sh` ends (one GPU job).

## 7. Limits stated now

- n = 25 only; one extra seed per draw.
- In-sample fits throughout (as FT); points 3 and 4 of §1 stay one term.
- FTmC is not a method we recommend; it is a control.

No arm, fit, gate, bar or seed is changed after the run. A failed prediction is reported as failed.
