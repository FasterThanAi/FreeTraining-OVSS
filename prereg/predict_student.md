# Pre-registration: does a trained student add evidence beyond the calibrated teacher? (Idea 3)

**Written 6 Oct 2026, BEFORE `scripts/student_distill.py` has run on any real data.** `git log` is the timestamp. This file is not edited afterwards; the outcome is appended below a rule.

## The question

Everything that reshapes the training-free pipeline's **decision** works (per-class τ and scale). Everything that reshapes its **evidence** has failed. Three label-free routes to the decision are closed (`AGREEMENT_RESULTS.md`).

After both levers, Potsdam and Vaihingen lose mostly to one confusion: grass↔tree, worth +7.96 / +6.59 peeking. SAM 3's scores separate that pair at AUC 0.83 only. So further gain needs new evidence.

The cheapest new evidence is a small network trained on the target imagery. Two questions:

1. **PL — label-free distillation.** Does a student trained on the calibrated teacher's own decisions add anything once fused with the teacher, under EQUAL calibration?
2. **SUP — the reviewer's question.** "Why not just train a segmenter on the 200 tiles you label anyway?" Are those 200 tiles worth more as training data than as calibration?

## Protocol, fixed now

- **One command:** `scripts/run_student.sh`. ResNet-18 (ImageNet) + light FPN, 2000 iterations, batch 8, 512 crops, AdamW 3e-4 poly, flips/rot90, bf16. Seeds 0 and 1. Calibration split seed 0, 200 tiles. 10,000 calibration pixels per tile for fitting.
- **Datasets:**

| dataset | teacher cache | calibration tiles | evaluation tiles |
|---|---|---|---|
| Potsdam | `potsdam_full` | 200 of the 2016 | the other 1816 |
| Vaihingen | val + train caches | 200 of the 344 train tiles | all 398 val |
| LoveDA | `loveda_full_all` | 200 of the 1669 | the other 1469 |

- **Pseudo-labels (PL):**
  - source: the teacher's rung-C decision, with `(w, τ)` fitted on the 200 calibration tiles;
  - pixels the threshold discards are IGNORED;
  - pool: every tile, transductive. Only imagery is used, as in deployment.
- **SUP:** cross-fitted. Two students, each trained on 100 of the 200 calibration tiles and scored on the other 100. Averaged on evaluation tiles.
- **Fusion:** argmax of `log s + log w + α·log p_student`, threshold on the raw teacher score. α is chosen from {0, 0.25, 0.5, 1, 2, 4} with `(w, τ)` refit on the calibration tiles; α = 0 is the teacher exactly.
- **Arms**, on the evaluation tiles, land cover (catch-all-excluded mIoU) with full mIoU beside it:
  - **A** teacher, published τ
  - **C** teacher with both levers
  - **FP** C fused with the PL student
  - **FS** C fused with the SUP student
  - **SP** PL student alone
  - **SS** SUP student alone
- **Synthetic check** (`scripts/test_student_distill.py`): teacher confuses two colour-separable classes on 30% of regions; FP and FS recover them (C 80.9 → 99.98).

## Predictions

| | prediction |
|---|---|
| D0 *(gate)* | C − A > 0 on land cover on all 3 datasets (the harness reproduces the method) |
| **D1** ⭐ *label-free distillation* | FP − C ≥ **+0.5** land cover, both seeds positive, on **≥ 2 of 3** datasets |
| **D2** ⭐ *labels as training data* | FS − C ≥ **+0.5**, both seeds positive, on **≥ 2 of 3** |
| D3 | The SUP student alone is below C on ≥ 2 of 3 (200 tiles do not train a better segmenter than the calibrated teacher) |
| D4 | Where FP − C ≥ +0.5 on Potsdam or Vaihingen, ≥ 50% of the real-class IoU gain is `grass` + `tree` |
| D5 | The PL student alone is below C on ≥ 2 of 3 (a student does not surpass its calibrated teacher) |

Point expectation: D1 holds on 1 of 3, most likely Vaihingen, where IRRG colour separates the greens that SAM 3 confuses. D2 holds on 2 of 3.

## Branches, decided now

| outcome | reading |
|---|---|
| D0 ⛔ | stop; the harness is wrong |
| **D1 ✅** | ⭐ Calibrate-then-distill. Label-free distillation adds evidence that equal calibration does not absorb. Next: a literature check against SAM-pseudo-label self-training (SAMST, ST-SAM) and an end-to-end deployment run |
| D1 ⛔, D2 ✅ | The 200 tiles are worth more as training data than as calibration. Concede in the paper's framing and report the combined rule; no label-free claim |
| D1 ⛔, D2 ⛔ | At this budget the 200-tile calibration is the best use of labels, and a student adds nothing on top. That strengthens the training-free claim, closing with the student as a measured negative. No second architecture, no longer schedule |

⛔ **Not allowed after seeing a result:**
- changing the architecture, iterations, lr, augmentation or seeds;
- changing the α grid, the calibration split or the pseudo-label rule;
- dropping a dataset;
- picking the metric (land cover is fixed here).

## Known limits, stated now

- One student architecture and one schedule. A larger student or a longer run could do better. A null here bounds this budget, not training in general.
- The PL student is transductive: it trains on the evaluation tiles' imagery, never their labels. That is the deployment setting.
- On LoveDA the teacher's discards (the dominant error there) are ignored, so the PL student rarely learns `background`.

---

## Outcome — 7 Oct 2026 (3 datasets × 2 seeds)

Land cover; Δ is against C (teacher with both levers); in brackets, seeds with Δ > 0.

| dataset | A | C | FP *(PL fused)* | FS *(SUP fused)* | SP *(PL alone)* | SS *(SUP alone)* | PL coverage / accuracy |
|---|---|---|---|---|---|---|---|
| Potsdam | 65.90 | 72.73 | +4.30 (2/2) | +8.76 (2/2) | +3.91 (2/2) | +8.71 (2/2) | 96.0% / 83.7% |
| Vaihingen | 71.62 | 73.73 | +2.90 (2/2) | +7.00 (2/2) | +0.88 (2/2) | +4.26 (2/2) | 96.5% / 87.4% |
| LoveDA | 47.73 | 50.20 | +1.91 (2/2) | +10.40 (2/2) | −2.04 (0/2) | +9.35 (2/2) | 64.1% / 65.8% |

| | prediction | measured | |
|---|---|---|---|
| D0 | C − A > 0 on all 3 | +6.83 / +2.10 / +2.46 | ✅ |
| **D1** | FP − C ≥ +0.5, both seeds, on ≥ 2 of 3 | **3 of 3** | ✅ |
| **D2** | FS − C ≥ +0.5, both seeds, on ≥ 2 of 3 | **3 of 3**, and 2–5× larger than FP | ✅ |
| D3 | SUP student alone below C on ≥ 2 of 3 | **0 of 3**: +8.71, +4.26, +9.35 above C | ⛔ |
| D4 | grass + tree ≥ 50% of FP's real-class gain | Potsdam 64% ✅, Vaihingen 46% ⛔ | ⛔ |
| D5 | PL student alone below C on ≥ 2 of 3 | 1 of 3 (LoveDA only) | ⛔ |

**Branch fired: D1 ✅.** But D2 also holds and is far larger, a combination the branch table did not name. That is a gap, recorded here.

⚠️ **Not interpreted yet.** On Potsdam the 200 labelled tiles are random crops of the same 14 scenes as the evaluation tiles. On LoveDA they may be too. A student can memorise neighbouring tiles; a 2N-parameter calibration cannot. That is the UAVid leak, which was worth +0.54 and two folds. Vaihingen is clean by construction: calibration tiles come from train areas, evaluation from val areas. A group-disjoint re-run is pre-registered separately in `prereg/predict_student_groups.md`. This check was added after seeing the result, and is stated as such.
