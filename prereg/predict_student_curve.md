# Pre-registration: the break-even labelled budget — when does a trained student beat calibrated SAM 3?

**Written 7 Oct 2026, after `predict_student_groups.md`'s outcome and BEFORE the curve is run.** `git log` is the timestamp.

## Why

At 200 labelled tiles, scene-disjoint, a ResNet-18 trained on them beats calibrated SAM 3 on all three datasets: SUP alone +6.09 / +4.26 / +9.17. Fusing the two beats both, by +1.7 to +2.8 over the student.

The useful number for the field is the **break-even budget**: below how many labelled tiles is the training-free pipeline still the better use of labels?

## Protocol, fixed now

`scripts/run_student_curve.sh` runs `student_distill.py --skip-pl` (SUP students only; teacher levers refit on the same tiles) at **N = 25, 50, 100** labelled tiles. The 200 point is the recorded grouped/area-disjoint run. Everything else is as in `predict_student.md`: 2 seeds, 2000 iterations, the same α grid, cross-fitted halves.

| dataset | split |
|---|---|
| Potsdam | whole source images (`--group-re '^(\d+_\d+)_'`) |
| LoveDA | id blocks of 100 (proxy) |
| Vaihingen | N of the 344 train-area tiles; evaluation on all 398 val tiles |

## Predictions

| | prediction |
|---|---|
| **K1** ⭐ | At **N = 25**, SS − C < 0 on **≥ 2 of 3** datasets (with very few labels the calibrated training-free model wins) |
| **K2** ⭐ | At **N = 100**, SS − C > 0, both seeds, on **≥ 2 of 3** (the break-even budget is below 100 tiles) |
| K3 | FS − C ≥ +0.5, both seeds, at every N ≥ 50 on all 3 datasets (fusion pays wherever the student is half-decent) |
| K4 | SAM 3's added value over the student, FS − SS, is larger at N = 25 than at N = 200 on ≥ 2 of 3 |

## Branches, decided now

| outcome | reading |
|---|---|
| K1 ✅, K2 ✅ | ⭐ A break-even budget between 25 and 100 tiles. Below it, calibrate the training-free model. Above it, train a small student and fuse. Report the crossover per dataset as the paper's practical rule |
| K1 ⛔ | The training-free pipeline is dominated even at 25 labelled tiles. The paper leads with the fused few-shot result, and training-free calibration is the low-budget baseline |
| K2 ⛔ | The student needs more than 100 tiles. The crossover lies between 100 and 200; report it |
| K4 ⛔ | SAM 3's contribution in the fusion does not grow as labels shrink. State it |

⛔ **Not allowed after seeing a result:** adding or dropping a budget, changing the split, the student, the schedule or the seeds.

---

## Outcome — 7 Oct 2026

Land cover; Δ vs C at the same budget; 2 seeds; in brackets, seeds above C. N = 200 is the recorded scene-disjoint run.

| N | Potsdam SS | Potsdam FS | Vaihingen SS | Vaihingen FS | LoveDA SS | LoveDA FS |
|---|---|---|---|---|---|---|
| 25 | +0.59 (2/2) | +6.25 | −2.35 (0/2) | +2.89 | −21.28 (0/2) | +0.00 *(α = 0)* |
| 50 | −0.35 (0/2) | +6.10 | −0.98 (0/2) | +4.51 | −10.50 (0/2) | +3.60 |
| 100 | +3.05 (2/2) | +7.83 | +1.81 (2/2) | +5.66 | −6.31 (0/2) | +3.59 |
| 200 | +6.09 (2/2) | +8.84 | +4.26 (2/2) | +7.00 | +9.17 (2/2) | +10.89 |

FS − SS (SAM 3's added value over the student), N = 25 → 200:
- Potsdam: +5.66 → +2.75
- Vaihingen: +5.24 → +2.74
- LoveDA: +21.28 → +1.72

| | prediction | measured | |
|---|---|---|---|
| **K1** | SS − C < 0 at N = 25 on ≥ 2 of 3 | Vaihingen, LoveDA (Potsdam +0.59) | ✅ |
| **K2** | SS − C > 0 at N = 100, both seeds, on ≥ 2 of 3 | Potsdam, Vaihingen (LoveDA −6.31) | ✅ |
| K3 | FS − C ≥ +0.5, both seeds, at every N ≥ 50, all 3 | all 9 cells | ✅ |
| K4 | FS − SS larger at 25 than at 200 on ≥ 2 of 3 | 3 of 3 | ✅ |

**Branch fired: K1 ✅, K2 ✅.** The break-even budget for the student alone lies between 25 and 100 tiles on Potsdam and Vaihingen. On LoveDA it lies between 100 and 200.

⭐ **The fused rule is never below the calibrated teacher at any budget.** At LoveDA N = 25 the fit chose α = 0 and fell back to SAM 3 exactly.

⚠️ **Three readings that must travel with the curve:**
1. **SUP students are cross-fitted, so each trains on N/2 tiles.** The student-alone curve is pessimistic about what N tiles buy a single deployed student. The fused arm is what a deployment would use.
2. **LoveDA is non-monotone in tiles because it is monotone in scenes.** At N = 100 the 100 tiles come from one id block (block 27), so one region; N = 200 spans two. The jump from −6.31 to +9.17 is scene diversity, not tile count. Potsdam's N = 100 is also one source image yet stays positive, consistent with Potsdam's 14 images being far more alike than LoveDA's urban and rural regions.
3. The 200 point uses the recorded grouped runs (different calibration groups from the N = 100 run), so adjacent rows do not share tiles.
