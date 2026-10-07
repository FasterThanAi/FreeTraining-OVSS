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
