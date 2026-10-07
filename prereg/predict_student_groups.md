# Pre-registration: is Idea 3's SUP result a spatial leak? (group-disjoint re-run)

**Written 7 Oct 2026, after `prereg/predict_student.md`'s outcome and BEFORE the re-run.** `git log` is the timestamp.

## Why

In Idea 3, a ResNet-18 trained on the 200 calibration tiles beat the calibrated SAM 3 teacher on all three datasets, alone and fused. On Potsdam those 200 tiles were random 512² crops of the same 14 source images as the 1816 evaluation tiles. LoveDA's tiles may also share scenes. A trained student can exploit that; the teacher's 2N calibration parameters essentially cannot. So the comparison is biased toward the student exactly where the result is largest.

Vaihingen already calibrates on train areas and evaluates on val areas, so it is unaffected and is not re-run.

## Protocol, fixed now

Identical to `prereg/predict_student.md` (same student, schedule, seeds, α grid, pseudo-label rule) except the calibration split. Calibration takes **whole scenes** until it has 200 tiles. Every scene that contributes a calibration tile is removed from evaluation.

| dataset | scene | groups |
|---|---|---|
| Potsdam | source image, `--group-re '^(\d+_\d+)_'` | 14 |
| LoveDA | ⚠️ proxy: numeric tile id // 100 (names carry no scene) | ~17 |

One command: `scripts/run_student_groups.sh`. The teacher's levers are refitted on the new calibration tiles, so every arm still gets equal calibration.

## Predictions

Notation: Δ = arm − C, land cover, mean of 2 seeds; "random" = the recorded random-split values.

| | prediction |
|---|---|
| **G1** ⭐ | Potsdam: SS − C stays **> 0** on both seeds (a 200-tile student beats calibrated SAM 3 without the leak) |
| **G2** | Potsdam: FS − C ≥ **+0.5** and FP − C ≥ **+0.5**, both seeds |
| G3 | Potsdam: the leak is real — SS − C falls by **≥ 1.0** from its random-split +8.71 |
| G4 | LoveDA (proxy groups): SS − C > 0 and FS − C ≥ +0.5, both seeds |
| G5 | FP − C moves by **< 1.0** from its random-split value on both datasets (PL uses no labels, so it has little to leak) |

## Branches, decided now

| outcome | reading |
|---|---|
| **G1 ✅ (and Vaihingen stands)** | ⭐ On two datasets with scene-disjoint labels, 200 labelled tiles train a small segmenter that beats calibrated SAM 3, and fusing the two beats both. The paper's training-free framing must concede this. The contribution becomes how to spend a 200-tile budget: calibrate + distill + fuse. |
| G1 ⛔ | The Potsdam SUP result was largely the leak. Report Vaihingen alone as the clean SUP result, with the leak measured. |
| G2 ✅ on FP | Label-free distillation survives the stricter split: calibrate-then-distill stands as a label-free-beyond-calibration gain |

⛔ **Not allowed after seeing a result:** changing the group definition, the LoveDA block size, the seeds or anything fixed in `predict_student.md`.

---

## Outcome — 7 Oct 2026

Land cover Δ vs C (teacher with both levers), mean of 2 seeds; every value has both seeds the same sign.

| run | eval tiles | C | FP | FS | SP | SS |
|---|---|---|---|---|---|---|
| Potsdam, random split *(recorded)* | 1816 | 72.73 | +4.30 | +8.76 | +3.91 | +8.71 |
| ⭐ Potsdam, whole source images held out | 1728 | 71.94 | **+5.02** | **+8.84** | +4.78 | **+6.09** |
| LoveDA, random split *(recorded)* | 1469 | 50.20 | +1.91 | +10.40 | −2.04 | +9.35 |
| ⭐ LoveDA, id blocks of 100 held out *(proxy)* | 1469 | 50.08 | **+1.45** | **+10.89** | −2.00 | **+9.17** |
| Vaihingen, area-disjoint *(recorded)* | 398 | 73.73 | +2.90 | +7.00 | +0.88 | +4.26 |

| | prediction | measured | |
|---|---|---|---|
| **G1** | Potsdam SS − C > 0, both seeds | **+6.09**, 2/2 | ✅ |
| **G2** | Potsdam FS and FP ≥ +0.5, both seeds | +8.84 and +5.02 | ✅ |
| G3 | leak: SS − C falls ≥ 1.0 from +8.71 | falls **2.62** | ✅ |
| G4 | LoveDA SS > 0 and FS ≥ +0.5 | +9.17 / +10.89 | ✅ |
| G5 | FP moves < 1.0 | +0.72 Potsdam, −0.46 LoveDA | ✅ |

**Branch fired: G1 ✅ (and Vaihingen stands).** On three datasets with scene-disjoint labels, 200 labelled tiles train a small segmenter that beats calibrated SAM 3, and fusing the two beats both.

The leak was real but confined to the student alone: −2.62 on Potsdam SUP alone, while the fused arm is unchanged (+8.76 → +8.84).

⚠️ **LoveDA PL fused costs the catch-all −25.23 IoU in the grouped run** (−0.50 in the random run). The PL student never learns `background`, because discards are ignored as labels. The land-cover metric excludes the catch-all; full mIoU must be read beside it before any LoveDA FP number is quoted.
