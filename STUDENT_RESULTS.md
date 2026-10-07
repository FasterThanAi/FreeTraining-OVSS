# Idea 3 — a trained student against the calibrated teacher

**7 Oct 2026.** Pre-registered in `prereg/predict_student.md` (`208d1aa`). Script `scripts/student_distill.py`, runner `scripts/run_student.sh`.

## What was run

- **Teacher:** SAM 3 (SegEarth-OV3) with both levers fitted on 200 labelled tiles (arm C).
- **Students:** ResNet-18 + light FPN, 2000 iterations, 2 seeds.
  - **PL** — trained on the teacher's calibrated decisions over every tile. No new labels.
  - **SUP** — trained on the 200 calibration tiles, cross-fitted in halves.
- **Fusion:** at the argmax, `log s + log w + α·log p`, refit on the same 200 tiles, with α = 0 (the teacher) always available.

## Result (land cover, Δ vs C, mean of 2 seeds; every Δ has both seeds the same sign)

| dataset | C | FP *(PL fused)* | FS *(SUP fused)* | PL alone | SUP alone |
|---|---|---|---|---|---|
| Potsdam ⚠️ | 72.73 | +4.30 | +8.76 | +3.91 | +8.71 |
| ⭐ Vaihingen *(area-disjoint)* | 73.73 | **+2.90** | **+7.00** | +0.88 | **+4.26** |
| LoveDA ⚠️ | 50.20 | +1.91 | +10.40 | −2.04 | +9.35 |

Pseudo-labels: coverage / accuracy 96.0% / 83.7% (Potsdam), 96.5% / 87.4% (Vaihingen), 64.1% / 65.8% (LoveDA).

Per-class Δ IoU, fused arms:

| dataset | arm | road | building | low vegetation | tree | car | catch-all |
|---|---|---|---|---|---|---|---|
| Potsdam | FP | +3.16 | +1.73 | +6.29 | +7.52 | +2.79 | −1.05 |
| Potsdam | FS | +6.18 | +3.22 | +12.14 | +15.07 | +7.18 | +0.47 |
| Vaihingen | FP | +3.05 | +0.52 | +5.60 | +1.13 | +4.19 | +2.98 |
| Vaihingen | FS | +7.62 | +2.99 | +14.79 | +6.50 | +3.09 | +18.64 |

LoveDA FP: every real class gains (`barren` +4.39, `forest` +2.04, `water` +1.82, `road` +1.31, `building` +1.02, `agricultural` +0.89); the catch-all loses 0.50.

LoveDA FS: `agricultural` +16.91, `forest` +13.88, `barren` +11.37, `water` +10.93, `road` +6.87, `building` +2.45; catch-all +11.95.

Predictions: D0 ✅, **D1 ✅ 3/3**, **D2 ✅ 3/3**, D3 ⛔ 0/3, D4 ⛔ (Potsdam 64%, Vaihingen 46%), D5 ⛔ 1/3.

## Reading

1. ⭐ **Label-free distillation pays under equal calibration on all three datasets** (+1.91 to +4.30), both seeds each. It is the first evidence-side change in the project to beat both levers. Calibrate-then-distill uses only the 200 tiles the levers already need.
2. ⭐⭐ **The 200 labelled tiles are worth more as training data than as calibration.** A ResNet-18 trained on them alone beats calibrated SAM 3 on all three datasets (+4.26 to +9.35). Fusing the two is best everywhere (+7.00 to +10.40). This contradicts the paper's implicit assumption that a 200-tile budget is best spent calibrating a training-free model.
3. ⚠️ **Not yet quotable for Potsdam and LoveDA.** Their calibration tiles were random crops of the same scenes as the evaluation tiles, which a trained student can exploit. **Vaihingen is clean** (train areas vs val areas) and already shows SUP alone +4.26 and fused +7.00. The scene-disjoint re-run is pre-registered in `prereg/predict_student_groups.md`.
4. The fusion weight is never 0. The fit always keeps the student (α 1–4), so the teacher-only fallback is never chosen.

## ✅ The leak check — it survives scene-disjoint labels (`prereg/predict_student_groups.md`, 5/5 predictions held)

| land cover, Δ vs C | FP | FS | SP | SS | FS − SS |
|---|---|---|---|---|---|
| ⭐ Potsdam, whole source images held out (C 71.94) | **+5.02** | **+8.84** | +4.78 | **+6.09** | +2.75 |
| ⭐ Vaihingen, area-disjoint (C 73.73) | **+2.90** | **+7.00** | +0.88 | **+4.26** | +2.74 |
| ⭐ LoveDA, id blocks held out, proxy (C 50.08) | **+1.45** | **+10.89** | −2.00 | **+9.17** | +1.72 |

- The leak was real but **only for the student alone**: Potsdam SUP alone +8.71 → +6.09. The fused arm did not move (+8.76 → +8.84).
- ⭐⭐ **On three datasets with scene-disjoint labels, 200 labelled tiles train a ResNet-18 that beats calibrated SAM 3 (+4.26 to +9.17), and fusing them beats both.** SAM 3 still adds +1.7 to +2.8 on top of the student.
- ⭐ **Label-free distillation (FP) also survives: +1.45 to +5.02**, with no labels beyond the 200 the levers use.
- ⚠️ LoveDA FP costs the catch-all −25.23 IoU in the grouped run, because the PL student never learns `background`. Read full mIoU before quoting any LoveDA FP number.

## Status

⏳ **Break-even budget:** at what N do the two cross? `prereg/predict_student_curve.md`, `scripts/run_student_curve.sh` (N = 25, 50, 100).
