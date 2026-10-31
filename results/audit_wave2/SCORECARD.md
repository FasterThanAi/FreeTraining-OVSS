# Audit wave 2 — scorecard (prereg/predict_audit_wave2.md)

## RSCLIP − SegEarth-OV (land cover)

| dataset | A (all tiles) | 95% | C (equal calibration) | 95% | survives | lever 1, RSCLIP / SegEarth-OV |
|---|---|---|---|---|---|---|
| loveda | +0.95 | [+0.77, +1.13] | -0.88 | [-1.11, -0.65] | — | 4.15 / 4.53 |
| potsdam | +0.57 | [+0.33, +0.81] | +0.11 | [-0.05, +0.27] | — | 2.37 / 2.82 |
| vaihingen | -0.58 | [-0.76, -0.39] | -0.64 | [-0.90, -0.39] | — | 6.38 / 6.35 |
| dlrsd | +0.28 | [-0.12, +0.67] | +0.25 | [-0.28, +0.78] | — | 2.52 / 2.53 |

## CPR-SAM3 − SegEarth-OV3 (land cover)

| dataset | G0-C | CPR-pub full (all) | pub − A | pub − C | cal − C | 95% (cal − C) | survives | cal − pub | trans − disj |
|---|---|---|---|---|---|---|---|---|---|

## Predictions

| | prediction | measured | |
|---|---|---|---|
| R1 ⭐ | RSCLIP lead does not survive C on ≥ 2 of 3 | 3 of 3 | ✅ |
| R2 | \|A\| ≤ 1.5 on all 3 | 3 of 3 | ✅ |
| R3 | LoveDA RSCLIP − RSCLIP-ovvocab at A ≥ +0.3 | 0.73 | ✅ |
| R4 | lever-1 gains within ±1.0 on each | 3 of 3 | ✅ |
| K0 | CPR-pub − A ≥ +1.0 on ≥ 2 of 3 | 0 of 0 | ⏳ 0 of 3 datasets scored |
| K1 ⭐ | CPR-cal − C does not survive on ≥ 2 of 3 | 0 of 0 | ⏳ 0 of 3 datasets scored |
| K2 | CPR-pub − C does not survive on ≥ 2 of 3 | 0 of 0 | ⏳ 0 of 3 datasets scored |
| K3 | CPR-cal − CPR-pub ≤ +0.3 on ≥ 2 of 3 | 0 of 0 | ⏳ 0 of 3 datasets scored |
| K4 | \|trans − disj\| < 0.5 on ≥ 2 of 3 | 0 of 0 | ⏳ 0 of 3 datasets scored |
| H ⭐ | ≤ 2 of 6 primary pairs keep a surviving lead | 0 of 3 | ⚠️ only 3 pairs scored |
