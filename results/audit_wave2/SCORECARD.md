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
| vaihingen | ✅ | 62.95 | +1.62 | -0.90 | -0.90 | [-2.42, +0.63] | — | +0.00 | -0.11 |
| potsdam | ✅ | 60.18 | +2.24 | -4.07 | -4.10 | [-5.13, -3.06] | — | -0.02 | -0.10 |
| loveda | ✅ | 49.62 | +2.49 | +0.29 | +0.29 | [-0.27, +0.84] | — | +0.00 | -0.07 |

## Predictions

| | prediction | measured | |
|---|---|---|---|
| R1 ⭐ | RSCLIP lead does not survive C on ≥ 2 of 3 | 3 of 3 | ✅ |
| R2 | \|A\| ≤ 1.5 on all 3 | 3 of 3 | ✅ |
| R3 | LoveDA RSCLIP − RSCLIP-ovvocab at A ≥ +0.3 | 0.73 | ✅ |
| R4 | lever-1 gains within ±1.0 on each | 3 of 3 | ✅ |
| K0 | CPR-pub − A ≥ +1.0 on ≥ 2 of 3 | 3 of 3 | ✅ |
| K1 ⭐ | CPR-cal − C does not survive on ≥ 2 of 3 | 3 of 3 | ✅ |
| K2 | CPR-pub − C does not survive on ≥ 2 of 3 | 3 of 3 | ✅ |
| K3 | CPR-cal − CPR-pub ≤ +0.3 on ≥ 2 of 3 | 3 of 3 | ✅ |
| K4 | \|trans − disj\| < 0.5 on ≥ 2 of 3 | 3 of 3 | ✅ |
| H ⭐ | ≤ 2 of 6 primary pairs keep a surviving lead | 0 of 6 | ✅ |

## Arm E (amendment A1): CPR-SAM3 against the equal-label fused model, Stage B tiles

Land cover, mean of three draws, 95% draw-paired scene bootstrap interval (the equal-label paper's).

| dataset | G-E | P_A | CPR-pub | CPR-pub − P_A | FS(5) − CPR-pub | FS(25) − CPR-pub | price (tiles) |
|---|---|---|---|---|---|---|---|
| vaihingen | ✅ | 71.52 | 73.11 | +1.59 [+1.18, +2.00] | +1.29 [+0.02, +2.50] | +4.92 [+4.01, +5.91] | 5 |
| potsdam | ✅ | 66.04 | 68.26 | +2.22 [+1.78, +2.64] | +2.55 [+1.60, +3.40] | +8.04 [+6.94, +9.13] | 5 |
| loveda | ✅ | 47.72 | 50.03 | +2.31 [+1.82, +2.86] | -5.50 [-6.41, -4.56] | +1.45 [+0.47, +2.49] | 25 |

Every budget (land cover, FS(n) − CPR-pub):

- vaihingen: n = 5: +1.29 [+0.02, +2.50]; n = 10: +3.42 [+2.42, +4.46]; n = 15: +3.85 [+2.74, +5.03]; n = 25: +4.92 [+4.01, +5.91]; n = 50: +6.38 [+5.33, +7.61]; n = 100: +7.42 [+6.39, +8.71]; n = 200: +8.23 [+7.22, +9.42]
- potsdam: n = 5: +2.55 [+1.60, +3.40]; n = 10: +4.10 [+3.28, +4.90]; n = 15: +7.32 [+6.35, +8.29]; n = 25: +8.04 [+6.94, +9.13]; n = 50: +9.68 [+8.45, +10.94]; n = 100: +11.24 [+9.93, +12.65]; n = 200: +12.35 [+11.04, +13.83]
- loveda: n = 5: -5.50 [-6.41, -4.56]; n = 10: -4.83 [-5.76, -3.98]; n = 15: -0.02 [-0.83, +0.70]; n = 25: +1.45 [+0.47, +2.49]; n = 50: +5.64 [+4.49, +6.93]; n = 100: +9.74 [+8.58, +10.91]; n = 200: +11.30 [+10.11, +12.44]

| | prediction | measured | |
|---|---|---|---|
| E1 ⭐ | FS(25) − CPR-pub > 0, interval above 0, on ≥ 2 of 3 | 3 of 3 | ✅ |
| E2 | FS(5) − CPR-pub > 0, interval above 0, on ≥ 2 of 3 | 2 of 3 | ✅ |
| E3 | price of CPR-SAM3 in labelled tiles (descriptive) | vaihingen 5, potsdam 5, loveda 25 | — |

## OpenEarthMap (secondary, rung A only; amendment A1)

- rung A from the top-2 cache reproduces the record: full mIoU 44.16
- G0-C: official vs A agree on 99.820% of labelled px, full 44.15 vs 44.18 → ✅; G1-C ✅; G2-C CPR-pub full (all tiles) **47.21** (manuscript 47.23)
- CPR-pub − A, all 384 tiles, land cover: +0.65 [-0.10, +1.40] over 75 regions
- draws: CPR-pub − A +0.87, CPR-cal − A +0.82, CPR-cal − CPR-pub -0.05; families chosen: evidence_max_direct_vote, evidence_max_direct_vote, evidence_max_direct_safe
- transduction: own-half − other-half bank -0.05 [-0.42, +0.32]
