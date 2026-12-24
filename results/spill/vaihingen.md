# Context spillover — Vaihingen replication

`/home/priyanshu/outputs/spill_vaihingen` · 207 interior tiles from 33 source images · window 1024 · τ 0.10000000149011612 · surrounds from OTHER source images

Arm f (flat surround) real-class mIoU on these tiles: 70.63

| class | ring share H / L | FP H / L (%) | **S_k** (pp) [95% CI] | inner S_k [CI] | off-diag mean | Δ recall | ΔS_pres | presence share | absent tiles: Δ k-pred (pp) | Δ real mIoU (H−L) |
|---|---|---|---|---|---|---|---|---|---|---|
| road | 0.52 / 0.085 | 0.68 / 0.70 | **-0.02** [-0.14, +0.11] | -0.03 [-0.18, +0.12] | -0.00 | +0.05 | -0.058 (15% tiles >0) | 2.57 | +0.17 (n=1) | -0.59 |
| building | 0.61 / 0.105 | 5.54 / 4.05 | **+1.49** [+0.95, +2.02] | +0.91 [+0.33, +1.49] | +0.22 | +0.68 | +0.007 (62% tiles >0) | 0.13 | +0.53 (n=1) | -0.31 |
| grass | 0.45 / 0.007 | 2.54 / 1.51 | **+1.03** [+0.74, +1.32] | +0.75 [+0.32, +1.18] | -1.13 | +11.97 | +0.252 (92% tiles >0) | 0.74 | +0.06 (n=3) | +2.95 |
| tree | 0.50 / 0.007 | 8.06 / 8.12 | **-0.06** [-0.79, +0.67] | +0.19 [-0.39, +0.76] | -0.18 | +0.55 | -0.034 (1% tiles >0) | 6.16 | +0.48 (n=1) | -1.92 |
| car | 0.05 / 0.005 | 0.34 / 0.29 | **+0.05** [+0.02, +0.09] | +0.02 [-0.03, +0.06] | +0.14 | -1.38 | +0.003 (11% tiles >0) | 0.02 | +0.07 (n=52) | -1.46 |

| | prediction | measured | |
|---|---|---|---|
| **G** | recombination with own presence reproduces the segmentor (≤ 0.0001 of px differ) | 0.00e+00 | ✅ |
| **V1** | grass AND building: S_k ≥ +0.25 pp with jackknife CI > 0 | grass +1.03 [+0.74, +1.32], building +1.49 [+0.95, +2.02] | ✅ |
| **V2** | tree AND car immune: point S_k < +0.25 pp | tree -0.06, car +0.05 | ✅ |
| **V3** | building goes through the gate: presence part > dense part and presence part > 0 | presence +0.20 / dense +1.29 | ⛔ |
| **V4** | grass is non-local: inner-256² CI > 0 | +0.75 [+0.32, +1.18] | ✅ |
| **V5** | grass hallucination: on tiles with no grass, ≥ +1 pp grass-labelled (needs ≥ 5 such tiles) | +0.06 pp on 3 tiles | — unscorable |

## Branch (fixed in advance)

⭐ V1 and V2 hold: the class pattern replicates across sensors (RGB 5 cm → IRRG 9 cm). Write it up; the mechanism test (does the gate only amplify existing off-class evidence?) and the CLIP contrast each get their own pre-registration.
