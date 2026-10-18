# Context spillover — Potsdam pilot

`/home/priyanshu/outputs/spill_potsdam` · 308 interior tiles from 14 source images · window 1024 · τ 0.10000000149011612 · surrounds from OTHER source images

Arm f (flat surround) real-class mIoU on these tiles: 66.55

| class | ring share H / L | FP H / L (%) | **S_k** (pp) [95% CI] | inner S_k [CI] | off-diag mean | Δ recall | ΔS_pres | presence share | absent tiles: Δ k-pred (pp) | Δ real mIoU (H−L) |
|---|---|---|---|---|---|---|---|---|---|---|
| road | 0.88 / 0.002 | 7.48 / 6.44 | **+1.05** [-0.72, +2.81] | +0.80 [-1.60, +3.19] | -0.76 | +7.03 | +0.171 (81% tiles >0) | 2.57 | +5.36 (n=15) | +1.89 |
| building | 0.72 / 0.001 | 6.98 / 3.09 | **+3.89** [+2.26, +5.52] | +3.85 [+1.64, +6.06] | -0.16 | +2.77 | +0.331 (89% tiles >0) | 1.04 | +3.67 (n=66) | -0.75 |
| grass | 0.87 / 0.002 | 16.95 / 8.52 | **+8.43** [+6.45, +10.42] | +7.81 [+5.38, +10.25] | -1.20 | +11.90 | +0.227 (82% tiles >0) | 0.37 | +10.21 (n=35) | -3.03 |
| tree | 0.70 / 0.003 | 0.66 / 0.45 | **+0.21** [-0.06, +0.47] | -0.02 [-0.08, +0.05] | +0.04 | -0.56 | +0.420 (92% tiles >0) | 1.63 | +0.04 (n=49) | +0.18 |
| car | 0.08 / 0.003 | 0.44 / 0.38 | **+0.06** [-0.01, +0.12] | -0.02 [-0.05, +0.01] | -0.06 | -0.12 | +0.160 (60% tiles >0) | 5.76 | +0.04 (n=136) | -1.87 |

| | prediction | measured | |
|---|---|---|---|
| **G** | recombination with own presence reproduces the segmentor (≤ 0.0001 of px differ) | 0.00e+00 | ✅ |
| **P1** | spillover S_k ≥ +0.25 pp with jackknife 95% CI > 0, for ≥ 3 of 5 classes | 2 of 5 (building, grass) | ⛔ |
| **P2** | non-local: inner 256² (≥ 128 px from the surround) S_k CI > 0 for ≥ 2 classes | 2 (building, grass) | ✅ |
| **P3** | concept-specific: S_k exceeds the mean off-diagonal Δ FP of that surround pair, ≥ 4 of 5 | 5 of 5 | ✅ |
| **P4** | presence rises: mean ΔS_pres(k) > 0 for all 5 | 5 of 5 | ✅ |
| **P5** | presence-mediated: Shapley presence share ≥ 50% of a positive S_k, for ≥ 3 classes | 4 (road, building, tree, car) | ✅ |
| **P6** | hallucination: on tiles with NO k, H_k raises the k-predicted share by ≥ 1 pp, ≥ 2 classes | 3 (road, building, grass) | ✅ |
| **K** | KILL: every S_k CI contains 0 and every |S_k| < 0.25 pp | not fired | ✅ |

## Branch (fixed in advance)

⚠️ Partial: spillover on fewer than 3 classes. Report per class; no phase 1 without a new prereg.
