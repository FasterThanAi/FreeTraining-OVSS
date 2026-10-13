# Realistic evaluation — potsdam

14 methods, 3 calibration draws (seeds [0, 1, 2]) of 200 labelled tiles; group-disjoint, calibration from 2 of 14 groups; evaluation on 1728 held-out tiles (draw 0). Draws, evaluation tiles and ground truth verified identical across methods. Metric: **land cover (catch-all excluded) mIoU**, mean over draws.

| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.1 | 65.98 | 66.71 | **72.29** | +6.31 | 2 | 1 | ✅ |
| ProC-SAM3 | 0.1 | 66.60 | 66.48 | **72.08** | +5.48 | 1 | 2 | ✅ |
| SegEarth-OV | 0.1 | 53.38 | 56.20 | **59.12** | +5.74 | 3 | 3 | ✅ |
| ConInfer | 0.1 | 53.33 | 55.64 | **57.33** | +4.00 | 4 | 4 | ✅ |
| SCLIP | 0.1 | 48.81 | 51.04 | **55.91** | +7.09 | 5 | 5 | ✅ |
| GEM | 0.1 | 47.47 | 50.41 | **55.77** | +8.31 | 7 | 6 | ✅ |
| NACLIP | 0.1 | 46.60 | 49.81 | **55.61** | +9.01 | 8 | 7 | ✅ |
| ClearCLIP | 0.1 | 47.52 | 50.46 | **55.53** | +8.01 | 6 | 8 | ✅ |
| GEM-pub | 0.1 | 42.46 | 47.57 | **53.54** | +11.08 | 10 | 9 | ✅ |
| SCLIP-pub | 0.1 | 43.06 | 44.78 | **53.23** | +10.17 | 9 | 10 | ✅ |
| MaskCLIP | 0.1 | 40.20 | 44.56 | **49.85** | +9.65 | 11 | 11 | ✅ |
| MaskCLIP-pub | 0.1 | 36.65 | 41.65 | **47.83** | +11.18 | 13 | 12 | ✅ |
| vanilla | 0.1 | 38.31 | 39.93 | **45.75** | +7.43 | 12 | 13 | ✅ |
| vanilla-pub | 0.1 | 16.54 | 16.60 | **23.81** | +7.27 | 14 | 14 | ✅ |
| *SegFormer-B2 alone, same 200 labels (3 draw(s))* | | | | *79.20* | | | | |
| *SAM 3 + SegFormer-B2, same 200 labels (3 draw(s))* | | | | *81.02* | | | | |

**Kendall τ between the ranking at A and at C: +0.91** (per draw +0.96, +0.89, +0.89). +1 = same order, 0 = unrelated, −1 = reversed.

## Family CLIP (7 methods)

- order at A: SegEarth-OV > SCLIP > ClearCLIP > GEM > NACLIP > MaskCLIP > vanilla
- order at C: SegEarth-OV > SCLIP > GEM > NACLIP > ClearCLIP > MaskCLIP > vanilla
- **Kendall τ (A vs C): +0.87** (per draw +1.00, +0.90, +0.71)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **13.18** → C **9.27** (ratio 0.70)

## Family CLIP-published (6 methods)

- order at A: SegEarth-OV > ClearCLIP > SCLIP-pub > GEM-pub > MaskCLIP-pub > vanilla-pub
- order at C: SegEarth-OV > ClearCLIP > GEM-pub > SCLIP-pub > MaskCLIP-pub > vanilla-pub
- **Kendall τ (A vs C): +0.91** (per draw +0.87, +0.87, +1.00)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **16.74** → C **11.29** (ratio 0.67)

Family SAM 3: only 2 member(s) present; not reported.

## Against SegEarth-OV, paired per draw

| method | Δ at A | Δ at C | draws ahead at C | lead kept? |
|---|---|---|---|---|
| ClearCLIP | -5.86 | -3.59 | 0/3 | — |
| ConInfer | -0.05 | -1.79 | 0/3 | — |
| GEM-pub | -10.92 | -5.58 | 0/3 | — |
| GEM | -5.91 | -3.34 | 0/3 | — |
| MaskCLIP-pub | -16.74 | -11.29 | 0/3 | — |
| MaskCLIP | -13.18 | -9.27 | 0/3 | — |
| NACLIP | -6.78 | -3.51 | 0/3 | — |
| ProC-SAM3 | +13.22 | +12.96 | 3/3 | kept |
| SCLIP-pub | -10.32 | -5.89 | 0/3 | — |
| SCLIP | -4.57 | -3.21 | 0/3 | — |
| SegEarth-OV3 | +12.60 | +13.18 | 3/3 | kept |
| vanilla-pub | -36.84 | -35.30 | 0/3 | — |
| vanilla | -15.07 | -13.37 | 0/3 | — |

## Real-class pixels discarded and recovered, against A (sum over draws)

| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|---|
| SegEarth-OV3 | B | 4.72% | 4.71% | 1.85% | 61.6% | 1.84% |
| SegEarth-OV3 | C | 4.72% | 6.39% | 1.69% | 65.4% | 3.36% |
| ProC-SAM3 | B | 3.60% | 4.81% | 1.20% | 52.7% | 2.41% |
| ProC-SAM3 | C | 3.60% | 4.42% | 1.18% | 53.1% | 2.00% |
| SegEarth-OV | B | 3.10% | 11.05% | 0.00% | 0.0% | 7.96% |
| SegEarth-OV | C | 3.10% | 4.51% | 1.52% | 66.4% | 2.92% |
| ConInfer | B | 9.07% | 10.35% | 0.00% | 0.0% | 1.28% |
| ConInfer | C | 9.07% | 7.92% | 2.22% | 71.5% | 1.06% |
| SCLIP | B | 0.71% | 11.20% | 0.00% | 0.0% | 10.49% |
| SCLIP | C | 0.71% | 3.52% | 0.27% | 60.9% | 3.08% |
| GEM | B | 1.93% | 13.39% | 0.00% | 0.0% | 11.46% |
| GEM | C | 1.93% | 2.80% | 1.09% | 73.7% | 1.96% |
| NACLIP | B | 1.68% | 12.80% | 0.00% | 0.0% | 11.12% |
| NACLIP | C | 1.68% | 4.06% | 0.85% | 64.4% | 3.24% |
| ClearCLIP | B | 0.48% | 13.22% | 0.00% | 0.0% | 12.75% |
| ClearCLIP | C | 0.48% | 3.58% | 0.18% | 53.1% | 3.28% |
| GEM-pub | B | 0.68% | 16.76% | 0.00% | 0.0% | 16.09% |
| GEM-pub | C | 0.68% | 4.23% | 0.26% | 40.1% | 3.81% |
| SCLIP-pub | B | 1.10% | 11.69% | 0.00% | 0.0% | 10.59% |
| SCLIP-pub | C | 1.10% | 4.27% | 0.56% | 68.4% | 3.73% |
| MaskCLIP | B | 15.87% | 23.80% | 0.00% | 0.0% | 7.93% |
| MaskCLIP | C | 15.87% | 3.82% | 13.43% | 57.2% | 1.38% |
| MaskCLIP-pub | B | 11.90% | 23.21% | 0.00% | 0.0% | 11.31% |
| MaskCLIP-pub | C | 11.90% | 3.82% | 9.56% | 57.6% | 1.49% |
| vanilla | B | 0.21% | 12.87% | 0.00% | 0.0% | 12.66% |
| vanilla | C | 0.21% | 2.19% | 0.05% | 30.1% | 2.02% |
| vanilla-pub | B | 6.32% | 14.71% | 0.00% | 0.0% | 8.39% |
| vanilla-pub | C | 6.32% | 1.76% | 5.82% | 40.5% | 1.26% |
