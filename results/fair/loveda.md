# Realistic evaluation — loveda

14 methods, 3 calibration draws (seeds [0, 1, 2]) of 200 labelled tiles; group-disjoint, calibration from 2 of 17 groups; evaluation on 1469 held-out tiles (draw 0). Draws, evaluation tiles and ground truth verified identical across methods. Metric: **land cover (catch-all excluded) mIoU**, mean over draws.

| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.5 | 47.68 | 48.79 | **49.89** | +2.20 | 1 | 1 | ✅ |
| ProC-SAM3 | 0.1 | 47.03 | 48.35 | **49.78** | +2.74 | 2 | 2 | ✅ |
| SegEarth-OV | 0.3 | 38.17 | 42.70 | **44.47** | +6.30 | 4 | 3 | ✅ |
| SCLIP | 0.3 | 34.71 | 39.40 | **41.87** | +7.16 | 6 | 4 | ✅ |
| ClearCLIP | 0.3 | 34.20 | 39.52 | **41.64** | +7.44 | 7 | 5 | ✅ |
| GEM | 0.3 | 34.97 | 39.34 | **41.63** | +6.66 | 5 | 6 | ✅ |
| GEM-pub | 0.3 | 33.91 | 38.93 | **41.56** | +7.65 | 8 | 7 | ✅ |
| ConInfer | 0.8 | 39.11 | 40.99 | **41.09** | +1.98 | 3 | 8 | ✅ |
| NACLIP | 0.3 | 33.77 | 38.65 | **40.95** | +7.18 | 9 | 9 | ✅ |
| SCLIP-pub | 0.3 | 31.70 | 36.49 | **39.32** | +7.62 | 10 | 10 | ✅ |
| MaskCLIP | 0.3 | 28.55 | 33.15 | **35.25** | +6.70 | 11 | 11 | ✅ |
| vanilla | 0.3 | 27.71 | 31.63 | **34.15** | +6.44 | 12 | 12 | ✅ |
| MaskCLIP-pub | 0.3 | 26.76 | 32.67 | **33.81** | +7.06 | 13 | 13 | ✅ |
| vanilla-pub | 0.3 | 9.95 | 14.25 | **15.89** | +5.94 | 14 | 14 | ✅ |
| *SegFormer-B2 alone, same 200 labels (3 draw(s))* | | | | *60.84* | | | | |
| *SAM 3 + SegFormer-B2, same 200 labels (3 draw(s))* | | | | *61.68* | | | | |

**Kendall τ between the ranking at A and at C: +0.85** (per draw +0.85, +0.87, +0.82). +1 = same order, 0 = unrelated, −1 = reversed.

## Family CLIP (7 methods)

- order at A: SegEarth-OV > GEM > SCLIP > ClearCLIP > NACLIP > MaskCLIP > vanilla
- order at C: SegEarth-OV > SCLIP > ClearCLIP > GEM > NACLIP > MaskCLIP > vanilla
- **Kendall τ (A vs C): +0.87** (per draw +0.90, +0.90, +0.81)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **9.62** → C **9.21** (ratio 0.96)

## Family CLIP-published (6 methods)

- order at A: SegEarth-OV > ClearCLIP > GEM-pub > SCLIP-pub > MaskCLIP-pub > vanilla-pub
- order at C: SegEarth-OV > ClearCLIP > GEM-pub > SCLIP-pub > MaskCLIP-pub > vanilla-pub
- **Kendall τ (A vs C): +0.96** (per draw +0.87, +1.00, +1.00)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **11.41** → C **10.65** (ratio 0.93)

Family SAM 3: only 2 member(s) present; not reported.

## Against SegEarth-OV, paired per draw

| method | Δ at A | Δ at C | draws ahead at C | lead kept? |
|---|---|---|---|---|
| ClearCLIP | -3.97 | -2.83 | 0/3 | — |
| ConInfer | +0.94 | -3.38 | 0/3 | reversed |
| GEM-pub | -4.26 | -2.90 | 0/3 | — |
| GEM | -3.20 | -2.84 | 0/3 | — |
| MaskCLIP-pub | -11.41 | -10.65 | 0/3 | — |
| MaskCLIP | -9.62 | -9.21 | 0/3 | — |
| NACLIP | -4.40 | -3.52 | 0/3 | — |
| ProC-SAM3 | +8.86 | +5.31 | 3/3 | kept |
| SCLIP-pub | -6.47 | -5.14 | 0/3 | — |
| SCLIP | -3.46 | -2.59 | 0/3 | — |
| SegEarth-OV3 | +9.51 | +5.42 | 3/3 | kept |
| vanilla-pub | -28.22 | -28.58 | 0/3 | — |
| vanilla | -10.46 | -10.32 | 0/3 | — |

## Real-class pixels discarded and recovered, against A (sum over draws)

| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|---|
| SegEarth-OV3 | B | 29.75% | 27.12% | 4.82% | 71.4% | 2.19% |
| SegEarth-OV3 | C | 29.75% | 24.05% | 6.62% | 72.7% | 0.92% |
| ProC-SAM3 | B | 21.83% | 27.92% | 0.00% | 64.6% | 6.08% |
| ProC-SAM3 | C | 21.83% | 23.62% | 3.42% | 64.9% | 5.21% |
| SegEarth-OV | B | 27.17% | 22.64% | 13.04% | 66.5% | 8.51% |
| SegEarth-OV | C | 27.17% | 18.20% | 17.28% | 73.1% | 8.31% |
| SCLIP | B | 11.28% | 22.94% | 4.01% | 51.3% | 15.67% |
| SCLIP | C | 11.28% | 18.50% | 6.24% | 65.1% | 13.46% |
| ClearCLIP | B | 12.63% | 22.62% | 5.24% | 61.9% | 15.23% |
| ClearCLIP | C | 12.63% | 17.68% | 7.52% | 67.1% | 12.57% |
| GEM | B | 14.08% | 22.94% | 4.17% | 69.2% | 13.03% |
| GEM | C | 14.08% | 19.55% | 7.45% | 68.4% | 12.92% |
| GEM-pub | B | 15.14% | 22.10% | 5.53% | 53.4% | 12.49% |
| GEM-pub | C | 15.14% | 17.35% | 9.61% | 59.5% | 11.82% |
| ConInfer | B | 20.57% | 19.71% | 8.99% | 63.4% | 8.14% |
| ConInfer | C | 20.57% | 17.74% | 10.92% | 65.5% | 8.09% |
| NACLIP | B | 15.37% | 24.21% | 6.46% | 60.7% | 15.31% |
| NACLIP | C | 15.37% | 18.69% | 9.51% | 67.4% | 12.83% |
| SCLIP-pub | B | 22.84% | 22.90% | 10.39% | 56.8% | 10.45% |
| SCLIP-pub | C | 22.84% | 16.58% | 14.59% | 64.3% | 8.33% |
| MaskCLIP | B | 32.45% | 35.84% | 9.66% | 73.5% | 13.05% |
| MaskCLIP | C | 32.45% | 18.82% | 20.20% | 70.4% | 6.57% |
| vanilla | B | 13.01% | 24.67% | 5.18% | 68.0% | 16.83% |
| vanilla | C | 13.01% | 13.21% | 9.54% | 61.2% | 9.74% |
| MaskCLIP-pub | B | 47.04% | 24.95% | 26.29% | 55.1% | 4.21% |
| MaskCLIP-pub | C | 47.04% | 19.83% | 29.94% | 63.2% | 2.74% |
| vanilla-pub | B | 51.80% | 14.42% | 37.38% | 35.7% | 0.00% |
| vanilla-pub | C | 51.80% | 7.20% | 44.70% | 46.1% | 0.10% |
