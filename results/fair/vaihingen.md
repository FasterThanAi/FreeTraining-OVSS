# Realistic evaluation — vaihingen

12 methods, 3 calibration draws (seeds [0, 1, 2]) of 200 labelled tiles; separate calibration cache; evaluation on 398 held-out tiles (draw 0). Draws, evaluation tiles and ground truth verified identical across methods. Metric: **land cover (catch-all excluded) mIoU**, mean over draws.

| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.1 | 71.62 | 73.79 | **74.15** | +2.52 | 1 | 1 | ✅ |
| SegEarth-OV | 0.1 | 32.51 | 38.87 | **45.19** | +12.68 | 2 | 2 | ✅ |
| NACLIP | 0.1 | 31.71 | 37.08 | **40.11** | +8.40 | 4 | 3 | ✅ |
| GEM | 0.1 | 30.70 | 36.18 | **40.02** | +9.32 | 5 | 4 | ✅ |
| SCLIP | 0.1 | 30.12 | 35.46 | **39.67** | +9.55 | 6 | 5 | ✅ |
| ClearCLIP | 0.1 | 29.76 | 35.20 | **39.26** | +9.51 | 7 | 6 | ✅ |
| SCLIP-pub | 0.1 | 32.03 | 36.38 | **38.33** | +6.29 | 3 | 7 | ✅ |
| GEM-pub | 0.1 | 26.98 | 33.02 | **38.15** | +11.17 | 10 | 8 | ✅ |
| MaskCLIP | 0.1 | 28.78 | 34.10 | **37.31** | +8.53 | 8 | 9 | ✅ |
| MaskCLIP-pub | 0.1 | 28.42 | 33.92 | **37.17** | +8.75 | 9 | 10 | ✅ |
| vanilla | 0.1 | 23.25 | 26.83 | **29.43** | +6.17 | 11 | 11 | ✅ |
| vanilla-pub | 0.1 | 12.24 | 12.31 | **13.99** | +1.75 | 12 | 12 | ✅ |
| *SegFormer-B2 alone, same 200 labels (3 draw(s))* | | | | *79.62* | | | | |
| *SAM 3 + SegFormer-B2, same 200 labels (3 draw(s))* | | | | *81.44* | | | | |

**Kendall τ between the ranking at A and at C: +0.82** (per draw +0.82, +0.82, +0.82). +1 = same order, 0 = unrelated, −1 = reversed.

## Family CLIP (7 methods)

- order at A: SegEarth-OV > NACLIP > GEM > SCLIP > ClearCLIP > MaskCLIP > vanilla
- order at C: SegEarth-OV > NACLIP > GEM > SCLIP > ClearCLIP > MaskCLIP > vanilla
- **Kendall τ (A vs C): +1.00** (per draw +1.00, +1.00, +1.00)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **3.74** → C **7.88** (ratio 2.11)

## Family CLIP-published (6 methods)

- order at A: SegEarth-OV > SCLIP-pub > ClearCLIP > MaskCLIP-pub > GEM-pub > vanilla-pub
- order at C: SegEarth-OV > ClearCLIP > SCLIP-pub > GEM-pub > MaskCLIP-pub > vanilla-pub
- **Kendall τ (A vs C): +0.73** (per draw +0.73, +0.73, +0.73)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **5.53** → C **8.02** (ratio 1.45)

Family SAM 3: only 1 member(s) present; not reported.

## Against SegEarth-OV, paired per draw

| method | Δ at A | Δ at C | draws ahead at C | lead kept? |
|---|---|---|---|---|
| ClearCLIP | -2.76 | -5.93 | 0/3 | — |
| GEM-pub | -5.53 | -7.04 | 0/3 | — |
| GEM | -1.82 | -5.17 | 0/3 | — |
| MaskCLIP-pub | -4.10 | -8.02 | 0/3 | — |
| MaskCLIP | -3.74 | -7.88 | 0/3 | — |
| NACLIP | -0.80 | -5.08 | 0/3 | — |
| SCLIP-pub | -0.48 | -6.87 | 0/3 | — |
| SCLIP | -2.39 | -5.52 | 0/3 | — |
| SegEarth-OV3 | +39.11 | +28.95 | 3/3 | kept |
| vanilla-pub | -20.27 | -31.21 | 0/3 | — |
| vanilla | -9.26 | -15.76 | 0/3 | — |

## Real-class pixels discarded and recovered, against A (sum over draws)

| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|---|
| SegEarth-OV3 | B | 7.70% | 5.13% | 5.34% | 60.3% | 2.76% |
| SegEarth-OV3 | C | 7.70% | 3.39% | 6.27% | 61.7% | 1.95% |
| SegEarth-OV | B | 2.29% | 20.91% | 0.00% | 0.0% | 18.62% |
| SegEarth-OV | C | 2.29% | 3.43% | 1.93% | 37.3% | 3.07% |
| NACLIP | B | 2.33% | 15.23% | 0.00% | 0.0% | 12.91% |
| NACLIP | C | 2.33% | 3.57% | 1.99% | 37.7% | 3.24% |
| GEM | B | 1.61% | 18.03% | 0.00% | 0.0% | 16.43% |
| GEM | C | 1.61% | 3.74% | 1.51% | 29.8% | 3.65% |
| SCLIP | B | 1.39% | 19.19% | 0.00% | 0.0% | 17.80% |
| SCLIP | C | 1.39% | 3.41% | 1.30% | 34.7% | 3.31% |
| ClearCLIP | B | 1.25% | 19.27% | 0.00% | 0.0% | 18.01% |
| ClearCLIP | C | 1.25% | 3.88% | 1.17% | 30.1% | 3.79% |
| SCLIP-pub | B | 0.92% | 9.96% | 0.00% | 0.0% | 9.04% |
| SCLIP-pub | C | 0.92% | 2.66% | 0.89% | 39.6% | 2.63% |
| GEM-pub | B | 0.58% | 25.11% | 0.00% | 0.0% | 24.53% |
| GEM-pub | C | 0.58% | 6.92% | 0.54% | 37.0% | 6.88% |
| MaskCLIP | B | 8.92% | 18.95% | 0.00% | 0.0% | 10.04% |
| MaskCLIP | C | 8.92% | 4.33% | 7.75% | 39.5% | 3.17% |
| MaskCLIP-pub | B | 3.26% | 15.52% | 0.00% | 0.0% | 12.25% |
| MaskCLIP-pub | C | 3.26% | 4.06% | 2.83% | 46.9% | 3.62% |
| vanilla | B | 0.63% | 24.80% | 0.00% | 0.0% | 24.17% |
| vanilla | C | 0.63% | 12.21% | 0.62% | 41.7% | 12.20% |
| vanilla-pub | B | 1.24% | 17.91% | 0.00% | 0.0% | 16.67% |
| vanilla-pub | C | 1.24% | 3.96% | 1.15% | 39.1% | 3.87% |
