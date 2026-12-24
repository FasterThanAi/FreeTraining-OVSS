# Realistic evaluation — uavid

12 methods, 3 calibration draws (seeds [0, 1, 2]) of 200 labelled tiles; separate calibration cache; evaluation on 70 held-out tiles (draw 0). Draws, evaluation tiles and ground truth verified identical across methods. Metric: **land cover (catch-all excluded) mIoU**, mean over draws.

| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.3 | 57.15 | 58.17 | **64.82** | +7.67 | 1 | 1 | ✅ |
| SegEarth-OV | 0.3 | 38.39 | 40.55 | **41.44** | +3.05 | 2 | 2 | ✅ |
| NACLIP | 0.3 | 33.79 | 36.47 | **39.42** | +5.63 | 5 | 3 | ✅ |
| SCLIP | 0.3 | 34.72 | 37.28 | **39.20** | +4.49 | 3 | 4 | ✅ |
| GEM | 0.3 | 34.38 | 36.99 | **38.77** | +4.39 | 4 | 5 | ✅ |
| ClearCLIP | 0.3 | 33.13 | 36.34 | **38.32** | +5.19 | 6 | 6 | ✅ |
| MaskCLIP | 0.3 | 30.06 | 33.14 | **37.49** | +7.42 | 7 | 7 | ✅ |
| GEM-pub | 0.3 | 29.92 | 33.52 | **36.64** | +6.72 | 8 | 8 | ✅ |
| SCLIP-pub | 0.3 | 27.67 | 30.88 | **35.69** | +8.02 | 9 | 9 | ✅ |
| MaskCLIP-pub | 0.3 | 23.69 | 29.90 | **35.31** | +11.62 | 10 | 10 | ✅ |
| vanilla | 0.3 | 19.44 | 21.78 | **26.66** | +7.22 | 11 | 11 | ✅ |
| vanilla-pub | 0.3 | 2.82 | 4.51 | **8.07** | +5.25 | 12 | 12 | ✅ |
| *SegFormer-B2 alone, same 200 labels (1 draw(s))* | | | | *66.58* | | | | |
| *SAM 3 + SegFormer-B2, same 200 labels (1 draw(s))* | | | | *69.09* | | | | |

**Kendall τ between the ranking at A and at C: +0.94** (per draw +0.94, +0.94, +0.94). +1 = same order, 0 = unrelated, −1 = reversed.

## Family CLIP (7 methods)

- order at A: SegEarth-OV > SCLIP > GEM > NACLIP > ClearCLIP > MaskCLIP > vanilla
- order at C: SegEarth-OV > NACLIP > SCLIP > GEM > ClearCLIP > MaskCLIP > vanilla
- **Kendall τ (A vs C): +0.81** (per draw +0.81, +0.81, +0.81)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **8.32** → C **3.95** (ratio 0.47)

## Family CLIP-published (6 methods)

- order at A: SegEarth-OV > ClearCLIP > GEM-pub > SCLIP-pub > MaskCLIP-pub > vanilla-pub
- order at C: SegEarth-OV > ClearCLIP > GEM-pub > SCLIP-pub > MaskCLIP-pub > vanilla-pub
- **Kendall τ (A vs C): +1.00** (per draw +1.00, +1.00, +1.00)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **14.70** → C **6.12** (ratio 0.42)

Family SAM 3: only 1 member(s) present; not reported.

## Against SegEarth-OV, paired per draw

| method | Δ at A | Δ at C | draws ahead at C | lead kept? |
|---|---|---|---|---|
| ClearCLIP | -5.25 | -3.11 | 0/3 | — |
| GEM-pub | -8.47 | -4.80 | 0/3 | — |
| GEM | -4.01 | -2.67 | 0/3 | — |
| MaskCLIP-pub | -14.70 | -6.12 | 0/3 | — |
| MaskCLIP | -8.32 | -3.95 | 0/3 | — |
| NACLIP | -4.60 | -2.02 | 0/3 | — |
| SCLIP-pub | -10.72 | -5.74 | 0/3 | — |
| SCLIP | -3.67 | -2.23 | 0/3 | — |
| SegEarth-OV3 | +18.76 | +23.39 | 3/3 | kept |
| vanilla-pub | -35.56 | -33.36 | 0/3 | — |
| vanilla | -18.95 | -14.77 | 0/3 | — |

## Real-class pixels discarded and recovered, against A (sum over draws)

| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|---|
| SegEarth-OV3 | B | 6.80% | 5.32% | 2.03% | 62.6% | 0.55% |
| SegEarth-OV3 | C | 6.80% | 5.85% | 1.83% | 74.3% | 0.88% |
| SegEarth-OV | B | 11.69% | 12.01% | 4.53% | 57.2% | 4.85% |
| SegEarth-OV | C | 11.69% | 9.22% | 6.39% | 60.4% | 3.92% |
| NACLIP | B | 12.18% | 20.28% | 4.16% | 70.4% | 12.26% |
| NACLIP | C | 12.18% | 10.26% | 8.89% | 68.5% | 6.97% |
| SCLIP | B | 7.97% | 20.20% | 2.86% | 63.7% | 15.10% |
| SCLIP | C | 7.97% | 11.40% | 5.81% | 61.9% | 9.25% |
| GEM | B | 10.63% | 19.35% | 3.66% | 67.6% | 12.37% |
| GEM | C | 10.63% | 10.72% | 7.74% | 64.8% | 7.82% |
| ClearCLIP | B | 10.35% | 23.22% | 3.65% | 68.0% | 16.53% |
| ClearCLIP | C | 10.35% | 11.96% | 8.12% | 64.2% | 9.73% |
| MaskCLIP | B | 31.88% | 29.76% | 7.64% | 74.1% | 5.52% |
| MaskCLIP | C | 31.88% | 9.09% | 26.34% | 74.5% | 3.56% |
| GEM-pub | B | 1.91% | 25.55% | 0.28% | 77.0% | 23.91% |
| GEM-pub | C | 1.91% | 13.82% | 1.54% | 55.4% | 13.45% |
| SCLIP-pub | B | 17.18% | 30.26% | 6.56% | 79.0% | 19.64% |
| SCLIP-pub | C | 17.18% | 12.22% | 14.45% | 68.8% | 9.49% |
| MaskCLIP-pub | B | 47.38% | 31.56% | 20.42% | 73.0% | 4.60% |
| MaskCLIP-pub | C | 47.38% | 10.19% | 39.43% | 72.6% | 2.24% |
| vanilla | B | 7.19% | 48.54% | 3.45% | 67.1% | 44.80% |
| vanilla | C | 7.19% | 7.12% | 7.17% | 59.7% | 7.10% |
| vanilla-pub | B | 52.22% | 6.06% | 46.16% | 14.7% | 0.00% |
| vanilla-pub | C | 52.22% | 2.58% | 50.49% | 33.6% | 0.86% |
