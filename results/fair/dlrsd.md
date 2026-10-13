# Realistic evaluation — dlrsd

8 methods, 3 calibration draws (seeds [0, 1, 2]) of 200 labelled tiles; stratified, 21 strata; evaluation on 1900 held-out tiles (draw 0). Draws, evaluation tiles and ground truth verified identical across methods. Metric: **land cover (catch-all excluded) mIoU**, mean over draws.

| method | τ | A published | B + per-class τ | C + both levers | C − A | rank at A | rank at C | gate |
|---|---|---|---|---|---|---|---|---|
| SegEarth-OV3 | 0.1 | 37.90 | 39.50 | **43.74** | +5.85 | 1 | 1 | ✅ |
| SegEarth-OV | 0.1 | 30.75 | 33.28 | **35.58** | +4.82 | 2 | 2 | ✅ |
| GEM | 0.1 | 28.83 | 31.68 | **33.39** | +4.56 | 3 | 3 | ✅ |
| SCLIP | 0.1 | 28.20 | 30.91 | **33.03** | +4.84 | 4 | 4 | ✅ |
| ClearCLIP | 0.1 | 27.92 | 30.79 | **32.90** | +4.99 | 5 | 5 | ✅ |
| NACLIP | 0.1 | 27.71 | 30.38 | **32.08** | +4.37 | 6 | 6 | ✅ |
| vanilla | 0.1 | 23.54 | 26.31 | **28.72** | +5.18 | 7 | 7 | ✅ |
| MaskCLIP | 0.1 | 21.44 | 23.43 | **24.95** | +3.51 | 8 | 8 | ✅ |
| *SegFormer-B2 alone, same 200 labels (3 draw(s))* | | | | *68.53* | | | | |
| *SAM 3 + SegFormer-B2, same 200 labels (3 draw(s))* | | | | *68.01* | | | | |

**Kendall τ between the ranking at A and at C: +1.00** (per draw +1.00, +1.00, +1.00). +1 = same order, 0 = unrelated, −1 = reversed.

## Family CLIP (7 methods)

- order at A: SegEarth-OV > GEM > SCLIP > ClearCLIP > NACLIP > vanilla > MaskCLIP
- order at C: SegEarth-OV > GEM > SCLIP > ClearCLIP > NACLIP > vanilla > MaskCLIP
- **Kendall τ (A vs C): +1.00** (per draw +1.00, +1.00, +1.00)
- **spread best − worst** (excluding vanilla,vanilla-pub): A **9.31** → C **10.62** (ratio 1.14)

Family CLIP-published: only 2 member(s) present; not reported.

Family SAM 3: only 1 member(s) present; not reported.

## Against SegEarth-OV, paired per draw

| method | Δ at A | Δ at C | draws ahead at C | lead kept? |
|---|---|---|---|---|
| ClearCLIP | -2.84 | -2.67 | 0/3 | — |
| GEM | -1.92 | -2.19 | 0/3 | — |
| MaskCLIP | -9.31 | -10.62 | 0/3 | — |
| NACLIP | -3.04 | -3.50 | 0/3 | — |
| SCLIP | -2.55 | -2.54 | 0/3 | — |
| SegEarth-OV3 | +7.15 | +8.17 | 3/3 | kept |
| vanilla | -7.21 | -6.86 | 0/3 | — |

## Real-class pixels discarded and recovered, against A (sum over draws)

| method | rung | discarded by A | discarded after | recovered | of which correct | newly discarded |
|---|---|---|---|---|---|---|
| SegEarth-OV3 | B | 6.18% | 12.95% | 3.51% | 57.4% | 10.28% |
| SegEarth-OV3 | C | 6.18% | 14.11% | 3.08% | 66.4% | 11.01% |
| SegEarth-OV | B | 0.03% | 16.09% | 0.00% | 36.7% | 16.06% |
| SegEarth-OV | C | 0.03% | 6.69% | 0.01% | 18.7% | 6.67% |
| GEM | B | 0.00% | 19.28% | 0.00% | 72.0% | 19.27% |
| GEM | C | 0.00% | 7.87% | 0.00% | 35.1% | 7.86% |
| SCLIP | B | 0.00% | 19.79% | 0.00% | 62.8% | 19.78% |
| SCLIP | C | 0.00% | 8.99% | 0.00% | 37.8% | 8.99% |
| ClearCLIP | B | 0.00% | 21.36% | 0.00% | 64.2% | 21.36% |
| ClearCLIP | C | 0.00% | 9.19% | 0.00% | 40.4% | 9.19% |
| NACLIP | B | 0.01% | 19.21% | 0.00% | 48.8% | 19.20% |
| NACLIP | C | 0.01% | 9.13% | 0.00% | 37.7% | 9.12% |
| vanilla | B | 0.00% | 22.43% | 0.00% | 0.0% | 22.43% |
| vanilla | C | 0.00% | 11.66% | 0.00% | 2.9% | 11.66% |
| MaskCLIP | B | 0.06% | 15.83% | 0.01% | 23.6% | 15.78% |
| MaskCLIP | C | 0.06% | 9.05% | 0.02% | 20.3% | 9.01% |
