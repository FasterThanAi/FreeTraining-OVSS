# Phase P4 (top 8 ViT blocks also trained, FTE, n = 25): root-cause check and reading

Written 25 Nov 2026 from `SCORECARD.md` (commit `52ea73b`) and `~/logs/sam3ft.log`. Pre-registration:
`prereg/predict_sam3_finetune.md` (F7, F8). Nothing here changes a verdict.

## Verdicts

- F7 ✅ (5 of 5; we expected it to fail). FTE − FT: LoveDA +1.26 [+0.68, +1.83], Potsdam +0.50 [+0.07, +0.94],
  Vaihingen +0.55 [+0.32, +0.80], UAVid +0.66 [+0.33, +1.07], DLRSD +5.55 [+4.17, +6.77].
- F8 ⭐ ⛔ (0 of 5). FS − FTE: −3.22 / −1.56 / −1.48 / −2.73 / −7.39, all intervals below 0.

## Root-cause check of the failure (F8) and the failed expectation (F7)

Checked for a fault in our own code first:
- G-restore exact (agreement 1.00000, max |delta| 0.0000) on all 15 units; no ⛔ or `!!` line in P4's log section.
- Every unit ran 250 steps at the recipe's learning rate with `top blocks 8`, as pre-registered.
- FS is the same recorded arm as in F1 (Stage C / G1 record), so F8 compares against the same reference as F1.
- Peak memory 8.5-8.7 GB, 1.45-3.46 s/step: no memory fallback path was taken.

No fault found. F8 follows from F1 (FT already beats FS on 5 of 5 at 25 tiles) plus F7 (FTE adds to FT on 5 of 5):
the fused published model is further behind a deeper fine-tune. The F7 expectation ("predicted to fail") came from
the Stage 0 and combiner results that image features do not transfer across datasets; here the image features are
trained on the target dataset's own tiles, which those results did not test.

Known asymmetry, as in P2: FTE's τ is refitted on its own 25 training tiles (DECISIONS C12). On DLRSD the published-τ
score is above the refitted one on 3 of 3 draws (FT_A − FT_B: +1.29, +0.66, +3.05; log lines `dlrsd draw k E25`),
so in-sample τ costs FTE there; the verdicts use the refitted τ (FT_B) as pre-registered.

## Descriptive, not a prediction: FTE against the fused fine-tune (FTS, amendment A1)

Differences of the pre-registered paired means (same tiles, same draws), no interval computed:
FTE − FTS = (FTE − FT) − (FTS − FT):

| | FTE − FT | FTS − FT (A1-1) | FTE − FTS |
|---|---|---|---|
| LoveDA | +1.26 | +1.96 | −0.70 |
| Potsdam | +0.50 | +0.01 | +0.49 |
| Vaihingen | +0.55 | +1.26 | −0.71 |
| UAVid | +0.66 | +2.35 | −1.69 |
| DLRSD | +5.55 | +0.26 | +5.29 |

FTS stays ahead on 3 of 5; the deeper fine-tune alone is ahead on Potsdam and, by a wide margin, DLRSD. The paper's
recommendation (fused fine-tune at 25 tiles) therefore needs this comparison with intervals before it is stated
for all five datasets, and the fused deeper fine-tune (FTE halves + students) is untested. Any such run needs its own
pre-registration.
