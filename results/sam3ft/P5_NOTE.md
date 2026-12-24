# Phase P5 (hindsight settings, draw 0, n = 25): root-cause check and reading

Written 25 Nov 2026 from `SCORECARD.md` (commit `0df1686`) and `~/logs/sam3ft.log`. Pre-registration:
`prereg/predict_sam3_finetune.md` (F9). Nothing here changes a verdict.

## Verdict

F9 ⛔ (0 of 5). FS − (best of four fine-tuning settings, chosen on the evaluation tiles), draw 0: LoveDA −4.57,
Potsdam −1.80, Vaihingen −1.97, UAVid −2.10, DLRSD −11.68.

## Root-cause check

- G-restore exact on all 15 units (agreement 1.00000, max |delta| 0.0000); no ⛔ or `!!` line in P5's log section.
- Each unit ran its pre-registered setting: lr ×0.25 (Hlr025), lr ×4 (Hlr4), 1000 steps (Hs1000), 25 tiles, draw 0.
- No fault found. F9 asked whether tuning could rescue F1 (the fused published model beating the fine-tune). F1
  already failed on 5 of 5 (fine-tuning ahead), so the best of four settings, which includes the recorded recipe,
  can only be further ahead: F9's failure follows from F1's.

## Descriptive, not a prediction: how far the released recipe is from the hindsight best (draw 0)

Best setting − recipe (n25), land-cover mIoU, one draw, chosen on the evaluation tiles (a bound, not a method):
LoveDA 0 (recipe best, 54.35), Potsdam +0.73 (lr ×4: 78.49 vs 77.76), Vaihingen +0.99 (lr ×4: 80.59 vs 79.60),
UAVid 0 (recipe best, 68.49; 1000 steps 68.46), DLRSD +6.17 (lr ×4: 49.36 vs 43.19).

The released recipe is within 1.0 of the best of four settings on 4 of 5, so the paper's fine-tuning numbers are not
an under-tuned straw man there (DECISIONS C10). DLRSD is the exception: a 4× learning rate adds +6.17 on draw 0, and
DLRSD also gained most from training the top 8 ViT blocks (F7: +5.55). Both say the recipe under-adapts on DLRSD
(17 classes; a tile is 0.07 M pixels, so 25 tiles carry far fewer labelled pixels than on the other datasets;
`results/revision_cpu/` R4). This is a reading of one draw, not a tested cause.
