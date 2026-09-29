# Feature screen -- /home/priyanshu/outputs/feat_potsdam

200 calibration tiles build prototypes; 300 held-out tiles scored; pair `tree` vs `grass`

## Gates

- F0 text pair AUC here 0.875 vs the self-exemplar screen's 0.874 ✅
- F1 calibration pixels: tree 46222, grass 60402 ✅

## Pair separability, held-out pixels

| source | pair AUC | text + α·proto AUC | α (fitted on calibration) | Δ vs text |
|---|---|---|---|---|
| text (SAM 3 head) | **0.875** | — | — | — |
| proto(sam3_vis) | 0.885 | **0.926** | 79 | +0.051 |
| proto(sam3_fpn0) | 0.713 | **0.884** | 38.9 | +0.010 |
| proto(dinov3) | 0.888 | **0.926** | 62.4 | +0.051 |

multi-class accuracy on real-class pixels: text argmax 82.3%  ·  proto(sam3_vis) 68.8%  ·  proto(sam3_fpn0) 37.4%  ·  proto(dinov3) 73.0%

## Predictions (prereg/predict_feature_separability.md)

- **P1** some text + α·proto gains ≥ +0.05 AUC: **HOLDS** (best sam3_vis: +0.051)
- **P2** fpn0 ≥ vis: **FAILS** (0.713 vs 0.885)
- **P3** dinov3 > sam3_vis: **HOLDS** (0.888 vs 0.885)
- **P4** prototypes below text on multi-class accuracy: **HOLDS**

**BRANCH: P1 holds via sam3_vis (SAM 3 features -> the loss is in TEXT GROUNDING).**
