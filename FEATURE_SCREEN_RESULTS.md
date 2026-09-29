# Do SAM 3's image features know tree from grass better than its text head? Yes, narrowly

**29 Sep 2026.** Pre-registered in `prereg/predict_feature_separability.md` (`3b13914`).

- Prototypes (the mean feature of each class) are built from the 200 calibration tiles.
- 300 held-out Potsdam tiles are scored, at 1500 identical pixels per tile for every source.

| source | pair AUC | text + α·proto | Δ vs text |
|---|---|---|---|
| text (SAM 3's prompt-conditioned head) | **0.875** | — | — |
| proto(SAM 3 `vision_features`, prompt-free) | **0.885** | **0.926** | **+0.051** |
| proto(DINOv3 SAT-493M) | 0.888 | 0.926 | +0.051 |
| proto(SAM 3 `backbone_fpn[0]`) | 0.713 | 0.884 | +0.010 |

Multi-class accuracy on real-class pixels:

| source | accuracy |
|---|---|
| text | 82.3% |
| proto(SAM 3 vis) | 68.8% |
| proto(DINOv3) | 73.0% |
| proto(fpn0) | 37.4% |

Gates:

- F0: the text AUC here is 0.875, against 0.874 in the self-exemplar screen. ✅
- F1: 46k `tree` and 60k `grass` calibration pixels. ✅

| | prediction | |
|---|---|---|
| P1 | text + α·proto gains ≥ +0.05 | ✅ **by 0.001** (+0.051) |
| P2 | fpn0 ≥ vis | ⛔ 0.713 vs 0.885. The finest level is low-level detail, not semantics |
| P3 | DINOv3 > SAM 3 vis | ✅ by 0.003, a tie in practice |
| P4 | a prototype alone is below text | ✅ it is a second opinion, not a replacement |

## What it means

1. **SAM 3's prompt-free features already rank tree against grass slightly better than its own
   text head does** (0.885 vs 0.875), even with a plain mean prototype. Part of the distinction is
   lost in *text grounding*.
2. **DINOv3 adds nothing over SAM 3's own features.** The second model and its licence are not
   needed.
3. **Every earlier intervention left the pair AUC unchanged; this one moves it.** That matters
   because a per-class scale cannot change a pair AUC (a scale shifts log `s_tree` − log `s_grass`
   by a constant), so lever 2 cannot absorb this gain the way it absorbed the other five.
4. ⚠️ **The pass is marginal** (+0.051 against a +0.05 bar), and AUC is not mIoU. The real test is
   `prereg/predict_prototype_head.md`: does the fused head raise mIoU **on top of both levers**?
