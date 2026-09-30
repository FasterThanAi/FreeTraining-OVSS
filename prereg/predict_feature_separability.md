# Pre-registration: do the image FEATURES separate grass from tree better than the text head?

**Committed 29 Sep 2026, before any feature has been extracted.** The script
`scripts/feature_screen.py` is committed with this file.

## The question, plainly

SAM 3 works in two stages:

1. A **vision encoder** turns the image into a grid of feature vectors. It does this **before it
   knows which word we asked about**.
2. A **text-conditioned head** reads those features together with the prompt ("tree") and outputs
   a score per pixel.

Everything this project has tuned acts on stage 2 or after it: thresholds, scales, words, box
exemplars. On Potsdam the stage-2 scores separate `tree` from `grass` at a pair AUC of **0.874**
(`SELF_EXEMPLAR_RESULTS.md`, arm T). Five different interventions left that number unchanged.

**Is the grass/tree distinction already present in the stage-1 features, and lost at stage 2? Or
is it absent from the image representation altogether?** Two sources answer it:

- **SAM 3's own encoder features**: `backbone_out['vision_features']` (72×72×256) and the finest
  FPN level `backbone_fpn[0]` (288×288×256). Both are prompt-independent.
- **DINOv3 ViT-L/16 SAT-493M**, a satellite-pretrained model, as the outside source.

## Protocol, fixed here

**Tiles.**

- The 200 calibration stems of the recorded Potsdam deployment
  (`results/explainer/potsdam.json`) **build the prototypes**.
- The same 300 held-out stems as the self-exemplar screen (seed 0, drawn from the non-calibration
  tiles) **are scored**.

**Pixels.** 1500 labelled pixels per tile, drawn at random (seed 0) from each tile's labelled
pixels. Every source is read at **the same pixel coordinates**, so all comparisons are paired.

**Scores per pixel, and the pair statistic for `tree` vs `grass`:**

| source | pair statistic |
|---|---|
| **text**: SAM 3's per-class score (the pipeline, arm T) | log s_tree − log s_grass |
| **proto(X)**: cosine to each class prototype, X ∈ {sam3_vis, sam3_fpn0, dinov3} | cos(f, p_tree) − cos(f, p_grass) |
| **text + α·proto(X)** | α fitted on the **calibration** pixels (grid of 41 values) to maximise the pair AUC; then applied unchanged to the held-out pixels |

**Prototypes.** A prototype is the mean of the L2-normalised features of a class's calibration
pixels. No weights are trained, and no held-out label is used to build anything.

## Gates

| gate | condition |
|---|---|
| **F0** | the text score recomputed here reproduces the pair AUC of arm T in the self-exemplar screen (0.874) within **0.02** |
| **F1** | every source gives ≥ 50 calibration pixels of both `tree` and `grass` |

## Predictions

| | prediction |
|---|---|
| **P1** ⭐ | for at least one source X, **text + α·proto(X)** raises the held-out pair AUC by **≥ +0.05** over text alone (0.874 → ≥ 0.924) |
| **P2** | proto(sam3_fpn0) ≥ proto(sam3_vis): the finer level separates better |
| **P3** | proto(dinov3) > proto(sam3_vis) |
| **P4** | the prototype's multi-class accuracy on real-class pixels is **below** text's. Prototypes help as a second opinion, not as a replacement |

⚠️ **My prior on P1 is uncertain, about 50%.** A satellite-pretrained model is plausibly better at
vegetation texture than a text-grounded head. But at 5 cm GSD, low grass and tree crowns share
colour and differ mainly by texture and height, and height is not in an RGB image.

## Branches

- **P1 holds for SAM 3's own features** → the loss is in *text grounding*. The next step is a
  **prototype head** inside SAM 3: its own features, the same calibration budget, fused before the
  argmax, evaluated on top of both levers. It gets its own pre-registration.
- **P1 holds only for DINOv3** → the information is absent from SAM 3 and present in DINOv3. Then
  DINOv3 prototypes are fused in as a second evidence source. That overlaps ConInfer, which must
  be cited.
- **P1 fails for every source** → the grass/tree error is **not recoverable from appearance
  features at this resolution**, which bounds the remaining headroom. **Closure: no further
  feature sources and no learned classifiers under this line.**
