# Research direction: label-free map-context adaptation of a frozen open-vocabulary model

**5 Nov 2026.** Successor to the calibration line after review v6 (`CLAUDE.md`). Working name **MapCtx**.

## 1. Why a new direction

Three human reviews of the calibration-and-context draft agreed on two fatal points:

1. The method needs about 200 labelled **target-domain** tiles, which contradicts the open-vocabulary setting.
2. Its parts (per-class thresholds, logit-type scaling, overlap-tile inference) are known.

The one result no reviewer questioned was the label-free one: giving SAM 3 the real neighbourhood of a tile raises
real-class mIoU on four pipelines (+2.75 to +5.31 on Potsdam), and controls attribute the gain to the true
neighbourhood (`CONTEXT_PADDING_RESULTS.md`, `SPILLOVER_RESULTS.md`).

The new direction builds only on that result and uses **zero target labels**.

## 2. The problem, as measured in this project

The benchmarks evaluate each tile in isolation. Bringing the neighbourhood in by enlarging the input window has three
measured costs.

| cost | evidence |
|---|---|
| **Resolution.** A larger window shrinks the tile. | LoveDA: content gain c − f +2.19, yet c − a only +0.67 n.s. SegEarth-OV on Vaihingen: c − a −3.57, which becomes +0.61 at matched scale. ConInfer breaks at 896 px. |
| **Spillover.** A misleading surround paints classes onto the tile. | SAM 3 assimilates the surround's class (grass +8.43 pp, +10.2 pp on grass-free tiles). ConInfer contrasts it (tree −10.8 / −13.9). |
| **Coupling.** The presence gate and the dense maps must see the same view. | Presence swap: context presence with tile-only dense maps costs −5.25. |

Existing work handles context only partly:

- **Lim et al., IEEE Access 2026:** windows inside one image, CLIP, training-free.
- **OV-Stitcher, CVPR 2026 Findings** (arXiv 2604.08110): stitches sub-image features inside one image, CLIP, natural images.
- **ConInfer:** a mixture model over the batch.
- **Remote SAMsing** (2026): merges masks across tile edges at inference.
- **Supervised remote sensing:** Ding et al., TGRS 2022; Liu et al., ICCV 2023 (GeoAgent).

None of these learns, **without labels**, to use context from **outside** the benchmark image while staying robust to
misleading neighbours.

## 3. Core hypothesis

> A small module on top of a frozen open-vocabulary model can learn, from unlabelled orthophotos alone, to bring each
> tile the context of its neighbours at the tile's own resolution. It is trained on the agreement and disagreement
> between the tile's native view and its context view, and on counterfactual neighbour swaps. It should keep the
> context gain without the resolution cost and without spillover.

## 4. Architecture (proposal; nothing built yet)

**Frozen.** SAM 3 runs once per tile at native scale and produces per-class score maps, per-class presence and image
features. These outputs are cached. At test time **no window pass is needed**: neighbours are just other tiles of the
same map, each already processed once.

**Trainable** (small, class-agnostic, so any vocabulary works):

| module | operation | measured reason |
|---|---|---|
| M1 cross-tile context | the target tile's patch tokens attend to the patch tokens of neighbouring tiles (graph over the map) | context without the resolution cost |
| M2 local presence field | a per-class spatial presence map replaces SAM 3's single image-level presence score | the single score vetoes whole tiles and carries the spillover |
| M3 shared per-class refinement | one network applied to each class channel, conditioned on that class's text embedding | keeps open vocabulary; a channel-wise design generalises to unseen names |

**Training signals, all label-free:**

1. **Cross-view self-distillation.**
   - Teacher, used during training only: the tile's native view and its context-window view.
   - Where the two views agree confidently, the module is trained to keep that answer.
   - Where they disagree, the training target is chosen by rules fixed in advance (phase 0 measures whether the
     disagreement locates the errors).
2. **Selective counterfactual neighbours.** Neighbours are swapped for tiles from other orthophotos. A class is
   penalised only where it rises inside the target **and** the target's own native evidence does not support it.
   This is selective so that the module cannot simply learn to ignore context.
3. **Neighbour dropout,** so isolated tiles still work.

**Precedent for the setting.** Training a module on unlabelled imagery while staying annotation-free is what
SegEarth-OV's SimFeatUp does (trained on unlabelled images), so the setting is accepted in this literature.

## 5. What would be new (to be verified by a full literature survey)

1. Label-free learning of cross-tile context for a frozen open-vocabulary segmenter, using the map outside the
   benchmark image.
2. A local, text-conditioned presence field that controls how neighbours affect a tile.
3. Selective counterfactual-neighbour training against spillover, a hazard we measured in two opposite forms.

**Not claimed:** context at inference as such, neighbour-aware attention, frozen backbone plus adapter, and
text-conditioned shared decoders. All have precedents.

## 6. Evaluation built from the review rules (`CLAUDE.md`, review v6)

- **Zero target labels** everywhere. Labels are used only to score.
- **Cross-domain arm:** train the module on unlabelled Potsdam, test on Vaihingen, LoveDA and GID.
- **Seen and unseen class names:** the module is trained with one vocabulary and tested with another.
- **Robustness:** real, missing and misleading context arms. Report spillover S_k as well as mIoU.
- **Cost table:** s/tile, GPU memory, SAM 3 forward passes (the target is one pass per tile).
- **Baselines:**
  - SegEarth-OV3 as published, and with the context window (arm c);
  - Lim et al.-style in-image context;
  - OV-Stitcher-style stitching;
  - ConInfer;
  - the training-free fusions from phase 0.
  - A label-using reference, clearly labelled as a different setting: few-shot textual inversion (alphaxiv
    2607.25563) and a SegFormer student.
- **Statistics:** scene-unit intervals and both metrics, as before.

## 7. Plan with kill gates

| phase | question | cost | kill rule |
|---|---|---|---|
| 0 | room and a label-free signal between the two views (`prereg/predict_mapctx_phase0.md`) | CPU, existing caches | P1 fails → no arbiter |
| 1 | cache SAM 3 features per tile; a minimal M1 trained by self-distillation on Potsdam; test on held-out Potsdam images and on Vaihingen | 1 GPU pass per dataset; small training | must beat c and G with zero labels |
| 2 | add M2 and counterfactual training; measure spillover | GPU, small | spillover down without losing the gain |
| 3 | cross-domain, unseen classes, LoveDA and GID | GPU | rules of §6 |
| 4 | literature survey before writing; paper | — | — |

**Backup direction** if phase 0 or 1 fails: zero-target-label calibration learned across datasets. A calibrator is
meta-trained on four datasets and applied without labels to the fifth. Its ceiling is known from
`THRESHOLD_LAW_RESULTS.md`: the threshold curve must be estimated to ±0.05.
