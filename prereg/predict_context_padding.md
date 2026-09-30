# Pre-registration: context padding (give each tile its real neighbourhood)

**Written 30 Sep 2026, BEFORE any run.** `git log` is the timestamp. Not edited afterwards.
Script: `scripts/context_pad.py` (tests: `scripts/test_context_pad.py`, all pass on CPU).

## The idea, and why this project's own data predict it

Potsdam and Vaihingen tiles are 512×512 crops of large orthophotos. SAM 3 resizes every input to
1008×1008, so today each tile is **upsampled about 2×**: the model is given 1008² of input
carrying 512² of information, and sees nothing beyond the tile's edge.

We hand it instead the **1024×1024 window of the real orthophoto around the tile** and score only
the tile. Each pixel is then seen at about 1:1, with 4× the scene.

- **Our own measurement predicts the direction.** Sliding-window inference *removed* context
  (512 crops of a 1024 tile) and cost **−3.85 mIoU** on LoveDA. The follow-up showed the loss was
  not the presence gate: it was context (`SLIDING_WINDOW_RESULTS.md`). This is the same
  manipulation in the other direction.
- **The dominant remaining error is a context question.** At rung A, Potsdam is `tree` against
  `grass` (`ERROR_CEILINGS_RESULTS.md`: fixing that pair alone is worth +7.96), and no decision
  rule on SAM 3's scores reaches it (pair AUC 0.83). Whether a green patch is a lawn, a park or a
  tree row is partly visible only outside a 512 px crop.
- **No labels, no calibration.** Every arm uses the published config and the published τ.

## Arms (same tiles, same model, same config; only the image changes)

| arm | image given to SAM 3 | changes |
|---|---|---|
| **a** | the tile | nothing (the published pipeline) |
| **b** | the tile, mirror-padded to 1024, at the same offset as in c | scale only; no new content |
| **c** | the real 1024 window around the tile (shifted inside the image at borders) | scale **and** context |

The prediction is cropped back to the tile, so **exactly the same pixels are scored in every
arm** (asserted in the tests). **c − b is the value of context; b − a the value of scale.**

Datasets: **Potsdam** (2016 val tiles, 14 source images) is primary; **Vaihingen** (398 val tiles,
17 source images) is the replication. UAVid, LoveDA and DLRSD are **excluded by design**: their
images are whole frames or independent tiles with no surrounding orthophoto.

## Gates (a failure stops the run; nothing is interpreted)

- **G0.** Arm a reproduces the recorded baseline: Potsdam **57.83 ± 0.05**, Vaihingen
  **60.76 ± 0.05**.
- **G1.** The tiles reassemble into their source images with **full coverage and zero
  disagreeing pixels** where edge tiles overlap, under exactly one box order (the script refuses
  otherwise).
- **G2.** Smoke test on 1 source image (`--areas 1`) before the full run.

## Predictions

| | prediction | point estimate |
|---|---|---|
| **K1** ⭐ | Potsdam **c − a ≥ +1.0** mIoU, **and** c − b ≥ +0.5, **and** c beats a on ≥ 10 of 14 source images | c − a **+1.5** |
| **K2** | scale alone is small: **\|b − a\| < 1.0** on Potsdam | −0.3 |
| **K3** | `tree` + `grass` carry **≥ 50%** of the summed real-class IoU change in c − b on Potsdam | |
| **K4** | `car` does **not** gain from context: Potsdam `car` **c − a ≤ +0.5** (a small object seen at half the input pixels) | |
| **K5** | Vaihingen replicates: **c − a > 0** in both metrics, c beats a on ≥ 11 of 17 source images | |
| **K6** | full mIoU and catch-all-excluded mIoU agree in sign for c − a on both datasets | |

The headline metric is full mIoU; catch-all-excluded is reported beside it everywhere (§9h).
Uncertainty: a paired bootstrap over source images (2000 draws), printed by `report`.

## Branches, fixed now

| outcome | what we do |
|---|---|
| **K1 holds, K5 holds** | Report as a training-free, label-free improvement. Then, and only then: (1) `eval.py` end-to-end on arm c (`materialize`) and (2) a separate pre-registration for the levers on top, since evidence changes have been absorbed by lever 2 before (TTA, self-exemplars). |
| **K1 holds, K5 fails** | Potsdam-only; report both; no claim of generality. |
| **c − a > 0 but c − b ≈ 0** | The gain is scale, not context. Report as a resolution observation about the baseline, **not** as a contribution. |
| **c − b > 0 but b − a < 0 and c − a ≈ 0** | Context helps and scale costs, and they cancel. Report both effects; **no** new window size is tried to rescue it. |
| **c − a ≤ 0** | ⛔ **Closed.** A single tile already carries the context SAM 3 uses; the sliding-window loss was about too little context, and more does not help. Reported as the complement of that finding. |

⛔ **Not allowed after seeing the result:** a different window size, a different padding mode for
arm b, a different τ, or dropping a dataset.

## Cost

GPU only for `run`: about 0.9 s per tile per arm → Potsdam ~90 min for three arms, Vaihingen
~18 min. Nothing is stored except one small confusion matrix per source image per arm.
