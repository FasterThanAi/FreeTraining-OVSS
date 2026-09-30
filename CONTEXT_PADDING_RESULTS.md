# Context padding: +4.20 on Potsdam and +2.79 on Vaihingen, with no labels and no calibration

**30 Sep 2026.** Pre-registered in `prereg/predict_context_padding.md` (`9baed83`) before any
run. Script `scripts/context_pad.py`. Every arm uses the published config and the published τ;
nothing is fitted.

**The idea.** Potsdam and Vaihingen tiles are 512² crops of larger orthophotos, and SAM 3
resizes every input to 1008², so each tile is upsampled about 2× and the model sees nothing past
its edge. Arm **c** instead gives SAM 3 the real 1024² window of the orthophoto around the tile
and scores only the tile. Arm **b** gives the tile mirror-padded to 1024² (same scale as c, no new
content). The prediction is cropped back, so **all arms score exactly the same pixels**.

## 1. Gates

| gate | Potsdam | Vaihingen | |
|---|---|---|---|
| G0: arm a reproduces the recorded baseline (± 0.05) | **57.87** vs 57.83 | **60.75** vs 60.76 | ✅ both |
| G1: tiles reassemble, one box order, zero disagreeing px | 5,246,208 overlapping px, **0** disagree | 3,129,348, **0** disagree | ✅ both |
| G2: smoke test on one source image first | `2_13`: c − a +5.61 | — | ✅ |

## 2. The result

| | Potsdam (2016 tiles, 14 images) | Vaihingen (398 tiles, 17 images) |
|---|---|---|
| a  the tile *(published)* | 57.87 / 66.05 | 60.75 / 71.62 |
| b  tile, mirror-padded | 54.12 / 62.29 | 57.40 / 67.92 |
| ⭐ **c  real context** | ⭐ **62.07 / 71.11** | ⭐ **63.54 / 75.13** |
| ⭐ **c − a** | ⭐ **+4.20** (excl. **+5.05**), CI [+3.49, +4.95], **14/14** images | ⭐ **+2.79** (excl. **+3.51**), CI [+1.16, +4.20], **15/17** |
| c − b | +7.95, 14/14 | +6.14, 17/17 |
| b − a | −3.75, 0/14 | −3.35, 3/17 |

*(mIoU / catch-all-excluded mIoU. CI: paired bootstrap over source images, 2000 draws.)*

> ⭐⭐ **Giving SAM 3 the orthophoto around each tile raises Potsdam from 57.87 to 62.07 and
> Vaihingen from 60.75 to 63.54, with no labels, no calibration and no change to the model.**
> Every Potsdam source image improves, and 15 of 17 Vaihingen images do.

**For scale, against this project's own labelled method:**
- **Potsdam:** both levers give **+5.67** end to end and need ~200 labelled tiles. Context gives
  **+4.20** with none.
- **Vaihingen:** both levers give **+2.26** end to end, fitted on 344 labelled tiles. Context gives
  **+2.79** with none, which is **more than the calibrated method**.

⚠️ Not yet measured: whether the two **add**. Evidence-side changes have been absorbed by lever 2
before (test-time augmentation, self-exemplars). That is a separate pre-registration.

### Per class, c − a

| class | Potsdam | Vaihingen |
|---|---|---|
| road | +0.11 | +1.80 |
| building | +4.07 | +3.12 |
| ⭐ **grass** | **+6.64** | ⭐ **+7.23** |
| ⭐ **tree** | ⭐ **+10.33** | +2.89 |
| car | +4.12 | +2.49 |
| `clutter` *(catch-all)* | −0.05 | −0.79 |

⭐ **The starved green class gains most on both datasets**: Potsdam `tree` (+10.33; recall-starved
at 38.6%) and Vaihingen `grass` (+7.23; recall-starved at 57.1%). These are the mirror-image
failures recorded in `VAIHINGEN_RESULTS.md` §4, and `tree`/`grass` is the pair
`ERROR_CEILINGS_RESULTS.md` found no rule on SAM 3's scores could separate (AUC 0.83). ⭐ **Context
is the "new evidence" that result said was required**, and it comes from SAM 3 itself, with no
second model. Every real class gains on both datasets; the catch-all does not.

## 3. Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| ⭐ **K1** | Potsdam c − a ≥ +1.0, c − b ≥ +0.5, c wins ≥ 10/14 images | **+4.20**, +7.95, **14/14** | ✅ **HOLDS** *(point estimate +1.5 was 2.8× too low)* |
| **K2** | scale alone is small: \|b − a\| < 1.0 | **−3.75** | ⛔ **FAILS** |
| **K3** | `tree` + `grass` ≥ 50% of the real-class change in **c − b** | 19.99 of 44.09 = **45%** | ⛔ **FAILS** *(in c − a it is 67%)* |
| **K4** | `car` does not gain: c − a ≤ +0.5 | **+4.12** | ⛔ **FAILS** |
| ⭐ **K5** | Vaihingen c − a > 0 in both metrics, c wins ≥ 11/17 | **+2.79 / +3.51, 15/17** | ✅ **HOLDS** |
| **K6** | full and catch-all-excluded agree in sign | yes, both datasets | ✅ **HOLDS** |

**Branch that applies:** *K1 and K5 hold* → report as a training-free, label-free improvement;
then (1) verify arm c end to end with the unmodified `eval.py`, and (2) pre-register the levers on
top.

### ⛔ What failed, and what it means

- **K4 was wrong in direction.** I expected cars, seen at half the input pixels, to lose. They gain
  +4.12 / +2.49. The 2× upsampling of today's pipeline was not buying small-object detail.
- ⚠️ **K2 failed, and it exposes a flaw in arm b.** Mirror padding costs 3.75 and 3.35, heavily on
  `road` (−10.09 Potsdam) and `building` (−6.02). Given that K4 shows the lower scale does *not*
  hurt, the likeliest cause is the mirroring itself: mirrored roads and buildings form shapes that
  do not exist. **So arm b is not a neutral scale control, and c − b (+7.95, +6.14) overstates the
  value of context.** The pre-registration fixed the padding mode and forbids changing it
  afterwards, so the arm stays as run.
  ⭐ **The claim does not rest on arm b.** c − a is the published pipeline against the deployable
  one, and it clears its gate on both datasets.
- **K3 fails as specified** (45% of c − b), because arm b's damage is spread over `road` and
  `building`. On c − a, the comparison that does not depend on arm b, `tree` + `grass` are 67% of
  the Potsdam gain.

⚠️ **Open question:** is the gain context, or the 1:1 input scale? Arm b cannot answer it. A clean
control is a tile **downsampled 2× and back up** (the resolution of arm c, with no context and no
padding artefact). If it matches arm a, the gain is context. **To be pre-registered before it runs.**

## 4. Novelty, stated carefully

⛔ **The technique is not new.** Predicting on a larger window and keeping the centre is U-Net's
overlap-tile strategy (Ronneberger et al., 2015), standard in supervised remote-sensing inference.
**Cite it; claim no priority.**

⭐ **The finding is new, as far as we know.** Training-free open-vocabulary pipelines on these
benchmarks (SegEarth-OV3, ProC-SAM3, CoCo-SAM3) evaluate each 512² tile in isolation, because
that is how the benchmark ships. **The context that tiling removes is worth +4.20 and +2.79 mIoU
for SAM 3, more than a labelled calibration method gains on Vaihingen, and it is available at
inference in any real deployment**: the orthophoto exists before anyone tiles it.

⚠️ **Fair-comparison caveat, to state in the paper.** Arm c uses unlabelled neighbouring pixels of
the same split. No label crosses a tile boundary, and every tile is scored on its own pixels only.
But it is a **different inference protocol** from the published tile-by-tile one, so it must be
reported as a protocol finding beside the published numbers, never as a like-for-like
leaderboard entry.

## 5. ✅ Verified end to end on Vaihingen: `eval.py` reads 63.58 against a predicted 63.54

`context_pad.py materialize --arm c` wrote the 398 windows with labels set to *ignore* outside
each tile, and the **unmodified** `eval.py` scored them.

| class | predicted | **`eval.py`** | Δ |
|---|---|---|---|
| impervious surface | 77.80 | 77.87 | 0.07 |
| building | 90.34 | 90.30 | 0.04 |
| low vegetation | 59.32 | 59.35 | 0.03 |
| tree | 77.05 | 77.05 | 0.00 |
| car | 71.16 | 71.30 | 0.14 |
| clutter | 5.59 | 5.61 | 0.02 |
| **mIoU** | **63.54** | ⭐ **63.58** | **0.04** |

⭐ **Vaihingen: 60.76 → 63.58 (+2.82) by the official evaluator, with no labels**, against the
labelled two-lever method's verified +2.26 on the same tiles. ⭐ **aAcc 81.26 → 83.55 (+2.29)**:
the picture improves, not only the class average.

## 5b. ✅ Verified end to end on Potsdam: `eval.py` reads 62.08 against a predicted 62.07

| class | predicted | **`eval.py`** | Δ |
|---|---|---|---|
| impervious surface | 73.81 | 73.78 | 0.03 |
| building | 88.91 | 88.93 | 0.02 |
| low vegetation | 63.90 | 63.91 | 0.01 |
| tree | 47.96 | 47.95 | 0.01 |
| car | 80.95 | 80.98 | 0.03 |
| clutter | 16.91 | 16.92 | 0.01 |
| **mIoU** | **62.07** | ⭐ **62.08** | **0.01** |

⭐ **Potsdam: 57.83 → 62.08 (+4.25) by the official evaluator, no labels.** Max per-class gap
0.03, the tightest agreement in the project. Both context results are now pipeline-verified.

⚠️ `tree` still sits at **95.71% precision and 49.0% recall** under context: it fires correctly
and still misses half the trees. So lever 2's target is not gone. Whether it still pays on top is
`prereg/predict_context_levers.md`, and this is a reason to run it, not a result.

## 7. ⭐⭐ It is the CONTEXT: the controls (`prereg/predict_context_controls.md`, `c887994`)

Two arms put the true tile at exactly arm c's position, surrounded by something else:
**f** = one flat colour (apparent size only), **e** = real imagery from a **different** source
image (realistic, but the wrong neighbourhood).

| | Potsdam | Vaihingen |
|---|---|---|
| a  the tile | 57.87 | 60.75 |
| f  flat colour around it | 57.64 | 60.15 |
| e  WRONG neighbourhood around it | 59.35 | 60.67 |
| c  RIGHT neighbourhood | **62.07** | **63.54** |

**The +4.20 (Potsdam) splits cleanly into three steps:**

| step | Potsdam | Vaihingen | what it is |
|---|---|---|---|
| f − a | **−0.23** [−0.92, +0.38], 5/14 | **−0.60** [−1.38, +0.05], 6/17 | apparent size alone: **nothing** |
| e − f | +1.71 [−0.11, +3.83], 11/14 | +0.52 [−1.24, +2.36], 9/17 | any realistic surroundings: small, not significant |
| ⭐ **c − e** | ⭐ **+2.73** [+0.94, +4.38], **12/14** | ⭐ **+2.87** [+1.80, +3.97], **15/17** | ⭐ **the RIGHT neighbourhood** |

> ⭐⭐ **Scale contributes nothing, and the largest single part of the gain on both datasets is
> having the tile's own neighbourhood rather than someone else's.** The claim is context, and
> arms e and f are its controls.

### Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| ⭐ **R1** | Potsdam c − e ≥ +1.0, c beats e on ≥ 10/14 | **+2.73, 12/14** | ✅ **HOLDS** |
| **R2** | Potsdam c − f ≥ +1.0, ≥ 10/14 | **+4.44, 14/14** | ✅ **HOLDS** |
| **R3** | f − a within [−1.5, +1.0] | **−0.23** (point was −0.3) | ✅ **HOLDS** |
| **R4** | Vaihingen c − e > 0 and c − f > 0 | **+2.87, +3.40** | ✅ **HOLDS** |
| **R5** | `tree` has the largest c − e on Potsdam | ⛔ `tree` has the **smallest** (+0.68); `building` the largest (+6.63) | ⛔ **FAILS** |

### ⭐ R5's failure is the most informative row: two kinds of context

| class | e − f *(any realistic surroundings)* | c − e *(the right neighbourhood)* |
|---|---|---|
| **tree** | ⭐ **+9.42** (Vaihingen +1.08) | +0.68 (+1.14) |
| **grass** | ⭐ **+6.32** (Vaihingen **+5.10**) | +1.07 (+2.13) |
| **building** | −2.67 (−2.13) | ⭐ **+6.63** (+3.53) |
| **road** | −1.25 (−1.77) | ⭐ **+3.15** (Vaihingen **+8.24**) |
| **car** | +1.57 (+1.66) | ⭐ +2.77 (+1.87) |

- ⭐ **Vegetation needs *a scene*, not *its* scene.** `tree` and `grass` recover almost all of their
  gain from any realistic surroundings: a green patch among other aerial imagery is judged
  differently from a green patch on its own.
- ⭐ **Buildings and roads need *their own* neighbourhood.** With the wrong one they are
  **worse** than on a flat colour, and with the right one they gain most. The plausible
  mechanism, not yet measured: these are the classes cut by tile borders, and only the real
  neighbourhood completes the roof or the road across the edge.
- ⛔ I predicted `tree` would need the specific neighbourhood most. It needs it least.

⚠️ Donors come from the same city and sensor, so arm e is realistic imagery of the same kind of
scene. That makes c − e a **conservative** estimate of the neighbourhood's value.

## 8. Next

1. ✅ Potsdam and Vaihingen end to end (§5, §5b).
2. ✅ Context vs scale controls (§7).
3. ⏳ Levers on top of context: `prereg/predict_context_levers.md` (`c887994`), Potsdam.
