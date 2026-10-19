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

## 8. ⭐⭐ Context and the levers ADD (`prereg/predict_context_levers.md`, `c887994`)

Cache of arm c (`measure_discard_rate.py --cache-full --cache-stride 2`, τ 0.1): **mIoU 62.07**,
exactly arm c, so **G0 passes**. Then `argmax_reorder.py` with every setting of the recorded tile
run (τ 0.1, 5 folds, seed 0, objective `real`, 40k px subsample, range 0.40–2.50), so each fold
holds the same tiles as `results/week4/argmax_reorder_potsdam.md`.

| fold | tile: A / C | **context: A / B / C** | **C(context) − C(tile)** |
|---|---|---|---|
| 1 | 58.33 / 62.59 | 62.79 / 61.91 / **65.78** | **+3.19** |
| 2 | 58.00 / 63.21 | 62.14 / 61.87 / **66.49** | **+3.28** |
| 3 | 57.35 / 63.40 | 62.66 / 62.87 / **66.93** | **+3.53** |
| 4 | 57.88 / 64.07 | 61.16 / 61.40 / **65.22** | **+1.15** |
| 5 | 57.65 / 63.24 | 61.41 / 61.43 / **65.76** | **+2.52** |
| **mean** | 57.84 / 63.30 | 62.03 / 61.90 / **66.04** | ⭐ **+2.73 ± 0.96**, 5/5 |

✅ The pairing is real: A(context) − A(tile) per fold is +4.46 / +4.14 / +5.31 / +3.28 / +3.76,
mean **+4.19**, which is the full-split +4.20.

> ⭐⭐ **After both levers, context still adds +2.73 mIoU on every fold (mean − 2sd +0.81).
> Context and the levers are NOT substitutes.** Potsdam's best 5-fold figure moves from 63.30 to
> **66.04**. This is the first evidence-side change in the project that lever 2 does not absorb
> (test-time augmentation and self-exemplars both were).

### Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| **L1** | C − A ≥ +2.0 on context, every fold positive | **+4.00** (+2.99 to +4.35), 5/5 | ✅ **HOLDS** |
| **L2** | lever 2 partly absorbed: C − B on context < +4.86 | **+4.14 ± 0.33** | ✅ **HOLDS** *(far less absorbed than the +2.5 point estimate)* |
| ⭐ **L3** | C(context) − C(tile) ≥ +1.0 in 5/5 folds | **+2.73**, all five ≥ +1.15 | ✅ **HOLDS** |
| **L4** | `tree`'s fitted scale smaller on context | **3.55** vs 4.04 on the tile | ✅ *holds, but see the boundary note* |

### ⚠️ Three things that must travel with this number

1. ⛔ **Gate G1 failed narrowly.** The search-subsample check reads **0.197** against a 0.15 bar,
   all of it in fold 5 (the other folds are ≤ 0.08). This does **not** affect the scores: every rung
   is evaluated exactly over all pixels, and the subsample only steers the search for `w`. A
   noisier search can find a worse `w`, never a held-out score that is too high. But the
   pre-registration listed it as a gate, so it is reported as failed, not waived.
2. ⚠️ **Lever 1 does nothing on context** (B − A **−0.14 ± 0.47**, against +0.59 on the tile). The
   threshold has little left to fix once context is there. **The whole lever gain on context is
   lever 2.**
3. ⚠️ **`tree` is at the ceiling (2.50 before renormalising) in 5/5 folds**, as it was on the tile,
   so +4.14 may be an underestimate and L4's comparison is between two clamped values. The
   pre-registration forbids adding a wider range after seeing this, so none is run.
   ⚠️ `building`'s scale spreads 37% across folds (1.38 in fold 5). The decisive classes are stable
   (`tree`, `grass`, `car` within 7%), and the gain holds to ± 0.33: non-uniqueness, not
   overfitting (the project's standing reading, `ARGMAX_SCALING_RESULTS.md`).

| Δ IoU, C over B on context | road | building | grass | tree | car | clutter |
|---|---|---|---|---|---|---|
| | +0.78 | +0.38 | +4.41 | ⭐ **+17.55** | +1.30 | +0.41 |

⭐ **`tree` still gains +17.55 from lever 2 after context** (against +21.56 on the tile). Context
moved `tree` from 37.6 to 48.0 by recovering it from realistic surroundings (§7), and lever 2 then
takes it further. The two reach different parts of the same class.

⛔ **Cached-histogram result. By this project's rule it is a prediction until `eval.py`
reproduces it** (§9).

## 9. ✅✅ VERIFIED END TO END: context + both levers, `eval.py` 65.79 against a predicted 65.75

`reorder_deploy.py` on the context cache (200 calibration tiles, seed 0, 1816 held out), then three
unmodified `eval.py` passes on the windows.

| rung | predicted | **`eval.py`** | Δ | tiles, recorded `eval.py` | **context − tiles** |
|---|---|---|---|---|---|
| A published τ | 61.97 | **61.98** | 0.01 | 57.60 | ⭐ **+4.38** |
| B + per-class τ | 62.05 | **62.07** | 0.02 | 58.35 | **+3.72** |
| ⭐ **C + both levers** | 65.75 | ⭐ **65.79** | 0.04 | 63.27 | ⭐ **+2.52** |

| class, rung C | predicted | `eval.py` | Δ |
|---|---|---|---|
| impervious surface | 75.70 | 75.55 | 0.15 |
| building | 89.03 | 89.08 | 0.05 |
| low vegetation | 68.24 | 68.42 | 0.18 |
| tree | 64.66 | 64.71 | 0.05 |
| car | 83.44 | 83.33 | 0.11 |
| clutter | 13.70 | 13.63 | 0.07 |

Every class at every rung within **0.18**.

> ⭐⭐ **Potsdam, same 1816 held-out tiles, official evaluator: the published pipeline 57.60 →
> context alone 61.98 → context + both levers 65.79. Total +8.19 mIoU**, of which context
> contributes +4.38 with no labels and the levers +3.81 on top. The previous best verified Potsdam
> result (tiles + both levers, 63.27) is beaten by **+2.52**. aAcc 76.99 (tiles, rung A) → 79.92
> (context) → **82.48** (context + levers), against 80.76 for tiles + levers.

- ⭐ **Lever 2 is not absorbed.** On the held-out tiles it adds +3.72 on context (B → C) against
  +4.92 on the tile. `tree` goes 47.82 → **64.71** (recall 49.0 → 71.1). Context and lever 2 repair
  different parts of the same class.
- ⚠️ **Lever 1 adds +0.09 on context** (+0.75 on the tile): the threshold has almost nothing left to
  fix once context is there, matching the 5-fold result (−0.14).
- ⚠️ `clutter` (the unscored catch-all) falls 16.38 → 13.63 under the levers, as on the tile; the
  fit objective excludes it.
- ⚠️ **Pairing check still owed:** the tile row is the recorded deployment
  (`~/splits/potsdam_reorder_heldout.txt`). Both splits come from the same seed, calibration size
  and tile names, so they should be identical; confirm with
  `cmp ~/splits/potsdam_ctx_heldout.txt ~/splits/potsdam_reorder_heldout.txt`. Rung A agrees with
  that: +4.38 here against +4.25 on the full split.

## 9b. Vaihingen: context + both levers, train → val (`prereg/predict_context_levers_vaihingen.md`, `8477f34`)

⚠️ Added at the user's request **after** the Potsdam result; the pre-registration says so. Caches:
val **63.54** (= arm c, **G0 passes**), train **63.46** (tiles: 60.91, so context gives +2.55 on
train too). Discard 7.42% val vs 7.68% train (ratio 1.03): a fair transfer.

`scale_transfer.py`, fitted on 344 train tiles, evaluated exactly on all 398 val tiles:

| arm | context (cache) | tiles (recorded) | context − tiles |
|---|---|---|---|
| A published τ | 63.54 | 60.75 | +2.79 |
| B + per-class τ (lever 1) | **65.12** | 62.74 | **+2.38** |
| C + per-class scale (lever 2) | ⭐ **64.90** *(`eval.py` 64.90)* | 63.02 *(eval.py)* | **+1.88** |
| D fitted on val (a bound) | 66.17 | — | |

| class | published | lever 1 | lever 2 | Δ C − B |
|---|---|---|---|---|
| road | 77.80 | 81.50 | 81.25 | −0.25 |
| building | 90.34 | 91.05 | 89.80 | −1.25 |
| grass | 59.32 | 63.08 | 64.15 | +1.07 |
| tree | 77.04 | 77.66 | 77.39 | −0.26 |
| car | 71.17 | 72.10 | 72.08 | −0.02 |
| clutter | 5.60 | 5.34 | 4.74 | −0.60 |

Permutation control: real +1.36, shuffled mean +0.82, p95 +1.76; **29.0% of shuffles match or
beat it**. ⛔ Lever 2's specific assignment does **not** transfer on Vaihingen, with or without
context.

✅✅ **Verified end to end: `eval.py` reads 64.90 against a predicted 64.90.** Per class: road
81.26 / 81.25, building 89.80 / 89.80, grass 64.14 / 64.15, tree 77.41 / 77.39, car 72.11 / 72.08,
clutter 4.72 / 4.74: **max 0.03**. aAcc **85.89** (tiles + both levers: 84.08; context alone: 83.55).
**Vaihingen 60.76 → 64.90 (+4.14) on the official evaluator.**

### Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| ⭐ **V1** | context + both levers beats tiles + both levers (63.02) by ≥ +1.0 | **64.90** (`eval.py`), **+1.88** | ✅ **HOLDS** |
| **V2** | lever 1 adds < +1.0 on context | ⛔ **+1.58** | ⛔ **FAILS** |
| **V3** | lever 2 small (< +1.0) and fails its permutation control | **−0.22**, 29.0% match | ✅ **HOLDS** |
| **V4** | full and catch-all-excluded agree in sign | +1.88 full; real-class mean 76.93 vs 74.43 (+2.50) | ✅ |

⭐ **V2's failure is informative: on Vaihingen, unlike Potsdam, lever 1 still pays on top of
context (+1.58).** The fit sets `road` τ to 0.000 and `grass` to 0.010: it stops discarding the two
classes that lose most pixels to the threshold even with context (`grass` 13.4%, `road` 12.0% of
their pixels). On Potsdam lever 1 was +0.09: there, context's gain came through `tree`, which lever 2
reaches, not the threshold.

⭐ **So the two datasets need different levers on top of context, matching their tile-level
behaviour**: Potsdam's deficit is lost at the argmax (lever 2), Vaihingen's below the threshold
(lever 1). The best Vaihingen configuration is **context + lever 1 (65.12, cache)**; lever 2 costs
0.22 there. ⚠️ That arm has no deploy config yet and is a cache number; the pre-registered `eval.py`
check is on arm C.

## 10. Where context padding stands

| | Potsdam | Vaihingen |
|---|---|---|
| ⭐ context alone, `eval.py` | **57.83 → 62.08 (+4.25)** | **60.76 → 63.58 (+2.82)** |
| it is the neighbourhood (c − e) | +2.73, 12/14 images | +2.87, 15/17 |
| size alone (f − a) | −0.23 | −0.60 |
| ⭐ context + both levers, `eval.py` | **57.60 → 65.79 (+8.19)**, held out | **60.76 → 64.90 (+4.14)**, train → val |
| context + lever 1 only | 62.07 *(held out)* | **65.12** *(cache)* |

Next decisions belong to the user: whether this becomes the paper's lead result, and a section in
`paper/main.tex`.

## 11. ⛔⭐ Where context acts inside SAM 3: NOT the presence gate (`prereg/predict_presence_swap.md`, `4609446`)

`scripts/presence_swap.py`, CPU, the two existing Potsdam caches. Each class score is
`P_fused(pixel) × S_pres(image)`; the two parts were swapped between the tile run and the context
run. ✅ Gates: ground truth agrees on every pixel; recombination changes 433 of 132M decisions;
every arm scores all 122,664,354 labelled px; **arm a 57.87 and arm c 62.07, exactly**. (The first
run of this script was void: a bug reset its tables per tile; caught by gate G2, fixed in
`372d623`.)

| arm | dense evidence from | presence from | mIoU | excl. catch-all |
|---|---|---|---|---|
| a | tile | tile | 57.87 | 66.05 |
| P1 | tile | **context** | ⛔ **52.62** | 60.08 |
| P2 | **context** | tile | 59.48 | 68.14 |
| c | context | context | 62.07 | 71.10 |

| part of c − a = +4.20 | added first | added second | Shapley |
|---|---|---|---|
| presence | ⛔ −5.25 | +2.59 | **−1.33** |
| dense evidence | +1.61 | +9.45 | **+5.53** |
| interaction | | | **+7.84** |

### Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| ⭐ **S1** | presence carries ≥ 50% of c − a | **−32%** | ⛔ **FAILS: the hypothesis is refuted** |
| **S2** | presence share larger for tree + grass than building + road | presence Shapley tree +4.53, grass +1.17 vs building −1.65, road +1.08 | ✅ *holds in direction* |
| **S3** | for classes present in the tile, context raises `S_pres` (tree, grass) | tree 0.48 → 0.75, grass 0.68 → 0.87 | ✅ |
| **S4** | for classes absent from the tile, `S_pres` rises ≤ 0.05 | road +0.39, grass +0.37, tree +0.33, car +0.47 | ⛔ **FAILS, and was badly posed** |

⛔ **The pre-registered branch fires: presence < 25%. "Context helps by giving the presence gate a
scene" is refuted.** Context acts through the **dense evidence**, and only in combination with the
gate.

⛔ **S4 was badly posed (mine).** `S_pres` is one number for the whole *input*. A class absent from
the tile is often present in the 1024 window around it, so its presence *should* rise. "Absent
from the tile" is not "absent from what the model saw".

### ⭐ What the swap does show: the gate and the dense evidence come as a matched pair

- ⛔ **Giving the tile-only dense maps the context presence (P1) costs −5.25**, and `car` alone
  −26.7 IoU (76.83 → 50.12). Context presence is high whenever a class is anywhere in the window;
  the tile-only dense maps fire on things that are not there, and their own low presence was what
  stopped them. This is the sliding-window finding again (`SLIDING_WINDOW_RESULTS.md`): **the gate's
  job is to suppress what is outside the view, so it must match the view the dense maps came from.**
- ⭐ **Dense evidence computed with context is cleaner**: P2 − a +1.61 on its own, and **+9.45 once
  the gate matches it** (c − P1). `car` +16.77 dense; `building` +5.73; `tree` +5.80.
- ⭐ **The interaction (+7.84) is larger than the total (+4.20).** Neither half works alone; the
  gain is the two seeing the same scene.

### What this means for "Step 2" (retrieved context for datasets without neighbours)

⛔ **The cheap variant is ruled out**: "presence from a wider view, dense maps from the tile" is
exactly P1, and it loses 5.25.
⚠️ **Retrieved context would have to feed the dense head**, i.e. a full forward pass on a mosaic.
Arm e already measured that with random same-city imagery: **+1.48**, almost all vegetation, with
`building` and `road` worse. The true neighbourhood is worth +2.73 more (§7). **So Step 2's ceiling
is about arm e's, and it is not a strong direction.** Recorded before anyone builds it.

## 12. ⚠️ Closest prior art, read 19 Oct: Lim et al., "Dual Context-Conditioned OVSS in Remote Sensing"

IEEE Access vol. 14, pp. 43664–43678, published 17 Mar 2026, doi 10.1109/ACCESS.2026.3674757 (Seoul National University).
Training-free, CLIP ViT-B/16 + DINO, built on SegEarth-OV's code, 17 benchmarks including Potsdam and Vaihingen.

| | Lim et al. 2026 | this work |
|---|---|---|
| problem named | "processing each tile independently without considering surrounding contexts" | the same words, a different tile |
| what a "tile" is | a **224² sliding window inside the benchmark image** (each image resized to 448 long side) | the **benchmark image itself** (Potsdam / Vaihingen 512² crops of the orthophoto) |
| where context comes from | the other windows of the **same benchmark image** (inter-region) and the whole benchmark image downsampled (global) | the **orthophoto outside the benchmark image**, which the benchmark's preparation removed |
| data | the official SegEarth-OV tiles (Potsdam 2016, Vaihingen 398) | the same tiles, re-assembled into their source orthophotos |
| contribution | a method: VFM-guided attention in CLIP's last layer, k-means prototypes, DoG frequency gate | a measurement: the protocol's cost across four pipelines, controls, the composition with calibration, and a hazard |
| pipelines | one (their CLIP method); SAM 3 not used | SAM 3, ProC-SAM3, SegEarth-OV, ConInfer |
| misleading context | not studied | spillover (assimilation in SAM 3, contrast in ConInfer) |

⭐ **What this changes.** "Tile isolation loses context in training-free OVRSS" is **not** ours: Lim et al. state it and
build a method on it, within the benchmark image. ⛔ Never write "first to observe" or "no method uses context".
⭐ **What survives:** (1) the benchmark *image* is itself a crop, and its outside is available at deployment; (2) the
measured cost of that crop, +2.75 to +5.31 real-class mIoU across four pipelines and two backbone families, with
controls showing it is the right neighbourhood; (3) the hazard. Their method and ours are complementary: their
"whole image" could be our window. Also cite the supervised wide-context line their paper cites: Ding et al. 2022
(TGRS, "Looking outside the window"), Liu et al. 2023 (ICCV, "Seeing beyond the patch"), Zhu et al. 2024 (TGRS), and
Huang et al. 2018 on tiling and stitching.

✅ **A free anchor:** their Table 2 quotes SegEarth-OV at **47.1** on Potsdam and **29.1** on Vaihingen; our SegEarth-OV
on our Potsdam tiles is **47.13**.
