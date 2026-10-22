# Context spillover in SAM 3 — Potsdam pilot, scored

**18 Oct 2026.** `prereg/predict_context_spillover.md` (`e8c94cc`), code `scripts/context_spill.py`,
results `b44802f` (`results/spill/potsdam.{md,json}`). 308 interior Potsdam val tiles from 14 source
images, 11 frames each, published config (τ 0.1). Every surround is cut from a DIFFERENT source image.
Only the tile's own 512² pixels are scored.

## 1. Scorecard

| | prediction | measured | |
|---|---|---|---|
| G | own-presence recombination reproduces the segmentor | **0 px differ** | ✅ |
| ⭐ **P1** | S_k ≥ +0.25 pp, CI > 0, for ≥ 3 of 5 classes | **2 of 5** (building, grass) | ⛔ |
| P2 | non-local: inner 256² CI > 0 for ≥ 2 classes | building, grass | ✅ |
| P3 | concept-specific, ≥ 4 of 5 | 5 of 5 | ✅ |
| P4 | ΔS_pres(k) > 0 for all 5 | 5 of 5 | ✅ |
| P5 | presence share ≥ 0.5 for ≥ 3 classes | 4 | ✅ *(see §3: only building is clean)* |
| P6 | absent-class hallucination ≥ 1 pp, ≥ 2 classes | road, building, grass | ✅ |
| K | kill | not fired | — |

**Pre-registered branch: partial.** Spillover is detected on fewer than 3 classes, so the result is
reported per class and phase 1 needs a new pre-registration. P1 is the headline and it failed, so
nothing below is quoted as "SAM 3 spills over in general".

## 2. Per class

FP = the share of the tile's non-k pixels predicted k. H = surround rich in k, L = surround with ≤ 1% k.

| class | ring share H | FP H / L (%) | **S_k** [95% CI] | inner 256² | Δ recall of k | ΔS_pres | presence / dense part of S_k | tiles with no k: Δ k-predicted |
|---|---|---|---|---|---|---|---|---|
| ⭐ **grass** | 0.87 | 16.95 / 8.52 | ⭐ **+8.43** [+6.45, +10.42] | **+7.81** [+5.38, +10.25] | **+11.90** | +0.23 | +3.13 / **+5.30** | ⭐ **+10.21 pp** (35 tiles) |
| ⭐ **building** | 0.72 | 6.98 / 3.09 | ⭐ **+3.89** [+2.26, +5.52] | **+3.85** [+1.64, +6.06] | +2.77 | +0.33 | **+4.05** / −0.16 | **+3.67 pp** (66 tiles) |
| road | 0.88 | 7.48 / 6.44 | +1.05 [−0.72, +2.81] | +0.80 [−1.60, +3.19] | +7.03 | +0.17 | +2.69 / −1.65 | +5.36 pp (15 tiles) |
| tree | 0.70 | 0.66 / 0.45 | +0.21 [−0.06, +0.47] | −0.02 | −0.56 | ⭐ **+0.42** | +0.34 / −0.13 | +0.04 pp |
| car | 0.08 | 0.44 / 0.38 | +0.06 [−0.01, +0.12] | −0.02 | −0.12 | +0.16 | +0.33 / −0.27 | +0.04 pp |

Off-diagonal: the same rich/poor pair moves OTHER classes' FP by −0.16 to −1.20 pp on average, so
each rich surround promotes its own class and not the others.

## 3. What it says

1. ⭐ **A surround can make SAM 3 paint a class onto a tile that does not contain it.**
   - On the 35 tiles with no grass, a grass-rich surround from another image raises the grass-labelled
     share of the tile by **10.2 points**. On the 66 tiles with no building, a building-rich surround
     raises it by **3.7 points**.
   - The effect is the same deep inside the tile (inner 256², ≥ 128 px from any surround pixel), so it
     is not a seam or receptive-field-edge effect.
2. ⭐ **It is the same lever as the context gain.** The grass surround raises grass recall by
   **+11.9** as well as its FP rate by **+8.4**; the road surround raises road recall by +7.0. What
   the real neighbourhood buys (`CONTEXT_PADDING_RESULTS.md`), a misleading neighbourhood costs.
   Net real-class mIoU: grass surround **−3.03**, building −0.75, road +1.89.
3. **Two routes, measured exactly.**
   - `building`'s spillover is **entirely the presence gate**: +4.05 through S_pres, −0.16 through the
     dense evidence.
   - `grass` goes mostly through the **dense evidence**: +5.30 dense, +3.13 gate (37% presence).
   - ⚠️ P5's count of 4 includes road, tree and car, whose "shares" exceed 1 because the dense part is
     negative and S_k is not significant. **Only building is a clean presence-mediated case.**
4. ⭐ **Tree and car are immune, though the gate moves most for tree.** A tree-rich surround raises
   S_pres(tree) by **+0.42**, the largest rise of any class, and tree's FP moves +0.21 pp (n.s.).
   ⚠️ An explanation, not measured: the gate multiplies the dense evidence, so it can only create a
   false positive where P_fused(k) already holds some off-class mass. Tree and car have FP rates near
   0.5% at baseline, so there is little for the gate to amplify. Grass, building and road are the
   confusable surfaces at 5 cm (grass↔tree, building↔impervious).
5. ⚠️ **Why P1 failed:** road's effect (+1.05) is twice its threshold with an interval that spans 0.
   Road-rich surrounds also hold most of the other classes' confusable pixels. Tree and car are real
   nulls.

## 4. What this does and does not establish

| | |
|---|---|
| ✅ | on Potsdam, a natural surround can add 4–10 points of a class that is absent from the tile, for 2 of 5 classes, non-locally and class-specifically |
| ✅ | the gate-vs-evidence split is exact (gate G 0 px), and the two significant classes take opposite routes |
| ⛔ | "SAM 3 spills over in general": P1 failed (2 of 5) |
| ⚠️ | one dataset, one sensor; the class pattern (grass, building yes; tree, car no) was read off this run |

## 5. Vaihingen replication — scored 18 Oct (`prereg/predict_spillover_vaihingen.md` + A1)

Results `4b12b64` (`results/spill/vaihingen.{md,json}`). 207 interior tiles from 33 source images
(val + train), same settings. Gate **0 px**. ⚠️ Amendment A1's fallback fired for `road` and `building`
on **all 207 tiles**, so their "poor" surrounds still hold 8.5% and 10.5% of the class. Grass, tree and
car met the 1% bar (tree fell back on 6 tiles).

| | prediction | measured | |
|---|---|---|---|
| G | own-presence recombination | 0 px | ✅ |
| ⭐ **V1** | grass AND building spill | grass **+1.03** [+0.74, +1.32], building **+1.49** [+0.95, +2.02] | ✅ |
| ⭐ **V2** | tree AND car immune | tree −0.06, car +0.05 | ✅ |
| V3 | building goes through the gate | gate **+0.20** / dense **+1.29** | ⛔ |
| V4 | grass non-local | inner +0.75 [+0.32, +1.18] | ✅ |
| V5 | grass painted on grass-free tiles | only 3 such tiles | unscorable |

**Branch fired: V1 and V2 hold. The class pattern replicates across sensors** (RGB 5 cm → IRRG 9 cm,
another city): the same two classes spill, the same two are immune.

### Read honestly: the pattern replicates, the size and the route do not

| | Potsdam | Vaihingen |
|---|---|---|
| grass S_k (pp) | **+8.43** | +1.03 |
| grass relative to its poor-surround FP | +99% | +68% |
| grass ring share, rich surround | 0.87 | 0.45 |
| grass route, gate / dense | +3.13 / **+5.30** | **+0.76** / +0.27 |
| grass Δ recall | **+11.90** | **+11.97** |
| building S_k (pp) | +3.89 | +1.49 |
| building route, gate / dense | **+4.05** / −0.16 | +0.20 / **+1.29** |
| building ΔS_pres | +0.33 | **+0.007** |

1. **Effects are 3–8× smaller on Vaihingen.** Part of this is dose: Vaihingen's images are small, so
   the richest grass ring is 45% grass, not 87%; and building's "poor" surround is 10.5% building (A1).
   Part is baseline: grass's FP rate under a poor surround is 1.51% there against 8.52% on Potsdam.
2. ⛔ **V3 fails, and the route flips for BOTH classes.** On Potsdam building went through the gate and
   grass through the dense evidence; on Vaihingen it is the reverse. Building's presence barely moves
   on Vaihingen (+0.007), so the gate has nothing to transmit. **"Building spillover is a presence-gate
   effect" is Potsdam-only; do not quote it as a property of SAM 3.**
3. ⭐ **The helpful side replicates exactly**: a grass-rich surround raises grass recall by **+11.9 on
   both datasets**. On Vaihingen it also raises net real-class mIoU (+2.95), where on Potsdam it cost
   −3.03.
4. ⚠️ **A reading that fits all ten cells, post hoc and not tested:** the gate part of S_k is large
   only where the surround moves S_pres(k) (ΔS_pres ≳ 0.2) **and** the class already has off-class
   dense mass to amplify (poor-surround FP ≳ 1.5%). Each failing cell lacks one of the two:
   - Potsdam tree: ΔS_pres +0.42, but FP 0.45%.
   - Vaihingen tree: FP 8.12%, but ΔS_pres −0.03 (presence saturated).
   - Vaihingen building: FP 4.05%, but ΔS_pres +0.007.
   This is a hypothesis for a mechanism pre-registration, not a finding.

## 6. Where this stands

| | |
|---|---|
| ✅ replicated | class-specific, non-local spillover: grass and building spill, tree and car do not, on two sensors |
| ✅ replicated | the same lever helps: grass recall +11.9 on both |
| ⛔ not replicated | the route (gate vs dense) and the size (3–8× smaller on Vaihingen) |
| ⚠️ | two datasets with identical prompts; road and building contrasts on Vaihingen are weakened by A1 |

**Honest weight:** on its own this is a moderate analysis result, a mechanism section rather than a
paper. Its natural home is beside `CONTEXT_PADDING_RESULTS.md`: the real neighbourhood buys +4.25 /
+2.82 mIoU with no labels, and a misleading one paints classes that are not there. Both come from the
same frame-level evidence. Remaining phase-2 steps (the two-factor mechanism, a CLIP contrast with no
global gate) each need their own pre-registration.

## 7. CLIP contrast — scored 19 Oct (`prereg/predict_spillover_clip.md`)

SegEarth-OV (CLIP ViT-B/16 + SimFeatUp, published Potsdam config and vocabulary) against SAM 3 on every
2nd pilot tile: **154 tiles, all 14 source images, identical surrounds** (the thinned draw reproduces the
pilot's surrounds exactly; synthetic gate). Both pipelines are scored on the same labels (G3: 0 tiles
differ) and both pass their own decision-rule gate (G: 0 px).

| | prediction | measured | |
|---|---|---|---|
| G | own-rule recombination, both pipelines | SAM 3 0, CLIP 0 px | ✅ |
| G3 | identical labels | 0 tiles differ | ✅ |
| ⭐ **C1** | CLIP spills < ½ SAM 3 for grass AND building, paired CI > 0 | grass **+7.51 vs +0.12** [diff +5.53, +9.27]; building **+3.54 vs −0.19** [+1.86, +5.61] | ✅ |
| ⭐ **C2** | CLIP's context gain (c − f) < ½ SAM 3's | SAM 3 **+5.97**, CLIP **+5.04**, diff +0.93 [−1.50, +3.35] | ⛔ |
| C3 | CLIP spills the other way on average | mean CLIP S_k **+0.01** | ⛔ |

**Pre-registered branch: C1 ✅ C2 ⛔ — the context gain is generic; the spillover hazard is SAM 3's.**

### Spillover: SAM 3 has it, the CLIP pipeline does not

| class | SAM 3 S_k (pp) | CLIP S_k (pp) | SAM 3 − CLIP |
|---|---|---|---|
| road | +2.15 [−0.54, +4.83] | +0.56 [−0.49, +1.61] | +1.59 [−1.04, +4.21] |
| ⭐ building | **+3.54** [+1.70, +5.39] | −0.19 [−0.69, +0.32] | **+3.73** [+1.86, +5.61] |
| ⭐ grass | **+7.51** [+5.63, +9.40] | +0.12 [−0.25, +0.48] | **+7.40** [+5.53, +9.27] |
| tree | +0.17 [−0.00, +0.34] | −0.27 [−0.75, +0.21] | +0.44 [+0.07, +0.81] |
| car | +0.04 [−0.04, +0.13] | −0.18 [−0.51, +0.14] | +0.23 [−0.12, +0.57] |

- On the half-sample, SAM 3 reproduces the pilot (grass +7.51 vs +8.43 on 308 tiles; building +3.54 vs +3.89).
- **No CLIP class moves by more than 0.6 pp, and none is significant.** The inner-256² values are also ~0.
- ⛔ C3 failed: no contrast effect either. Global [CLS]-bias subtraction does not push the surround's class down.

### Context gain: both pipelines gain about the same

| real-class mIoU | a: tile alone | f: flat surround | c: real window | c − f | f − a | c − a |
|---|---|---|---|---|---|---|
| SAM 3 | 68.31 | 66.83 | 72.80 | **+5.97** [+3.53, +8.41] | −1.48 [−2.69, −0.28] | **+4.49** |
| CLIP | 53.31 | 52.79 | 57.84 | **+5.04** [+2.79, +7.29] | −0.51 [−2.59, +1.57] | **+4.53** |

⭐ **From the published tile-alone protocol to the real window, the two pipelines gain the same: +4.49 and
+4.53 real-class mIoU.** They differ in backbone, resolution, windowing, presence gating and 3 of 6 prompt
lines. The paired difference in content gain is +0.93 with a CI spanning 0.

### What this does to the context paper's claim

| | |
|---|---|
| ✅ generic | **tile-isolated evaluation undercounts both pipelines by ~4.5 real-class mIoU on Potsdam.** This is a protocol finding about the benchmark, not a SAM 3 trick. |
| ✅ SAM 3-specific | **a misleading surround paints classes onto SAM 3's tiles and not onto CLIP's.** The hazard comes with frame-level concept segmentation (a presence gate and global attention); the gain does not. |
| ⚠️ | one dataset and one CLIP pipeline; "frame-level" is a reading of the architecture difference, not an ablation of it |
| ⚠️ | how CLIP gains without spilling is **not measured by the prereg**. The descriptive inner/border split (`compare`, not pre-registered) is the first look: if CLIP's gain sits in the 128-px border band, its benefit is local completion of what the tile edge cut. |

### Where the context gain lands — descriptive, NOT pre-registered (`results/spill/potsdam_clip.md`, `39b8233`)

Inner = the tile's central 256², ≥ 128 px from its edge; border = the rest. Real-class mIoU, c − a.

| | inner | border |
|---|---|---|
| SAM 3 | **+4.92** [+2.31, +7.52] | +4.36 [+1.77, +6.94] |
| CLIP | **+4.19** [+1.89, +6.48] | +4.65 [+2.81, +6.49] |

1. **SAM 3's gain is not a seam effect**: it is at least as large deep inside the tile as at its edge.
2. ⚠️ **For CLIP the split cannot isolate the surround, and the reason is in the run log.** SegEarth-OV's
   Potsdam config resizes every input to 448 px (keep ratio) before its 224-px sliding windows. A tile alone
   is shown at 0.875 of native; the 1024 window at **0.4375**, where each 224 window covers **512 original
   pixels, the whole tile's width** (corrected 21 Oct; an earlier version said "half"). Inner pixels' windows therefore contain real neighbourhood too.
   - So CLIP gets as much neighbourhood per decision as SAM 3, at **half** the resolution of its own tile-alone
     run, and still gains +4.53. The protocol finding is conservative for CLIP.
   - And the same windows contain the rich ring in the spillover frames, yet CLIP's false-positive rates do
     not move. **The difference is not how much surround each pipeline sees, but whether evidence from the
     surround becomes a label inside the tile.**

| class, IoU a → c | SAM 3 | Δ | CLIP | Δ |
|---|---|---|---|---|
| road | 74.44 → 75.74 | +1.30 | 57.88 → 63.60 | +5.72 |
| building | 83.25 → 88.49 | +5.24 | 55.10 → 68.39 | **+13.29** |
| grass | 64.16 → 68.42 | +4.26 | 58.19 → 59.02 | +0.83 |
| tree | 39.58 → 48.07 | **+8.49** | 43.73 → 52.45 | **+8.72** |
| car | 80.10 → 83.25 | +3.15 | 51.63 → 45.71 | ⛔ **−5.92** |

- Tree gains ~8.5 under both pipelines; building gains most under CLIP.
- ⛔ CLIP **loses car** (−5.92). Plausible cause, **not measured** (no per-class f − a was computed): cars are
  the smallest objects and the window halves CLIP's resolution.

## 8. Four pipelines — scored 19 Oct (`prereg/predict_context_family.md` + A1)

ConInfer (CLIP + a DINOv3 GMM fitted per input) and ProC-SAM3 (SAM 3 with an expanded prompt pool) added on the
**same 154 tiles and surrounds**. Every frame is one forward pass. Gates: G 0 px for all four; G3 0 tiles differ;
⭐ **G0: arm a reproduces each recorded cache** — ProC-SAM3 68.82 vs 68.86; ConInfer, read on the tile inside its
recorded batch (A1), 52.85 vs 52.81.

| | prediction | measured | |
|---|---|---|---|
| ⭐ **F1** | context gain c − a > 0, CI > 0, in all four | SAM 3 +4.49 · SegEarth-OV +4.53 · ConInfer **+5.31** [+2.53, +8.10] · ProC-SAM3 **+2.75** [+0.30, +5.21] | ✅ |
| F2 | max − min ≤ 3.0 | 2.56 | ✅ |
| ⭐ **F3** | ProC-SAM3 spills grass AND building | grass **+8.45** [+6.37, +10.53], building **+4.21** [+2.29, +6.13] | ✅ |
| F4 | ConInfer spills grass (S_k ≥ +0.25) | **−7.01** [−9.85, −4.16] | ⛔ |

**Pre-registered branches: F1 ✅ → tile-isolated evaluation understates all four pipelines, two backbone
families; F3 ✅ → the hazard replicates in a second SAM 3 pipeline.**

| real-class mIoU | a: tile alone | f: flat | c: real window | c − a | c − f |
|---|---|---|---|---|---|
| SAM 3 | 68.31 | 66.83 | 72.80 | +4.49 [+2.10, +6.88] | +5.97 [+3.53, +8.41] |
| SegEarth-OV | 53.31 | 52.79 | 57.84 | +4.53 [+2.67, +6.38] | +5.04 [+2.79, +7.29] |
| ConInfer | 46.67 | 43.60 | 51.98 | +5.31 [+2.53, +8.10] | +8.38 [+4.99, +11.77] |
| ProC-SAM3 | 68.82 | 67.02 | 71.57 | +2.75 [+0.30, +5.21] | +4.55 [+2.49, +6.61] |

| S_k (pp) | SAM 3 | SegEarth-OV | ConInfer | ProC-SAM3 |
|---|---|---|---|---|
| road | +2.15 [−0.54, +4.83] | +0.56 [−0.49, +1.61] | **−6.43** [−8.71, −4.16] | +0.61 [−0.64, +1.87] |
| building | **+3.54** [+1.70, +5.39] | −0.19 [−0.69, +0.32] | **−4.83** [−7.19, −2.47] | **+4.21** [+2.29, +6.13] |
| grass | **+7.51** [+5.63, +9.40] | +0.12 [−0.25, +0.48] | **−7.01** [−9.85, −4.16] | **+8.45** [+6.37, +10.53] |
| tree | +0.17 [−0.00, +0.34] | −0.27 [−0.75, +0.21] | **−10.83** [−14.47, −7.19] | +0.13 [−0.03, +0.28] |
| car | +0.04 [−0.04, +0.13] | −0.18 [−0.51, +0.14] | **−1.34** [−2.36, −0.33] | +0.05 [+0.01, +0.08] |

### What it says

1. ⭐ **The protocol finding holds across four pipelines and two backbone families.** Giving each pipeline the
   tile's real neighbourhood raises real-class mIoU by +2.75 to +5.31, every interval above 0.
2. ⭐ **The spillover hazard is a property of SAM 3, not of SegEarth-OV3's code.** ProC-SAM3, a separate
   pipeline with its own prompt pool, spills the same two classes by nearly the same amounts (grass +8.45 vs
   +7.51; building +4.21 vs +3.54) and leaves the same two immune (tree, car).
3. ⛔⭐ **F4 failed in a way its branch did not anticipate.** The branch text reads "consistent with local
   evidence not spilling", but ConInfer is not unaffected: **a surround rich in class k makes it predict k
   LESS on the tile, for every class** (−1.3 to −10.8 pp, every interval below 0). That is a contrast effect,
   the opposite sign to SAM 3's assimilation, and far larger than anything SegEarth-OV shows (|S_k| ≤ 0.6).
   ⚠️ Post hoc and not pre-registered as a prediction; the mechanism (a GMM fitted on the whole frame, whose
   components the surround dominates) is a hypothesis.
   ⭐ **Reading across four pipelines, labelled post hoc:** the two pipelines with a frame-level component
   (SAM 3's presence gate and global attention; ConInfer's frame-level GMM) make the tile's labels depend on
   the surround, in opposite directions; the one with only local windows (SegEarth-OV) does not.
4. ⚠️ **ConInfer's published protocol is not tile-isolated (A1).** In its recorded batch of 8 sorted tiles it
   scores **52.85**; alone **46.67**: a batch effect of **+6.18** [+3.05, +9.31], larger than its context gain
   (+5.31), and the real window (51.98) does **not** beat the batch (−0.87). So for ConInfer, "tile-isolated
   evaluation understates it" is true against the tile alone, which is how F1 is defined; against what its own
   evaluation code actually computes, the batch already supplies that much. Its published numbers (batch 50)
   depend on dataloader settings; this belongs in the paper as a protocol finding of its own.
5. ⚠️ ConInfer loses the most to a flat surround (f − a −3.07), and ProC-SAM3 gains the least from the real
   window, with its lower interval close to 0 (+0.30).

### ⭐ Descriptive, NOT pre-registered: what the surround does to the tile's OWN class (`fd88f4d`)

Rich minus poor surround in class k, the tile's own k pixels (Δ recall) and the inner 256²:

| class | SAM 3 Δ recall | ProC-SAM3 Δ recall | SegEarth-OV Δ recall | ConInfer Δ recall | ConInfer S_k inner |
|---|---|---|---|---|---|
| road | +10.55 | +9.04 | +0.68 | −3.49 [−11.97, +4.99] | −7.81 |
| building | +4.11 | +3.51 | −0.86 | ⛔ **−16.22** [−22.50, −9.93] | −7.21 |
| grass | +10.21 | +14.55 | −0.21 | ⛔ **−41.08** [−53.71, −28.45] | −6.90 |
| tree | −1.11 | −2.87 | −1.32 | ⛔ **−38.27** [−45.45, −31.08] | −12.05 |
| car | +0.32 | +0.36 | −0.75 | +0.43 | −2.52 |

1. ⭐⭐ **ConInfer's contrast is a hazard too, and a larger one: a surround rich in grass makes ConInfer lose 41% of
   the tile's own grass, and a tree-rich surround 38% of its trees.** The effect is as large deep inside the tile
   (inner 256²). Real-class mIoU of the tile falls −8.59 (grass surround) and −6.76 (tree).
2. ⭐ **So both pipelines with a frame-level component let the surround change the tile's labels, in opposite
   directions**: SAM 3 and ProC-SAM3 *assimilate* (paint the surround's class onto the tile, recall and FP up),
   ConInfer *contrasts* (erases it, recall and FP down). SegEarth-OV, with only local windows, moves no recall by
   more than 1.3 points. ⚠️ Post hoc; four pipelines; the mechanism for ConInfer (a frame-level GMM whose
   components the surround dominates) is a hypothesis.
3. f − a (flat surround vs tile alone): SAM 3 −1.48, SegEarth-OV −0.51, ConInfer −3.07, ProC-SAM3 −1.80; only SAM 3's
   interval excludes 0.

⏳ **Vaihingen replication pre-registered**: `prereg/predict_context_family_vaihingen.md` (VF1–VF6, including ConInfer's
contrast VF4 and its batch effect VF6 as predictions for the first time).

## 9. Four pipelines on Vaihingen — scored 20 Oct (`prereg/predict_context_family_vaihingen.md` + A1)

207 interior tiles from 33 source images (val + train), the surrounds of §5, every arm one forward pass (ConInfer's
`ab` in its batch of 8). Gates: G 0 px for all four, G3 0 tiles differ, G0 on the 113 val tiles: SAM 3 70.77 vs
70.77, ConInfer (ab) 32.89 vs 32.89, ProC-SAM3 75.13 vs 75.15. Results `results/spill/vaihingen_family.{md,json}`.

⚠️ The run's own printout scored the **Potsdam** F-lines and printed "207 Potsdam tiles"; both are a scorer bug (the
eighth "tables right, prose wrong"). The scorer now takes `--scorecard vaihingen` and prints VF1–VF6 with this
pre-registration's branch table; the numbers are unchanged. Scorecard below is VF1–VF6.

| | prediction | measured | |
|---|---|---|---|
| **VF1** | c − a > 0 with CI > 0 in all four | SAM 3 +3.03 [+1.75, +4.31] · SegEarth-OV **−3.57** [−4.33, −2.81] · ConInfer +3.52 [+1.78, +5.26] · ProC-SAM3 +1.56 [+0.58, +2.54] | ⛔ |
| VF2 | spread ≤ 3.0 | 7.09 | ⛔ |
| **VF3** | ProC-SAM3 grass AND building spill | grass +0.42 [−0.17, +1.00], building **+1.00** [+0.71, +1.30] | ⛔ |
| ⭐ **VF4** | ConInfer S_k < 0, CI < 0, ≥ 3 of 5 | **4 of 5**: building −2.29, grass −1.78, tree **−13.86**, car −1.16 | ✅ |
| VF5 | SegEarth-OV: no class spills | grass **+0.47** [+0.22, +0.71] | ⛔ |
| VF6 | ConInfer batch effect ab − a > 0 | **+1.93** [+0.23, +3.63] | ✅ |

**Pre-registered branches:** VF1 ⛔ → the four-pipeline protocol claim is **Potsdam-only**; Vaihingen is reported
pipeline by pipeline. VF3 ⛔ → ProC-SAM3's hazard (as specified, grass AND building) is Potsdam-only. ⭐ VF4 ✅ →
**ConInfer's contrast is a property of the pipeline, not of Potsdam.** VF5 ⛔ → "SegEarth-OV does not spill" is
Potsdam-only. VF6 ✅ → the batch dependence is general.

| real-class mIoU | a | f | c | c − a | c − f | f − a |
|---|---|---|---|---|---|---|
| SAM 3 | 70.90 | 70.63 | 73.93 | +3.03 | +3.30 [+1.99, +4.62] | −0.27 |
| SegEarth-OV | 33.03 | 28.06 | 29.46 | ⛔ **−3.57** | +1.39 [+0.76, +2.03] | ⛔ **−4.96** |
| ConInfer | 32.24 | 24.28 | 35.76 | +3.52 | +11.48 [+9.50, +13.47] | −7.96 |
| ProC-SAM3 | 75.19 | 72.69 | 76.75 | +1.56 | +4.07 [+2.59, +5.55] | −2.51 |

### Reading — what replicated and what did not

1. ⛔ **The deployed window protocol does not help every pipeline.** SegEarth-OV **loses 3.57** on Vaihingen. Its
   flat-surround arm already costs **−4.96** (Potsdam −0.51), and the real neighbourhood buys back only +1.39 of it.
   ⚠️ Likely cause, from §7's note and **not measured here**: SegEarth-OV resizes every input to 448 px, so a 1024
   window is seen at half the scale of the tile alone; on Vaihingen that resolution cost exceeds the neighbourhood's
   value. SAM 3 resizes to 1008 internally, so its window is near native, and its f − a is −0.27.
2. ⭐ **Descriptive, post hoc, NOT a pre-registered prediction:** the content gain **c − f is positive with CI > 0 in
   all 8 pipeline × dataset cells** (Potsdam +4.55 to +8.38; Vaihingen +1.39 to +11.48). Against a matched-scale
   neutral surround, the tile's real neighbourhood helps every pipeline on both datasets; whether the *deployed*
   window helps depends on what the pipeline's input size does to the tile. c − f was a listed statistic, not a
   prediction, so this is a reading, not a replacement for VF1.
3. ⭐ **ConInfer's contrast is now a two-dataset result** (VF4, predicted in advance): a tree-rich surround removes
   tree predictions (S_k −13.86, inner 256² −15.00) and a building-rich surround cuts the tile's own building recall
   by **32.7 points**. Its batch effect also replicates (+1.93, smaller than Potsdam's +6.18).
4. **The SAM 3 hazard replicates in SAM 3 itself** (building +1.49, grass +1.03; §5). In ProC-SAM3 it is present but
   on different classes (building +1.00, road +0.46, CI > 0; grass n.s.), so VF3 as specified fails.
5. ⛔ **SegEarth-OV spills grass slightly** (+0.47) and contrasts building (−1.37): the clean "local evidence does not
   change the tile's labels" reading of §7 does not survive a second dataset. Its effects stay small (all |S_k| ≤ 1.4).

### What this does to the context paper's claims

| | Potsdam | Vaihingen | status |
|---|---|---|---|
| deployed window beats tile alone (c − a) | 4 of 4 | **3 of 4** (SegEarth-OV −3.57) | ⛔ not general; state per pipeline |
| real neighbourhood beats neutral surround (c − f) | 4 of 4 | 4 of 4 | ⭐ holds, but post hoc as a claim |
| SAM 3 assimilates (spills its surround's class) | ✅ | ✅ | replicated (§5) |
| ProC-SAM3 assimilates | grass + building | building + road | present, class set differs |
| ConInfer contrasts (erases) | 5 of 5 | 4 of 5 | ⭐ replicated, pre-registered |
| ConInfer batch dependence | +6.18 | +1.93 | ⭐ replicated, pre-registered |

⏳ **Follow-up pre-registered 20 Oct** (`prereg/predict_clip_rescale.md`): SegEarth-OV with every frame resized by the
tile's own factor (0.875: tile → 448 as published, 1024 window → 896), arms a, f, c, against the recorded runs on both
datasets. Runner `scripts/run_clip_rescale.sh`.

## 10. Resolution or context? SegEarth-OV with the tile kept at its own scale — scored 21 Oct (`prereg/predict_clip_rescale.md`)

Same pipeline, configs, tiles and arms as the recorded SegEarth-OV runs; the only change is the test pipeline's resize:
`Resize(scale_factor=0.875, keep_ratio=True)` instead of a fixed 448 px, so the 512 tile is still resized to 448 (as
published) and a 1024 frame to 896 instead of 448. Results `results/spill/{vaihingen,potsdam}_clip_rescale.{md,json}`.
Gates: G 0 px; ⭐ **G-a: arm a identical to the recorded run on every tile, both datasets**; G-t same tiles.

| | prediction | measured | |
|---|---|---|---|
| ⭐ **R1** | Vaihingen c_rs − a > 0, CI > 0 | **+0.61** [+0.22, +1.00] | ✅ |
| R2 | Vaihingen c_rs − c_448 > 0, CI > 0 | **+4.18** [+3.53, +4.83] | ✅ |
| R3 | Vaihingen f_rs − a ≥ −1.0 | −0.68 [−1.00, −0.35] | ✅ |
| R4 | Potsdam c_rs − a > 0, CI > 0 | **+1.76** [+0.98, +2.54] | ✅ |
| R5 | Potsdam car IoU c_rs > c_448 | 54.28 vs 45.71 | ✅ |

**Branch: R1 ✅ R3 ✅ → Vaihingen's −3.57 was the window protocol halving SegEarth-OV's resolution, not context.
At matched resolution the real neighbourhood helps on Vaihingen too. VF1 stays ⛔ as scored.**

| real-class mIoU | a | f 448 | c 448 | f rs | c rs |
|---|---|---|---|---|---|
| Vaihingen | 33.03 | 28.06 | 29.46 | 32.35 | **33.64** |
| Potsdam | 53.31 | 52.79 | **57.84** | 51.87 | 55.07 |

### Reading

1. ⭐ **The resolution explanation is confirmed on Vaihingen.** Keeping the tile's scale removes 86% of the
   flat-surround cost (f − a −4.96 → −0.68) and turns c − a from −3.57 into +0.61. Every real class recovers
   (impervious surface 14.36 → 19.87, low vegetation 11.84 → 20.92, tree 55.77 → 60.60).
2. ⛔⭐ **On Potsdam it goes the other way, and this was not predicted (R2 was Vaihingen-only).** The window at the
   published half resolution scores **higher** than at the tile's own scale: c_rs − c_448 **−2.77** [−4.70, −0.84].
   - So SegEarth-OV's recorded Potsdam context gain (+4.53) was **part neighbourhood, part a coarser view**. At
     matched resolution the neighbourhood alone is worth **+1.76**.
   - Per class: the coarse view helps the large Potsdam classes (building 68.39 vs 56.45, tree 52.45 vs 44.95, road
     63.60 vs 59.71) and hurts the small one (car 45.71 vs 54.28, R5 ✅).
   - ⚠️ A reading, not measured: at 448 each 224-px sliding window covers 512 original pixels, so each CLIP decision
     sees twice the context per side. At 5 cm (Potsdam) that wider view helps large objects; at 9 cm (Vaihingen) the
     detail loss dominates.
3. ⚠️ Even at matched scale the flat surround costs a little (−0.68 / −1.44): the sliding windows near the tile edge
   now include flat pixels. Not tested further.

### What this does to the context claims

| | Potsdam | Vaihingen |
|---|---|---|
| SegEarth-OV context gain, published resize (c − a) | +4.53 | ⛔ −3.57 |
| ⭐ SegEarth-OV context gain, tile kept at its scale | **+1.76** | **+0.61** |
| the other three pipelines (c − a, their own protocol) | +2.75 to +5.31 | +1.56 to +3.52 |

⭐ **With the tile's resolution kept, the real neighbourhood raises real-class mIoU in all 4 pipelines on both
datasets, every interval above 0.** This restates VF1's failure with a measured cause; it does not reverse VF1.
⚠️ Two caveats travel with it: (a) for SegEarth-OV the size of the gain depends on the resize choice, and on Potsdam
the published resize gave more than the matched one; (b) ConInfer also resizes every input to 448 and was not
re-run at matched scale, so its +5.31 / +3.52 may also mix scale and context.
⛔ **CORRECTED by §11 (21 Oct): ConInfer was re-run at matched scale and its gain does NOT survive (c − a −7.70 /
−4.90). The "all 4 pipelines" sentence above holds for SAM 3, ProC-SAM3 and SegEarth-OV only.** ⚠️ And "matched" is NOT
by construction for SAM 3 and ProC-SAM3: they resize every input to 1008, so the 512 tile alone is upsampled ~2× and
inside a 1024 window it is seen at ~1×; the window halves their tile scale too. Their f − a prices that (SAM 3 −1.48 /
−0.27; ProC-SAM3 −1.80 / −2.51) and c − a stays positive despite it. So for the SAM 3 pipelines the claim is "the
deployed window helps although it lowers the tile's scale", not "at matched scale". The scale-free content measure in
all 8 cells is c − f (post hoc).

## 11. ConInfer with the tile kept at its own scale — scored 21 Oct (`prereg/predict_coninfer_rescale.md` + A1)

Same tiles and arms as the recorded ConInfer runs. One change, applied to both of ConInfer's resizes (A1): the test
pipeline's `Resize((448, 448))` and its DINOv3 branch's own fixed `Resize((448, 448))` become a factor of 0.875, so a
512 tile is still 448 × 448 as published and a 1024 frame is 896 × 896. Gates: G 0 px, **G-a 0 tiles differ** (arm a
reproduces the recorded run bit for bit on both datasets), G-t ✅. Results `results/spill/{vaihingen,potsdam}_coninfer_rescale.*`.

| | prediction | measured | |
|---|---|---|---|
| ⭐ **Q1** | Vaihingen c_rs − a > 0, CI > 0 | **−7.70** [−9.95, −5.46] | ⛔ |
| ⭐ **Q2** | Potsdam c_rs − a > 0, CI > 0 | **−4.90** [−8.80, −1.00] | ⛔ |
| Q3 | Vaihingen f_rs − f_448 > 0, CI > 0 | −5.45 [−6.86, −4.04] | ⛔ |
| Q4 | Vaihingen f_rs − a ≥ −2.0 | −13.41 | ⛔ |

| real-class mIoU | a | f 448 | f rs | c 448 | c rs | c_rs − f_rs *(descriptive)* |
|---|---|---|---|---|---|---|
| Vaihingen | 32.24 | 24.28 | 18.83 | 35.76 | 24.53 | +5.70 [+3.82, +7.58] |
| Potsdam | 46.67 | 43.60 | 29.69 | 51.98 | 41.77 | +12.07 [+9.93, +14.22] |

**Pre-registered branches: Q1 ⛔ and Q2 ⛔ → ConInfer's recorded context gain owed to the coarser view on both
datasets; the claim "at matched resolution the real neighbourhood helps all four pipelines" narrows to three
(SAM 3, ProC-SAM3, SegEarth-OV). Q3 ⛔ → resolution is not ConInfer's flat-surround cost.**

### What else the numbers show — descriptive, post hoc, NOT findings

1. **Every 896 arm is far below its 448 counterpart, including the flat surround** (f −5.45 / −13.91), which carries
   no information about the tile. So the 896 input degrades ConInfer as such, not only through what the surround shows:
   building 50.62 → 21.25 and car 10.02 → 0.80 on Vaihingen's flat arm.
2. ⚠️ **A reading of the architecture, not tested:** ConInfer has no sliding window. Its CLIP ViT-B/16 and DINOv3 see
   the whole input, so 896 px means 56 × 56 tokens (interpolated positional embeddings) and a GMM over 4× the patches,
   twice its published 28 × 28 operating point. SegEarth-OV slides 224-px windows, so each CLIP forward stays at its
   own size whatever the frame; that is plausibly why "keep the tile's scale" was a clean test for SegEarth-OV (§10) and
   is not for ConInfer. For ConInfer, matched tile resolution and its own operating point cannot be had at once.
3. Inside the 896 regime the real neighbourhood still beats a flat surround by +5.70 / +12.07, CI > 0. That restates
   c − f, not the pre-registered c − a.

| what can be said about ConInfer and context | status |
|---|---|
| at its published input (448), the real window beats the tile alone (+3.52 / +5.31) | ✅ recorded (§8, §9) |
| that gain survives keeping the tile at its own scale | ⛔ Q1, Q2 |
| the window's cost is resolution, not context | ⛔ not shown; the larger input itself breaks ConInfer (post hoc) |

## 12. LoveDA, a benchmark with no released layout — scored 22 Oct (`prereg/predict_context_loveda.md`)

LoveDA val reassembled by edge matching (`results/context_check/loveda.md`), context from val tiles only. SAM 3
(`cfg_loveda.py`, τ 0.5), the 1,236 val tiles with a full 3×3 val neighbourhood, windows 2048 (arms a, f, c) and 1536
(f, c) on the same tiles. Results `a0733e7`, `results/spill/loveda_context.{md,json}`. Gates all ✅, **G0 47.80 vs
47.80** (arm a reproduces the recorded cache on every tile). Intervals: delete-one-block jackknife, 102 blocks of 4×4
tiles; only 4 components exist.

| | prediction | measured, real-class mIoU | |
|---|---|---|---|
| L1 | c − f > 0 (2048) | **+2.19** [+0.94, +3.44] | ✅ |
| L2 | c − a > 0 (2048) | +0.67 [−0.76, +2.09] | ⛔ |
| L3 | c₁₅₃₆ − a > 0 | +0.93 [−0.16, +2.02] | ⛔ |
| L4 | f − a < 0 (2048) | **−1.52** [−2.34, −0.71] | ✅ |
| L5 | c − f > 0 in ≥ 3 of 4 components | **4 of 4** | ✅ |

**Branch: content gain only, not a protocol gain.**

| | real-class | full mIoU |
|---|---|---|
| a tile alone | 47.80 | 47.76 |
| f flat, 2048 | 46.28 | 44.77 |
| c real, 2048 | 48.47 | 45.50 |
| f flat, 1536 | 47.01 | 46.47 |
| c real, 1536 | 48.73 | 46.78 |
| **c − a (2048)** | +0.67 [−0.76, +2.09] | ⛔ **−2.26** [−3.98, −0.54] |
| c − f (2048) | **+2.19** [+0.94, +3.44] | +0.72 [−0.63, +2.08] |
| c₁₅₃₆ − a | +0.93 [−0.16, +2.02] | −0.98 [−2.25, +0.29] |

### Per class, read by which arm moves it

| class | f − a *(resolution)* | c − f *(content)* | c − a |
|---|---|---|---|
| `background` *(catch-all)* | −11.77 | −8.07 | ⛔ **−19.84** |
| building | −0.26 | −1.94 | −2.20 |
| road | −0.08 | **+4.38** | +4.30 |
| water | −0.27 | **+5.09** | +4.82 |
| barren | −0.54 | **+6.11** | +5.57 |
| forest | −2.16 | −0.98 | −3.14 |
| agricultural | **−5.82** | +0.49 | −5.33 |

### Reading

1. ⭐ **The content gain replicates on a third benchmark, and here it was predicted.** c − f > 0 was a post-hoc
   reading over 8 cells on Potsdam/Vaihingen (§9); on LoveDA it was pre-registered and holds in all 4 components,
   at both windows (1536: +1.72 [+0.60, +2.84]), and deep inside the tile (inner region +1.90 [+0.62, +3.18]).
   It lands on the classes the neighbourhood can disambiguate: road +4.38, water +5.09, barren +6.11.
2. ⛔ **The deployed window does not beat the tile alone.** SAM 3 sees a 1024 tile at 0.98× and a 2048 window at
   0.49×. The scale loss (f − a −1.52) cancels most of the content gain, and it falls on the large-area classes:
   agricultural −5.82 and forest −2.16 under the flat surround alone. On Potsdam/Vaihingen the same 2× window took
   the tile from ~2× upsampled to ~1×, which is why c − a was positive there. ⭐ **So "tile isolation understates SAM
   3" holds where the benchmark tiles are smaller than SAM 3's input, and not where they already fill it.**
3. ⛔ **On the full metric the window is worse (−2.26, CI < 0), and it is the catch-all.** `background` IoU falls
   47.52 → 27.68. Half of that already happens under the flat surround (−11.77), so it is partly scale; the other
   −8.07 comes from the real neighbourhood. ⚠️ A reading, NOT measured here (the records carry no per-class
   presence): §8's assimilation — real classes in the window raise their presence, and pixels SAM 3 used to leave
   as background are given to them. `building` also loses to content (−1.94), unlike Potsdam (+5.24).
   ⛔ Unlike OEM's artefact, LoveDA's `background` is a scored class of the benchmark, so this is a real loss on the
   benchmark's own terms and is reported as one.
4. The 1536 window halves the resolution cost (f − a −0.79) and keeps most of the content (+1.72); c₁₅₃₆ − c₂₀₄₈
   +0.26 n.s. on real classes, +1.28 [+0.45, +2.11] on full mIoU. Neither window is promoted (prereg §3).
5. Descriptive, not pre-registered: urban c − a +1.62, rural −0.67; c − f +2.98 urban, +0.48 rural. The weakest
   component on content (c1, +0.44) is the largest rural one.

### What the context paper can now say

| claim | Potsdam | Vaihingen | LoveDA |
|---|---|---|---|
| the real neighbourhood beats a neutral surround (c − f, SAM 3) | ✅ | ✅ | ✅ *pre-registered* |
| the deployed window beats the tile alone (c − a, SAM 3) | ✅ | ✅ | ⛔ real-class n.s.; full mIoU −2.26 |
| the surround's class is assimilated into the tile | ✅ | ✅ | ⚠️ consistent (catch-all lost), not measured |
