# Pre-registration: context spillover in SAM 3 (Potsdam pilot)

**Committed 18 Oct 2026, BEFORE any frame of this experiment was run.** Code: `scripts/context_spill.py`.
Synthetic gate: `scripts/test_context_spill.py` (passes; see §3).

## 0. The question, and why it is new

**Does what surrounds a tile change what SAM 3 predicts inside it, class by class, and through which
part of the model?**

Two measured results in this repo make the question sharp:
- **Context helps a lot.** The real neighbourhood adds +4.25 mIoU on Potsdam and +2.82 on Vaihingen
  with no labels (`CONTEXT_PADDING_RESULTS.md`). Any realistic surround alone gives Potsdam `tree`
  **+9.42** IoU (arm e − f).
- **The presence gate must match the view.** Giving the tile-only dense maps the context-window
  presence costs `car` **−26.7** IoU (§11 there). So S_pres is a property of the whole frame, and it
  can switch a class on in pixels that hold no evidence for it.

Together these predict a **hazard**: if the frame contains a lot of class k, S_pres(k) rises, and k
may be predicted on pixels that are not k. That would make every per-pixel decision partly a decision
about the frame, and it would explain the context gain and the transplant loss as one mechanism.

**Prior art, stated before the claim.**
- **Object transplanting.** Rosenfeld et al. 2018 (*The Elephant in the Room*) showed that a pasted
  object changes a detector's outputs elsewhere in the image (natural images, CNN detectors).
- **Context reliance.** Shetty et al. 2019 (*Not Using the Car to See the Sidewalk*) measured context
  reliance in segmentation by removing objects.
- **Image-level context conflicts.** A 2026 counterfactual benchmark for SAM 3 (CAFE, arXiv
  2605.09591) tests these at the image level on natural images.
- **SAM 3 hallucinations in RS.** A SAM 3 remote-sensing evaluation (arXiv 2607.09583) reports
  presence-head false-positive hallucinations.
- **Adversarial presence attacks.** An adversarial paper attacks the presence gate (arXiv 2608.05983).

**None of them** measures a dense, cross-region, class-specific spillover from natural surrounds of
controlled composition, or splits it exactly into gate-mediated and evidence-mediated parts, or ties
it to the tiling protocol of RS benchmarks. **That decomposition and the RS tiling consequence are the
claim**; non-local context effects as such are not new.

## 1. Design (fixed)

**Data.** Potsdam val, the published config (`cfg_potsdam.py`, τ 0.1, `bg_idx` 5 = clutter).
**Interior tiles only**, so the 512² tile always sits at offset (256, 256) of a 1024² frame.
Sample: 22 per source image, seed 0 → **308 tiles from 14 images**.

Each tile is shown in **11 frames**. Only its own 512² pixels are scored.

| arm | surround |
|---|---|
| `f` | flat, the source image's mean colour (neutral; f − a = −0.23 already measured) |
| `H<k>` | real 1024² window from ANOTHER source image whose ring is RICHEST in class k (random among the top 10 of a 512-stride grid) |
| `L<k>` | real 1024² window from another source image whose ring holds ≤ 1% of k (random) |

k ∈ {road, building, grass, tree, car}. Donor ground truth is used **only to choose surrounds**.
Nothing about the scored tile chooses anything.

**Measured per frame.** The segmentor's prediction, its P_fused (dual-head scores before the gate),
and S_pres, all read off the instrumented segmentor.

**Statistics.**
- **Spillover** S_k = FP rate of k on the tile under H_k − under L_k, in percentage points of the
  tile's non-k pixels, pooled over tiles.
- **Interval:** delete-one-source-image jackknife, t interval (13 df).
- **Inner region:** the same on the inner 256², which is ≥ 128 px from any surround pixel.
- **Mediation:** recombine dense-from-H with presence-from-L and the reverse; Shapley shares of S_k.

## 2. Predictions

| | prediction | bar | confidence |
|---|---|---|---|
| **G** *(gate)* | recombining a frame with its own presence reproduces the segmentor | ≤ 1e-4 of pixels differ | high |
| ⭐ **P1** | spillover exists | S_k ≥ +0.25 pp **and** jackknife CI > 0, for **≥ 3 of 5** classes | moderate |
| **P2** | it is non-local | inner-256² S_k CI > 0 for ≥ 2 classes | moderate |
| **P3** | it is concept-specific | S_k > mean off-diagonal ΔFP of the same H/L pair, ≥ 4 of 5 | moderate |
| **P4** | the gate sees the surround | mean ΔS_pres(k) > 0 for all 5 | high |
| ⭐ **P5** | it runs through the presence gate | Shapley presence share ≥ 0.5 of a positive S_k, for ≥ 3 classes | **low** (§11 of CONTEXT_PADDING found the context gain mostly dense + interaction) |
| **P6** | it hallucinates absent classes | on tiles with no k, H_k raises the k-predicted share by ≥ 1 pp, ≥ 2 classes | low |
| **K** | KILL | every S_k CI contains 0 **and** every \|S_k\| < 0.25 pp | — |

Also reported, not scored: Δ recall of k (the helpful side of the same mechanism), Δ real-class
mIoU between H_k and L_k, and arm f's mIoU on the sample.

## 3. Branches (fixed now; the report prints the one that fires)

| outcome | reading |
|---|---|
| G ⛔ | nothing is read; fix the instrument |
| **K fires** | no detectable spillover: SAM 3's context gain is local evidence, with no composition hazard. **Direction closes.** |
| **P1 ✅, P5 ✅** | concept spillover exists and runs through the presence gate. Phase 1 (own pre-registration): dose-response in ring share, Vaihingen, CLIP sliding-window methods as the no-global-gate contrast, a mitigation |
| **P1 ✅, P5 ⛔** | spillover exists and runs through the dense evidence (global attention), not the gate. Phase 1 as above, mechanism restated |
| P1 ⛔, K not fired | partial: report per class; no phase 1 without a new pre-registration |

**Synthetic gate** (`test_context_spill.py`, passed before commit):
- the decision rule matches a brute-force loop;
- a pixel-local fake model gives S_k = 0 for all classes and K fires;
- a presence-mediated fake gives P1 ✅, P5 ✅ with presence share 1.00;
- a dense-mediated fake gives P1 ✅, P5 ⛔ with presence share 0.00.
- a null with random per-frame presence jitter, unrelated to content, gives P1 ⛔ in 3 of 3 seeds
  (scratch check, not part of the committed test).

⛔ **Not allowed after seeing data:**
- changing the window, stride, `--top`, `--low`, `--inner`, the sample size or seed, τ, the donor
  rule, the statistic, or the bars;
- adding classes or arms.

## 4. Cost and command

GPU, `segov3` env, in `~/SegEarth-OV-3`: 308 tiles × 11 frames ≈ **55 min**; RAM ≈ 2 GB (the
14 source images). Output is small (per-tile confusions). Run, status and commit:
`scripts/spill_status.sh`.
