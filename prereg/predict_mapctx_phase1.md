# Pre-registration: map-context phase 1 — do SAM 3's image features locate the right view?

**Written 6 Nov 2026, after phase 0b was scored (`results/mapctx/SCORECARD.md`, `2639ba2`), before
`scripts/mapctx_features.py` has run and before `scripts/mapctx_phase1.py` has read any cache.** The commit hash is
the timestamp. One GPU pass per dataset (features only), then CPU.

## Why (the branch phase 0b fired)

Phase 0b's B2 failed: with target labels, an arbiter on 18 score/presence features reached only +0.75 of the +4.58
land-cover room on Potsdam (16%; Vaihingen +1.14 of +4.92, 23%). Its pre-registered branch reads: *phase 1 must
bring new evidence (image features) and is gated on recovering ≥ 40% of the room within a dataset first.* This is
that test. Nothing else about the task changes: on a pixel where the tile view (a) and the context view (c)
disagree, choose one; elsewhere the prediction stays c.

## Features (fixed now)

- **S** — the 18 phase-0b features, unchanged (control).
- **I** — SAM 3's prompt-free `vision_features` of each view, bilinearly sampled at the pixel:
  - view a from the tile's own forward pass;
  - view c from the 1024 window's forward pass, at the same ground location;
  - one PCA basis, K = 32 components, shared by both views and fitted label-free on 100 random disagreement
    pixels per tile of the training dataset only (for X arms: the source dataset);
  - plus the cosine and the relative distance between the two raw vectors.
  - 66 columns in total.
- **SI** — S and I together (**primary**).
- `vision_features` is chosen over `backbone_fpn[0]` because of the earlier feature screen
  (`FEATURE_SCREEN_RESULTS.md`: grass/tree AUC 0.885 against 0.713).
- No class identity is given to any model. Image features may still carry class information implicitly; B4 in
  phase 0b showed explicit class identity hurts across datasets, so it stays out.

## Models and protocol (fixed now)

- **Primary model:** a one-hidden-layer MLP (64 units). Logistic regression is secondary. The MLP is primary here
  because the question is learnability: whether the information is present at all.
- **Training:** numpy, features standardised on the training rows, Adam, learning rate 5e-3, batch 2048, 8 epochs,
  L2 1e-4, seed 0. At most 600 training rows per tile.
- **Target:** 1 if only a is right, 0 if only c is right; pixels where both are wrong are excluded from fitting.
  Decision rule: switch to a where p > 0.5.
- **Arms:**
  - **W** — same dataset, 2-fold over source images; each tile is scored by the model that did not see its image.
    Uses target labels; this is the gate.
  - **X** — trained on the other dataset. Zero target labels.
  - **c**, **Opix** — as in phase 0b.
- **Data:** the same four score caches as phase 0b, τ 0.1, the same scored tiles (Potsdam 2016, Vaihingen 364 of
  398). Features are cached by `scripts/mapctx_features.py`.

## Gates

| | | |
|---|---|---|
| G-c / G-o | never-switch reproduces c; oracle-switch reproduces Opix (both datasets) | exact |
| G-land | c land 71.10 Potsdam, 75.08 Vaihingen (phase 0) | ± 0.01 |
| G-feat | every scored tile has a feature file whose stored window equals the context cache's window | refuse otherwise |
| G-img | the in-memory windows equal the materialized arm-c windows the context cache was made from (first 20 per dataset, pixel for pixel), where those windows are still on disk | exact |
| G-s | `--selftest` passes for both scripts | PASS |
| check | W-S-lr reproduces phase 0b's W-agn-lr within ± 0.40 (+0.75 / +1.14); rows and epochs differ, so this is a check, not a bar | stop and investigate if off |

## Predictions (land-cover mIoU change vs c)

| | prediction | bar |
|---|---|---|
| ⭐ **I1** | within Potsdam, image features locate the right view: W-SI-mlp ≥ 40% of (Opix − c) | ≥ 0.4 × room |
| I2 | the same on Vaihingen | ≥ 0.4 × room |
| I3 | the gain comes from the image features: W-SI-mlp − W-S-mlp ≥ +0.5 on both | ≥ +0.5 |
| ⭐ **I4** | zero target labels: X-SI-mlp − c ≥ +1.0 in both directions (phase 0b's B1 bar) | both ≥ +1.0 |
| I5 | the domain gap is modest: X-SI-mlp ≥ 50% of W-SI-mlp on both | ratio ≥ 0.5 |
| I6 | no class loses more than 2.0 IoU under X-SI-mlp on either dataset | min Δ ≥ −2.0 |

**My expectation, written down so it can be wrong.** I expect I1 to fail narrowly: W-SI-mlp about **+1.3** on
Potsdam (bar +1.83) and **+1.6** on Vaihingen (bar ≈ +1.97); X-SI-mlp about +0.7 / +1.0. The reasons:

- In the feature screen, SAM 3's image features beat its text head on grass/tree only slightly (0.885 vs 0.875).
- Phase 0 found 65% (Potsdam) and 57% (Vaihingen) of c's errors are shared by both views, so they lie outside
  this task.

The test is run anyway because the phase-0b branch requires it, it costs one encoder pass per dataset, and either
answer closes the arbiter question with a measured bound.

## Branches (fixed now)

| outcome | what follows |
|---|---|
| I1 ⛔ | Neither scores nor SAM 3 image features locate the right view, even with target labels. **Per-pixel view arbitration is closed**, and the phase-0 room is reported as a measured but unreached ceiling. MapCtx continues only if a different mechanism is pre-registered, e.g. a module that builds new evidence from neighbouring tiles' features instead of choosing between two views. Otherwise the project moves to the backup direction (`RESEARCH_DIRECTION_MAPCTX.md` §7). The choice goes back to the user. |
| I1 ✅, I4 ⛔ | Learnable with image features and target labels, but not transferable. Phase 2 is label-free target adaptation (self-training on the target where the views agree), gated on the I4 bar. |
| I1 ✅, I4 ✅ | A zero-target-label arbiter works on two ISPRS datasets that share prompts. Before any claim: a third dataset of a different sensor (LoveDA, reassembled val), and the cost table. |
| I3 ⛔ with I1 ✅ | The gain is the model, not the image features; reported as such. |

No feature, bar, arm, model or dataset is changed after the run. A failed prediction is reported as failed.

## Cost (rule 5 of review v6)

- At deployment the image features come from the same two encoder passes that produce views a and c. The arbiter
  adds one small MLP on about 14% of the pixels, so the cost is **2 SAM 3 passes per tile** (as for arm c alone).
- `mapctx_features.py` re-runs the encoder only because the score caches do not store features. It records s/tile,
  peak GPU memory and the GPU name in `meta.json`, and the results file prints them.

## Run (workstation)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/mapctx_phase1.py --selftest
conda activate segov3 && cd ~/SegEarth-OV-3
# 1. disk check first: prints MB/tile, s/tile, projected total and free space, then stops
python ~/FreeTraining-OVSS/scripts/mapctx_features.py --config configs/cfg_potsdam.py \
  --out ~/outputs/mapctx_feat_potsdam --dry-run 3
# 2. the two passes (add --check-windows <dir of the arm-c window PNGs> if they are still on disk)
nohup sh -c 'python ~/FreeTraining-OVSS/scripts/mapctx_features.py --config configs/cfg_potsdam.py --out ~/outputs/mapctx_feat_potsdam && \
  python ~/FreeTraining-OVSS/scripts/mapctx_features.py --config configs/cfg_vaihingen.py --out ~/outputs/mapctx_feat_vaihingen' \
  > ~/logs/mapctx_feat.log 2>&1 &
# 3. CPU
cd ~/FreeTraining-OVSS
python scripts/mapctx_phase1.py \
  --potsdam ~/outputs/potsdam_full/cache ~/outputs/potsdam_ctx_full/cache ~/outputs/mapctx_feat_potsdam \
  --vaihingen ~/outputs/vaihingen_full/cache ~/outputs/vaihingen_ctx_full/cache ~/outputs/mapctx_feat_vaihingen \
  --tau 0.1 --out results/mapctx/phase1
git add results/mapctx && git commit -m "Map-context phase 1 results" && git push
```
