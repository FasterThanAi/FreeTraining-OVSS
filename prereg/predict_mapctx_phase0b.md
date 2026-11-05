# Pre-registration: map-context phase 0b — can the view arbiter be learned on one dataset and used on another?

**Written 5 Nov 2026, after phase 0 was scored (`results/mapctx/SCORECARD.md`) and before `scripts/mapctx_arbiter.py` has
read any real cache.** The commit hash is the timestamp. CPU only, the same four caches as phase 0.

## Why (the re-plan phase 0's branch requires)

Phase 0 found +4.58 (Potsdam) and +4.92 (Vaihingen) land-cover mIoU of room in choosing, per pixel, between the tile view
(a) and the context view (c). Every fixed label-free rule was below c. And view disagreement alone failed P3 on Potsdam
(34.5% of c's errors, bar 40%). So the arbiter must be **learned**, and its supervision must not come from the target
dataset's labels.

The re-planned training signal is **cross-dataset supervision**: fit the arbiter with labels of a *source* dataset and
apply it with zero labels to a *target* dataset. Potsdam and Vaihingen share a byte-identical six-prompt vocabulary and
pipeline but differ in sensor (RGB 5 cm vs IRRG 9 cm) and city, so they are a real domain shift. Arbitration acts only on
pixels where the two views disagree; elsewhere the prediction stays c.

## Design

**Features (per disagreement pixel, label-free, fixed now).** Here ka and kc are the argmax classes of a and c, and S is
presence.
- log top score of each view;
- top-1 minus top-2 margin of each view;
- each view's score for the other view's class;
- S_tile and S_ctx for ka and for kc, and their differences (the presence change between the views);
- whether each view's decision fell below τ;
- normalised distance to the tile border;
- in a 9×9 window: the share of pixels where the views agree, and the share predicted ka by a and kc by c.

**Two variants:**
- **class-agnostic** (primary; no class identity, so it can apply to any vocabulary);
- **with-class** (adds one-hot ka, kc; secondary).

**Target.** On a disagreement pixel, 1 if only a is right, 0 if only c is right. Pixels where both views are wrong are
excluded from fitting and scored as usual. Decision: take a where p > 0.5.

**Models.** Logistic regression (primary) and a one-hidden-layer MLP (64 units, secondary). Both in numpy, features
standardised on the training rows. At most 1,500 training rows per tile, seed 0; Adam, learning rate 5e-3,
batch 2048, 4 epochs, L2 1e-4.

**Arms on each target dataset:**

| arm | trained on | uses target labels |
|---|---|---|
| c | — | no |
| X-agn, X-cls | the **other** dataset | no |
| W-agn, W-cls | the same dataset, other half of its source images (2-fold, group-disjoint; each tile predicted by the model that did not see its source image) | yes (reference for learnability) |
| Opix | oracle | yes (upper bound) |

**Gates.**
- G-c: an arbiter that never switches reproduces c exactly.
- G-o: an arbiter given the oracle choice reproduces Opix exactly.
- G-s: `--selftest` passes.
- Phase-0 values of c reproduce (Potsdam land 71.10, Vaihingen 75.08).

## Predictions (land-cover mIoU, logistic, class-agnostic unless stated)

| | prediction | bar |
|---|---|---|
| ⭐ B1 | zero target labels: X-agn − c ≥ +1.0 on **both** directions (Potsdam → Vaihingen and Vaihingen → Potsdam) | both ≥ +1.0 |
| B2 | learnable within a dataset: W-agn captures ≥ 40% of the Opix room on Potsdam | (W − c) ≥ 0.4 (Opix − c) |
| B3 | the domain gap is modest: X-agn gain ≥ 50% of W-agn gain, both targets | ratio ≥ 0.5 |
| B4 | class identity is not needed: X-cls − X-agn ≤ +0.5 on both targets | ≤ +0.5 |
| B5 | no class loses more than 2.0 IoU under X-agn on either target | min Δ ≥ −2.0 |

## Branches (fixed now)

| outcome | what follows |
|---|---|
| B1 ✅ | phase 1 is pre-registered: M1/M2 on cached SAM 3 features, trained with source-dataset supervision for arbitration plus self-distillation where views agree; claim "zero target labels" |
| B1 ⛔, B2 ✅ | the arbiter is learnable but does not transfer with these features; phase 1 tests whether SAM 3 image features (not only scores) transfer, gated on the same B1 bar |
| B2 ⛔ | scores and presence do not separate the right view even with labels; phase 1 must bring new evidence (image features) and is gated on recovering ≥ 40% of the room within a dataset first |
| B4 ⛔ | the class-specific rule carries the gain; open-vocabulary generality is not claimed for the arbiter |

No feature, bar or arm is changed after the run.

## Run (workstation, segov3 or any env with numpy)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/mapctx_arbiter.py --selftest
python scripts/mapctx_arbiter.py \
  --potsdam ~/outputs/potsdam_full/cache ~/outputs/potsdam_ctx_full/cache \
  --vaihingen ~/outputs/vaihingen_full/cache ~/outputs/vaihingen_ctx_full/cache \
  --tau 0.1 --out results/mapctx/phase0b
git add results/mapctx && git commit -m "Map-context phase 0b results" && git push
```
