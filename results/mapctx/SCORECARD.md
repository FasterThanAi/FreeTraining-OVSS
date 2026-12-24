# Map-context phase 0 — scorecard (`prereg/predict_mapctx_phase0.md`)

Gates: K0 ✅ (Potsdam a 57.87, c 62.07, identical to the recorded presence-swap run), K1 ✅ (0 px), K2 ✅.
Vaihingen: 364 of 398 tiles (34 edge tiles at odd offsets skipped, as pre-registered).

| | prediction | Potsdam | Vaihingen | |
|---|---|---|---|---|
| ⭐ P1 | per-pixel view oracle − c ≥ +3.0 land | **+4.58** | +4.92 | ✅ |
| P2 | label-free fusion G − c < +0.5 | **−1.59** | −0.13 | ✅ (cheap fusions are worse than c) |
| ⭐ P3 | c's error rate disagree ÷ agree ≥ 3.0 **and** ≥ 40% of c's errors inside the disagreement | 3.19× ✅, **34.5%** ⛔ | 4.90× ✅, 42.9% ✅ | ⛔ on Potsdam (primary) |
| P4 | per-tile oracle − c ≤ +1.0 | **+1.82** | +0.95 | ⛔ on Potsdam |
| P5 | P1 and P3 hold on Vaihingen | | | ✅ |

**Branch fired (as written): P1 ✅ P3 ⛔ → room exists, but view disagreement alone is not a sufficient label-free training
signal; phase 1's training signal is re-planned before any code.** P4 ⛔ → a per-tile switch is recorded as a further
baseline.

Reading, not a new claim:
1. All of the room (+4.58 / +4.92) lies inside the disagreement set by construction: 14.2% / 13.3% of pixels, where c is
   wrong about half the time (48.9% / 53.3%). Choosing the right view there is worth +4.6 to +4.9 land-cover mIoU.
2. Every label-free rule tried (geometric mean, max, higher confidence) is **below** c. The decision cannot be read off
   the scores by a fixed rule; it has to be learned.
3. 65% (Potsdam) / 57% (Vaihingen) of c's errors are shared by both views. No arbiter between these two views can
   reach them; they need new evidence.
4. Per class, the better view is partly consistent across the two datasets (road prefers max/tile on both; building and
   tree prefer context on both; grass flips). That is what phase 0b tests: whether the arbitration rule learned on one
   dataset holds on the other.

# Map-context phase 0b — scorecard (`prereg/predict_mapctx_phase0b.md`, results `2639ba2`)

Gates: G-c ✅ and G-o ✅ on both datasets; phase-0 c reproduces (Potsdam land 71.10, Vaihingen 75.08).

| | prediction | Potsdam | Vaihingen | |
|---|---|---|---|---|
| ⭐ B1 | zero target labels: X-agn − c ≥ +1.0 both directions | +0.58 | +0.96 | ⛔ |
| B2 | W-agn ≥ 40% of the Opix room (Potsdam) | +0.75 of +4.58 = 16% | | ⛔ |
| B3 | X-agn ≥ 50% of W-agn, both | 0.58 / 0.75 | 0.96 / 1.14 | ✅ |
| B4 | X-cls − X-agn ≤ +0.5, both | −0.68 | −0.35 | ✅ |
| B5 | no class loses > 2.0 IoU under X-agn | worst −0.84 | worst −1.66 | ✅ |

**Branch fired (as written): B2 ⛔ → scores and presence do not separate the right view even with target labels;
phase 1 must bring new evidence (image features) and is gated on recovering ≥ 40% of the room within a dataset first.**

Reading, not a new claim:
1. With zero target labels the arbiter is positive on both datasets (+0.58 / +0.96 land) but below the bar. No interval
   was computed, so "positive" is a point estimate only.
2. Even with target labels (W) the class-agnostic arbiter reaches 16% (Potsdam) / 23% (Vaihingen) of the room. The
   18 score/presence features carry little of the information that decides which view is right.
3. The domain gap is not the problem (B3): what is learned transfers almost fully; little is learned.
4. Class identity helps within a dataset (W-cls-lr +2.17 on Potsdam) and hurts across datasets (B4): the class rule
   that helps is dataset-specific.
5. The gain lands on road (+3.44 / +3.36) and Vaihingen grass (+3.69); building loses on both (−0.84 / −1.66).
6. Scope: two datasets with identical prompts; arm c needs a 1024 window pass, so every arm here costs two SAM 3
   passes per tile, not one.

# Map-context phase 1 — scorecard (`prereg/predict_mapctx_phase1.md`, results `30a3013`)

Gates: G-c ✅ G-o ✅ G-land ✅ (71.10 / 75.08) on both; G-feat ✅ (every scored tile's stored window equals the context
cache's); the score-only check reproduces phase 0b (W-S-lr +0.74 / +1.13 vs +0.75 / +1.14). ⚠️ G-img not run: no
materialized window directory was passed (`windows checked 0`). The window geometry check (G-feat) did pass.

| | prediction | Potsdam | Vaihingen | |
|---|---|---|---|---|
| ⭐ I1 | W-SI-mlp ≥ 40% of the room (Potsdam) | +0.97 of +4.58 = 21% | | ⛔ |
| I2 | the same on Vaihingen | | +1.21 of +4.92 = 25% | ⛔ |
| I3 | W-SI-mlp − W-S-mlp ≥ +0.5, both | +0.10 | +0.02 | ⛔ |
| ⭐ I4 | X-SI-mlp − c ≥ +1.0, both | −0.52 | +0.80 | ⛔ |
| I5 | X-SI-mlp ≥ 50% of W-SI-mlp, both | −0.52 / +0.97 | +0.80 / +1.21 | ⛔ |
| I6 | no class loses > 2.0 IoU under X-SI-mlp | worst −2.90 (tree) | worst −1.16 | ⛔ |

**Branch fired (as written): I1 ⛔ → neither SAM 3's scores nor its image features locate the right view, even with
target labels. Per-pixel view arbitration is CLOSED. The phase-0 room (+4.58 / +4.92) is reported as a measured,
unreached ceiling. MapCtx continues only under a new pre-registration of a different mechanism, else the backup
direction; the decision is the user's.**

Reading, not a new claim:
1. My stated expectation (+1.3) was too optimistic. The image features add **+0.10 / +0.02** over scores alone.
2. Image features ALONE are below c within a dataset (W-I −0.25 / −0.57 MLP, −0.14 / −0.08 LR), although the share
   "a right" is 0.43 and a model with no information would never switch. A possible reading, not tested: what an MLP
   learns from appearance on one half of the source images does not hold on the other half.
3. Across datasets the image features hurt (X-SI-mlp −0.52 on Potsdam, below X-S-lr +0.61); Potsdam `tree` −2.90.
4. Cost, measured: the two encoder passes take 0.81 s/tile on the RTX 2000 Ada, with a peak of 4.5 GB.
5. What stands from phases 0–1: on Potsdam and Vaihingen, per-pixel choice between the tile view and the context view
   is worth +4.6 to +4.9 land-cover mIoU, and no label-free fusion, score-feature arbiter or image-feature arbiter
   (even with target labels) recovers more than a quarter of it.
