# Pre-registration: joint-query consistency (the guide's combination question, zero labels)

Written 12 Nov 2026, before any run. Branch `fable/research`. Stage 1 CPU; stage 2 GPU, about two hours, after
Stage D.

## 1. Question (from the guide's notes of 12 Nov, clarified by the student)

SAM 3 asked for one class at a time gives one map per class (M_B, M_S, M_R). SegEarth-OV3 already combines them:
the highest score wins, and a pixel whose best class scores below the published threshold goes to the catch-all.
That combined map is the guide's M̄_C; its "gaps" are those below-threshold pixels. The guide asks for a better
combination rule, with **no labelled tile anywhere**, that stays close to the map of one joint query (all class
names in one prompt, M_C) and generalises across datasets.

A joint query cannot return class identities, only "something of my vocabulary is here". So the testable form of
the constraint |M̄_C − M_C| ≈ 0 is: **the per-class map and the joint map should agree on where there is something.**
Rules, none with a fitted parameter:
- **fill:** where the joint map fires and the per-class rule left a gap, keep the best class;
- **veto:** where a class was kept and the joint map is silent, send the pixel to the catch-all;
- **both.**

## 2. Closed results that bear on this

Predict failure:
- Label-free threshold estimation is closed (six routes); filling gaps is a local threshold change.
- Cross-model agreement is closed (correlated errors); here both maps come from the same model.
- Stage 0: features of the per-class score maps cannot find the right gaps (C1 ⛔).
- Conflict rules: "fill only catch-all pixels" with the tree specialist gave +0.02 to +0.22.

Two or more predict failure, so the difference must be named: **the selector is a new query to the model, not a
function of the per-class score maps, and not a second model.** Stage 0 also measured that the room is large
(perfect abstention 54–85 real-class mIoU). Whether a joint prompt carries that information is unmeasured. The
ceiling (stage 1) decides whether stage 2 is run at all.

## 3. Stage 1: the ceiling (CPU, recorded caches, draw-0 evaluation tiles, five datasets)

- A: the published rule. F_all: fill every gap (threshold 0). F_orc: fill exactly the gaps whose best class is
  right (peeking oracle).
- The requirement on a selector: expected land-cover mIoU when it fills a share r of the right gaps and a share f
  of the wrong ones (uniformly within each group), on a grid; and the break-even f at r = 0.5.
- Gate G-A: A equals the record within 0.005.

Predictions:
- **K1 ⭐ (kill line):** F_orc − A ≥ +3.0 land-cover on ≥ 3 of 5. If not, stage 2 is not run.
- **K2:** F_all − A < +1.0 on ≥ 3 of 5 (naive filling is not the answer; a selector is needed).
- **K3:** at r = 0.5 the break-even f is ≥ 25% on ≥ 3 of 5 (a mediocre selector would still gain).

Expectation: K1 holds, K2 holds, K3 uncertain.

## 4. Stage 2: the joint query (GPU; fixed now, run only if K1 holds)

- **Joint prompt (primary):** the first prompt word of every real class of the dataset, in config order, joined by
  ", " (for example "building, road, water, barren, forest, agricultural"). **Sensitivity (one, reported, not
  selected on):** the same words joined by " or ". No other wording is tried.
- The joint prompt goes through the same SegEarth-OV3 pipeline as a class word (same windows, same aggregation of
  the two heads, same presence gate), giving one score map per tile on the record's grid.
- The joint map fires where its score ≥ the dataset's published threshold. No new threshold.
- Arms on the draw-0 evaluation tiles: A; fill; veto; both; **control M** (fill the same number of gap pixels per
  dataset, taking the gaps with the highest per-class score: tests whether the joint map's *location* matters);
  F_orc from stage 1 for reference.
- Measured selector quality: r and f of the joint map on the gaps.
- Intervals: 95% scene bootstrap, paired. Cost: seconds per tile and memory of the extra query.
- Gates: G-A as above; G-word (a single class word sent through the joint-query path reproduces that class's
  cached score map within 1e-3 on 20 tiles); G-count.

Predictions:
- **J1 ⭐ (kill line):** fill − A ≥ +1.0 land-cover with interval above 0 on ≥ 3 of 5.
- **J2:** fill − control M > 0 with interval above 0 on ≥ 3 of 5.
- **J3:** fill does not lower full mIoU by more than 0.5 on any dataset.
- **J4:** veto does not help: veto − A ≤ 0 on ≥ 3 of 5.
- **J5:** the " or " wording changes fill − A by less than 0.5 on ≥ 3 of 5 (the rule does not hinge on wording).

Expectation: J1 uncertain, leaning to fail; J2 uncertain; J3 holds; J4 holds; J5 uncertain.

## 5. Branches

- K1 ⛔: closed before the GPU. Reported as a ceiling.
- J1 ✅ and J2 ✅: a zero-label combination rule from a joint query. Next: a prior-art search and a second pipeline
  (ProC-SAM3) before any claim.
- J1 ✅, J2 ⛔: the gain is "fill more", not the joint map; reported as a threshold effect.
- J1 ⛔: closed. The measured r and f say why. No other joint wording, rule or threshold is tried on these tiles.

## 6. Limits

One pipeline; draw-0 evaluation tiles; the oracle and selector grid assume uniform selection within right and
wrong gaps; the joint prompt is outside SAM 3's one-concept design, so a weak joint map is a likely outcome.

## 7. Commands

```
python scripts/joint_fill.py selftest
python scripts/joint_fill.py ceiling --out results/joint_fill --workers 16
```
