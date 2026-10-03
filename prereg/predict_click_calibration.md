# Pre-registration: per-class thresholds from clicks (kill test)

**Written 3 Oct 2026, BEFORE any real cache is read.** `git log` is the timestamp. Not edited
afterwards. Script: `scripts/click_calibration.py`. Tests: `scripts/test_click_calibration.py`
(all pass on synthetic caches, including fold partitions identical to `tau_cv.py` in the plain,
grouped and stratified modes, and the no-catch-all sink).

## The idea

`THRESHOLD_LAW_RESULTS.md` §11 showed the optimal per-class threshold is the argmax of
`IoU(t) = TP(t) / (N(t) + K − TP(t))`, rebuilt from
- `n(b)`: pixels the class wins per score bin. **Needs no labels.**
- `K`: the class's true pixel count. Replacing it by `N(0)` (pixels the model assigns to the
  class) costs **0.01–0.33 mIoU** on SAM 3. **Needs no labels.**
- `q(b)`: the precision of those pixels per bin. **The only labelled object**, needed to about
  ±0.05.

So the ~200 dense calibration tiles mostly measure free quantities. `q` is a proportion, and
proportions can be estimated from **point labels**: show an annotator a pixel the model assigned
to class c, ask whether it is c.

## The estimator, fixed now

- Unlabelled: `n(b)` and `K = N(0)` from **all** calibration-fold tiles.
- Clicks: **M per real class**, spread **equally over 20 score strata of width 0.05**
  (water-filling; never more clicks than a stratum has pixels), drawn uniformly within a stratum.
- Curve: per-stratum precision, **isotonic (non-decreasing) weighted by clicks**; a stratum with
  pixels but no clicks takes its nearest lower clicked neighbour.
- Threshold: argmax of the rebuilt IoU(t) on the 200-bin grid; ties go to the higher threshold.
- Clicks are simulated as hypergeometric draws on the calibration folds' histogram.
- Primary budget **M = 300 clicks per class**. M = 50, 100 and 1000 are printed as a curve and
  never selected.
- Lever 1 only. The scale (lever 2) is out of scope here.

## Protocol

Same 5 folds as `tau_cv.py` (same seed 0 and branches; asserted by the tests), each pipeline at
its published τ, fit objective `real`, 5 random draws per sampled arm.

| cache | τ | folds |
|---|---|---|
| LoveDA `~/outputs/loveda_full_all/cache` | 0.5 | plain |
| Potsdam `~/outputs/potsdam_full/cache` | 0.1 | plain |
| Vaihingen (val cache) | 0.1 | grouped by area `(area\d+)(?=_)` |
| UAVid train `~/outputs/uavid_train_full/cache` | 0.3 | grouped by flight, augmented copies excluded |
| DLRSD `~/outputs/dlrsd_full/cache` | 0.1 | stratified by category `^([a-z]+)` |
| ConInfer LoveDA `~/outputs/coninfer_loveda/cache` | 0.8 | plain |

OpenEarthMap is excluded in advance: 384 tiles cannot resolve a one-point effect (WEEK3 §9b).

## Gates (a failure stops interpretation)

- **G0.** The dense arm reproduces the recorded five-fold lever-1 gain of that cache within 0.05
  (e.g. LoveDA +1.18, ConInfer +2.51, DLRSD +2.37).
- **G1.** `law_exact` (q and K exact) equals `dense_all` within 0.05 mIoU on every fold.

## Predictions

| | prediction | across caches |
|---|---|---|
| **K1** ⭐ *kill line* | `click_strat_300` reaches **≥ 80%** of `dense_all` | ≥ 4 of 6 |
| **K2** | `click_strat_300` beats the dense sweep on **25 tiles** by **≥ +0.5** mIoU | ≥ 4 of 6 |
| **K3** *control* | `click_strat_300` > `click_unif_300` (spreading over the score axis does the work) | ≥ 4 of 6 |
| **K4** | `click_strat_300` clears the project gate (mean − 2sd > 0, every fold positive) | ≥ 4 of 6 |
| **K5** | `law_Khat` stays within 0.4 of `law_exact` (the known K = N(0) cost) on the SAM 3 caches | 5 of 5 |
| **K6** | ConInfer is where clicks do worst relative to dense (K = N(0) cost 1.09 there) | — |

Point estimate for K1: about 90% on the SAM 3 caches.

## Branches

| outcome | what we do |
|---|---|
| G0 or G1 fails | Stop; it is a bug, not a result. |
| K1 fails | ⛔ **Closed.** Clicks do not replace dense tiles. No other strata count, allocation, smoothing or budget is tried. Reported as a measured negative. |
| K1 holds, K3 fails | Clicks work but the stratification is not why. Report uniform clicks as the method; no claim about sampling design. |
| K1 and K2 hold | Lever 1 needs clicks, not tiles. Next, in order: a separately pre-registered real click study (a person clicks; time per click measured), then whether lever 2 has an equivalent condition. |
| K1 holds, K2 fails | Clicks match the full set but do not beat a small dense set. Report the annotation-time argument only. |

⛔ **Not allowed after seeing a result:** changing the 20 strata, the equal allocation, the
isotonic fit, `K = N(0)`, the primary M, the folds, or dropping a cache.

## Known limits, stated now

- **Simulated clicks are perfect.** A real annotator errs; that belongs to the real-click study.
- **A dense tile also costs time.** Annotation time per click against per tile is not measured
  here; the claim this run can support is "clicks reach X% of the dense gain", not "N times
  cheaper".
- **The ignore mask is used.** Histograms exclude no-data pixels, so `n(b)` is computed over
  labelled pixels only. LoveDA has 2.6% no-data; UAVid and DLRSD have none.

## Cost

CPU only, existing caches, about the cost of one `tau_cv.py` run per cache.

---

## Outcome — 3 Oct 2026: ⛔ CLOSED

Gates pass (G0 within 0.04, G1 = 0.000 on all six). **K1 holds on 2 of 6** (DLRSD 102%,
Vaihingen 96%) against a bar of 4. K2 3/6, K3 3/6, K4 2/6, K5 3/5, K6 ✅. The limiting factor is
`K = N(0)`, whose held-out cost (0.72–2.80 mIoU where it fails) was understated by the in-sample
figure this pre-registration relied on. Full record: `CLICK_CALIBRATION_RESULTS.md`.
