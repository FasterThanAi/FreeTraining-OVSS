# Per-class thresholds from clicks — ⛔ CLOSED, and the reason is K, not the clicks

**3 Oct 2026.** `scripts/click_calibration.py`, pre-registered in
`prereg/predict_click_calibration.md` (`0db17f4`) before any real cache was read. CPU only,
six caches, the same five folds as `tau_cv.py`, fit objective `real`, 5 draws per sampled arm.

## Gates — both pass on all six

| | LoveDA | Potsdam | Vaihingen | UAVid | DLRSD | ConInfer |
|---|---|---|---|---|---|---|
| G0 `dense_all` vs recorded | +1.18 / +1.18 | +0.59 / +0.59 | +1.98 / +2.02 | +1.34 / +1.34 | +2.37 / +2.37 | +2.51 / +2.51 |
| G1 law (exact q, K) = sweep | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

⭐ G1 at 0.000 on six caches is a fourth independent confirmation of separability: rebuilding
IoU(t) from the law and taking its argmax **is** the coordinate-ascent fit.

## The result — Δ mIoU over the published τ, held out, five-fold

| arm | LoveDA | Potsdam | Vaihingen | UAVid | DLRSD | ConInfer |
|---|---|---|---|---|---|---|
| `dense_all` *(the method)* | +1.18 | +0.59 | +1.98 | +1.34 | +2.37 | +2.51 |
| ⭐ `law_Khat` *(exact q, K = N(0))* | **+0.43** | **+0.37** | +1.97 | **+0.62** | +2.44 | **−0.29** |
| `dense_25` | −0.75 | −0.22 | +1.28 | +0.79 | −0.29 | +2.02 |
| `dense_200` | +0.79 | +0.46 | +1.94 | +1.34 | +1.97 | +2.48 |
| `click_strat_300` | +0.00 | +0.24 | **+1.91** | +0.46 | **+2.41** | −0.80 |
| `click_unif_300` | +0.26 | +0.21 | +1.90 | +0.58 | +2.28 | −0.28 |
| `click_strat_1000` | +0.02 | +0.27 | +2.10 | +0.47 | +2.50 | −0.19 |

## Predictions, scored

| | prediction | caches passing | |
|---|---|---|---|
| **K1** ⭐ | clicks(300) ≥ 80% of dense | **2 of 6** (DLRSD 102%, Vaihingen 96%) | ⛔ **FAIL — kill line** |
| K2 | clicks(300) − dense(25) ≥ +0.5 | 3 of 6 | ⛔ |
| K3 | stratified > uniform | 3 of 6, margins ≤ 0.13 | ⛔ |
| K4 | clicks(300) clears the gate | 2 of 6 | ⛔ |
| K5 | `law_Khat` within 0.4 of exact, SAM 3 | 3 of 5 (LoveDA −0.75, UAVid −0.72) | ⛔ |
| K6 | ConInfer worst | yes (−32%) | ✅ |

⛔ **Closed by its own branch table.** No other strata, allocation, smoothing or budget is tried.

## ⭐ Why it failed: the ceiling was set by K = N(0), and clicks never had a chance

Read the `law_Khat` row. It uses the **exact** precision curve, so it is the best any click
estimator with K = N(0) can do. **Clicks track it on every cache**:

- Where K = N(0) is harmless (**DLRSD 103%, Vaihingen 100%** of dense), 300 clicks per class
  reach **102% and 96%**, every fold positive, beating 25 dense tiles by +2.71 and +0.63.
- Where it is not (LoveDA 37%, Potsdam 62%, UAVid 46%, ConInfer −11%), clicks cannot exceed it.

So **the curve was the easy part**; 50–300 clicks get it right. The pre-registration assumed K
was nearly free because `THRESHOLD_LAW_RESULTS` §11 measured its cost at 0.01–0.33 mIoU. That
was **in-sample** (fit and scored on the same pixels). **Held out it costs 0.75 on LoveDA, 0.72
on UAVid and 2.80 on ConInfer.** Both papers stated the in-sample figure as if it were the
deployment cost; corrected 3 Oct (`\clkKheldLove`, `\clkKheldUav`).

⭐ **Why DLRSD and Vaihingen are the exceptions, plausibly:** N(0) = K exactly when a class's
false positives equal its false negatives. DLRSD has no catch-all to lose pixels into, and
Vaihingen's catch-all is 0.90% of pixels; LoveDA's is 36%. ⚠️ Post hoc, two points, not tested.

## Other findings worth keeping

- **`denselaw_n` does not beat `dense_n`** on LoveDA/DLRSD at small n: the law plug-in with
  labels from n tiles is no more label-efficient than the sweep there, again because it inherits
  K = N(0).
- **Stratifying clicks over the score axis buys almost nothing** (K3, ≤ 0.13 where it helps).

## What would be a new, separately pre-registered idea (NOT run)

The obvious repair is to estimate **K** from labels too: K_c is the class's share of all
pixels, estimable from uniform random point labels over whole images. That changes the
estimator, so it cannot rescue this run. ⚠️ Before any pre-registration, the cheap ceiling first:
an arm with clicks for q and the **exact** K. If that does not reach ~80% of dense on LoveDA
and UAVid, the follow-up is dead without being built.
