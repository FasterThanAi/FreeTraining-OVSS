# Pre-registration — is the CURVE the blocker, or the condition?

**Committed 23 Sep 2026, before `--mode iso` is run on any cache.** Implemented and
self-tested on synthetic data only; no real cache has been read with it.

## Where this comes from

`THRESHOLD_LAW_RESULTS.md` established, on 49 interior classes over 7 caches:

- ✅ **T1** the condition `q(t) = IoU/(1+IoU)` describes the fitted thresholds on 6 of 7 caches
- ✅ **T5** *aggregate* precision misses the target by **4–30×** what *local* precision does
- ✅ **T6** it holds on a CLIP backbone as well as SAM 3
- ⛔ **T3** using it to **locate** the threshold fails, and the post-hoc fix fails equally often
  on **different** datasets: first-crossing fails Potsdam and LoveDA, last-crossing fails DLRSD
  and OpenEarthMap

⛔ **T3 is the whole blocker.** A condition that is true *at* the optimum but cannot *find* it is
a description, not a method.

## The diagnosis, and why it is testable rather than a story

`solve()` reads where `q(t)` crosses the target. That is well defined only if `q` is **monotone**
in t. Measured per-bin precision is not: it is noisy where a class holds few pixels, so there are
several crossings and the two scan directions pick different ones.

⭐ **Isotonic regression** — pool-adjacent-violators, weighted by pixel count — returns the
closest **non-decreasing** curve. With a monotone `q` the crossing is unique and the scan
direction stops mattering. It is also, exactly, the classical per-class **calibration** method
(Zadrozny & Elkan, 2002), which is the framing this whole line points at: *calibrate each class's
score, and one rule sets every threshold.*

## ⭐ What the failure analysis already says, and what it predicts

Across the 49 interior classes:

| | n | mean \|q − q\*\| | fail rate |
|---|---|---|---|
| **IoU ≥ 0.35** | 37 | **0.0317** | ⭐ **3%** *(1 class)* |
| ⛔ **IoU < 0.35** | 12 | **0.1206** | ⛔ **50%** |

And the error is **systematically positive**: `q > q*` in **43 of 49** classes, mean **+0.0485**.

Two mechanisms are proposed, and each gets a prediction:

1. **The positive bias is DISCRETISATION.** The discrete argmax bin satisfies
   `IoU(t*) ≥ IoU(t*+1)`, which forces `q(t*) ≥ q*`. The continuous crossing lies *between* bins,
   so the measured value always sits just past it. If so, finer bins shrink it.
2. ⭐ **The large failures are FLAT PEAKS.** A low-IoU class has little to gain from any
   threshold, so its IoU curve is flat, the argmax bin is chosen by noise, and it can sit far
   from the crossing. **If so, the failures are benign** — every threshold on the plateau scores
   the same, so being wrong about which one costs nothing.

## Predictions

| | prediction | falsified by |
|---|---|---|
| ⭐ **I1** | **isotonic clears T3's bar on ALL SEVEN caches** — solve cost < 0.5 mIoU everywhere, including the two that fail under each raw scan | any cache ≥ 0.5 mIoU |
| **I2** | isotonic beats **both** raw scans on at least **5 of 7** caches | 4 or fewer |
| ⭐ **I3** | **the equality fails where it does not matter** — classes with \|q − q\*\| > 0.10 have a peak plateau at least **3×** wider than the rest, and cost < **0.02 IoU** to solve | plateau ratio < 3×, or cost ≥ 0.02 |
| **I4** | the **+0.0485** signed bias is discretisation — at `--nbins 1000` it falls by at least **40%** | falls by less |
| **I5** | isotonic does not make T1 worse: mean \|q − q\*\| against the isotonic curve is no larger than against the windowed one on ≥ 5 of 7 | worse on 3 or more |

## What each outcome means, decided in advance

- ⭐ **I1 and I3 hold** → the condition both describes *and* locates the threshold once the curve
  is estimated sensibly, and its residual failures are harmless. **That makes the per-class
  threshold a DERIVED quantity**, and the remaining question becomes a clean one: can `q(t)` be
  estimated **without labels**? That gets its own pre-registration and its own gate.
- ⚠️ **I1 fails but I3 holds** → the condition cannot be used to set thresholds, but its failures
  are confined to classes where thresholds do not matter. Reported as a **descriptive** result:
  it explains the fitted thresholds and the twelve failed label-free attempts, and is not a
  method. That is still a paper section and it is an honest one.
- ⛔ **I1 and I3 both fail** → **the programme closes.** The condition is true at the optimum,
  cannot find it, and its failures are not benign. Report T1/T5/T6 as measurements and stop.
  **This branch is an acceptable outcome and must not be softened afterwards.**
- ⛔ **I5 fails** → isotonic is distorting the quantity rather than denoising it; treat I1's
  result as suspect and check the fit before reading anything else.

## ⛔ What this still does NOT establish

**Isotonic regression is fitted with labels**, like every number in this line of work. This asks
whether the **curve estimate** is the blocker, not whether the method can run unsupervised. ⛔ **No
claim about a label-free method follows from this run either.** The label-free step — estimating
`q(t)` from the score distribution alone, by mixture modelling — is a separate experiment that is
not written unless I1 holds.

⚠️ **And a standing risk worth naming:** this is now the second fix applied to a failed T3. The
first (last-crossing) failed as often as what it replaced. If isotonic also fails, that is **two**
patches to one prediction, and the honest reading is the I1-fails branch above, not a third
attempt.

## Protocol, fixed now

- `scripts/threshold_law.py`, which now reports all three solvers side by side on every class
- the same seven caches, CPU only, no new inference
- `--nbins 1000` as a second pass for I4 only
- isotonic is weighted by pixel count per bin and fitted on **per-bin** precision, not on the
  windowed estimate — the window is the thing it replaces
