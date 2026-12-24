# Pre-registration: Stage 0 ceiling checks for a learned decision layer on SAM 3

**Written 6 Nov 2026, before `scripts/stage0_ceiling.py` has read any real cache.** The commit hash is the timestamp.
CPU only, recorded caches, nothing is trained on a GPU. The CPU self-test passes (`stage0_ceiling.py selftest`):
- box filter and features match brute force;
- IRLS recovers known coefficients;
- the histogram AUC equals the exact AUC;
- the histogram path reproduces a brute-force per-pixel A on fake caches, including a sink dataset;
- a presence-linked synthetic world passes every bar, and a null world (the top score carries everything) gives
  |ΔAUC| < 0.01 and < 0.5 mIoU of room;
- the concept test finds a concept-carried curve and gives no false signal when curves are per cell.

## 1. Why

The proposal on the table is a **decision-and-context head** on frozen SAM 3. Stage 1 is a learned per-pixel decision
layer (keep the winning class, or abstain to the catch-all), trained on other datasets, possibly conditioned on the
class name. It would replace the presence gate and the single τ. The repo's rule is "compute the peeking-oracle ceiling
before building anything", and idea 1 failed because that rule was skipped. Two facts already recorded bear on it:
- **Decision-side changes work, evidence-side ones do not** (levers 1–2 ✅, levers 3–5 ⛔). A keep/abstain layer is a
  decision-side change, so it is not closed by that result.
- **Score signals were at chance for *detecting recoverable discarded pixels* on LoveDA**: nine signals, AUC
  0.43–0.62 (Week 3, `docs/PROJECT_HISTORY.md`). On OpenEarthMap `conf2` reached 0.913, and recovery still failed.
  That question differs from this one (single signals, pooled over classes, discarded pixels only), but it is the
  prior evidence against.
- Idea 1's post-hoc diagnosis: dataset × class identity explains ~75% of curve variance, backbone ~2%. Whether the
  **class** part transfers across datasets was never tested on its own.

Stage 0 asks, for the price of one CPU run, whether a Stage 1 layer has anything to learn.

## 2. S1: does the class concept carry the precision curve across datasets?

- **Data:** the 49 amortcal cells (`~/outputs/amortcal/cells`, built and gated V0/VA/VB on 6 Nov). Class names come from
  `results/fair/<dataset>_<method>.json`.
- **Curve:** a class's isotonic local-precision curve on 20 coarse score bins (as amortcal), from all of the cell's
  tiles.
- **Concept map, fixed now:**
  - building ← building, buildings;
  - road ← road, impervious_surface;
  - tree ← tree, trees;
  - car ← car, cars;
  - grass ← grass, low_vegetation;
  - water ← water.

  The two ISPRS renamings are SegEarth-OV3's own vocabulary. Unmapped: LoveDA barren/forest/agricultural, UAVid
  vegetation/human, and the other DLRSD classes.
- **Extended map** (descriptive only): forest → tree, vegetation → grass, pavement → road, sea → water,
  barren/bare soil → barren.
- **Prediction for a target class:** the mean of the **same method's** same-concept curves on the other datasets.
  **Pooled baseline:** the mean of all that method's curves on the other datasets.
  - Primary: Potsdam↔Vaihingen pairs are excluded (same sensor family, same vocabulary).
  - Error = `curve_err` (amortcal), weighted by the target's pixel counts.
- **Permutation control:** each cell's concept labels are shuffled among its own classes, 200 times (seed 0), and the
  ratio is recomputed.

## 3. S2, C1, C2, Z: is there room above the per-class threshold?

- **Data:** the five SegEarth-OV3 `--cache-full` caches of the fair records: LoveDA, Potsdam, Vaihingen, UAVid
  (eval caches) and DLRSD. All on the recorded grid, all tiles, the three recorded draws.
- **Pixels:** labelled pixels whose argmax is a real class. Target: the winner is correct (pred = gt).
- **Features (label-free), 9:**
  - top score s1, second score s2, margin s1 − s2;
  - entropy of the score vector, normalised by log #classes;
  - presence of the winning class (max over views);
  - the highest real-class presence in the tile;
  - over the 9×9 neighbourhood on the evaluation grid: the mean s1, the share of pixels with the same argmax, and the
    mean margin.

  Constants: log #classes and the published τ. No class identity is used.
- **Probe:** logistic regression on the linear terms, all squares and pairwise products, plus the constants (56
  columns). Ridge λ = 1 on standardised columns, Newton/IRLS.
  - Training data: 300,000 pixels per dataset, spread evenly over its tiles, seeded.
  - Each training dataset carries equal weight.
  - Probes:
    - **lodo** is trained on the other four datasets;
    - **in** is trained on the held-out dataset itself (peeking: the ceiling);
    - **P** is lodo on the six per-pixel features only (descriptive).
- **Arms**, land-cover mIoU per draw, then the mean of the three draws:
  - **A**: the published τ on s1 (gate VA against the record).
  - **B**: lever 1, as recorded.
  - **O_s1**: per-class τ on s1 fitted on the evaluation tiles themselves (`tau_cv.fit`, 3 rounds, objective real).
    This is the peeking oracle of lever 1.
  - **O_in / O_lodo**: the same fit, with p̂ in place of s1 as the score that is thresholded.
  - **Z_lodo**: zero target labels. Per class, τ from the threshold law with the identity curve on p̂ (amortcal's N0
    rule; correct if p̂ is calibrated). **Z_s1** is the same rule on s1 (descriptive).
  - **W**: perfect abstention (every wrongly won pixel goes to the catch-all, every correct one is kept).
    Descriptive, the absolute ceiling of any keep/abstain layer.
- **AUC:** within class, over winning pixels, correct vs wrong, on all tiles of the held-out dataset, 1000 bins. A class
  enters with at least 1000 correct and 1000 wrong pixels. ΔAUC = the unweighted class mean of (AUC_lodo − AUC_s1).

## 4. Gates (a failed gate stops; nothing is reported from it)

| gate | condition |
|---|---|
| SELF | `stage0_ceiling.py selftest` passes |
| CHECK | `stage0_ceiling.py check`: every record, cache and draw resolves; 49 cells present |
| V0 | each draw reproduces the record's calibration and evaluation digests |
| G-pres | every tile has a finite presence for every class |
| G-hist | our argmax equals `tile_hist`'s on every tile |
| VA | A from our histograms reproduces the recorded `A_land` of every draw within 0.02 |

## 5. Predictions

| | prediction | bar |
|---|---|---|
| ⭐ **S1** | the class concept carries the curve across sensors | median concept-curve error ≤ 0.10, AND ≤ 0.75 × the pooled error, AND the observed ratio below the 5th percentile of the 200 shuffles |
| ⭐ **C1** | there is room above the peeking per-class threshold | O_in − O_s1 ≥ +1.0 on ≥ 3 of 5 |
| C2 | the room transfers across datasets | O_lodo − O_s1 ≥ +1.0 on ≥ 3 of 5 |
| S2 | the features separate right from wrong beyond s1 | ΔAUC ≥ +0.03 on ≥ 3 of 5 |
| Z | zero target labels beat the published τ | Z_lodo − A > 0 on ≥ 4 of 5, AND median ≥ 0.5 × median(B − A) |

A dataset stopped by a gate counts as not meeting a bar.

**Reported beside these, descriptive only:**
- the with-Potsdam↔Vaihingen run, the extended map, SegEarth-OV3 alone, and per concept;
- thresholds from the transferred concept curve (gain over A);
- probe P, Z_s1 and W;
- the per-class AUC table;
- full mIoU for every arm.

**My expectation, stated so it can be wrong:**
- S1 fails: the curve is dataset-specific more than class-specific (idea 1's diagnosis).
- S2 passes narrowly (+0.02 to +0.05).
- C1 is a coin flip; C2 fails; Z fails.

## 6. Branches (fixed now)

| outcome | what follows |
|---|---|
| C1 ⛔ | A decision layer on SAM 3's score maps has no room even with peeking thresholds. **Stage 1 on score maps is CLOSED.** A revival needs image features and its own pre-registered ceiling. Stage 2 (the cross-tile context adapter) is judged by the cross-tile attention run (K2) alone. |
| C1 ✅, C2 ⛔ | The room exists in-domain but does not transfer. Stage 1 would be **few-label**; before it is built it must beat lever 1 at equal labels under its own pre-registration. No zero-label claim. |
| C1 ✅, C2 ✅ | Next, the Stage 1 pre-registration: a small trained layer on the score maps, leave one dataset out, an unseen-class hold-out, the label curve, a cost row. |
| S1 ✅ / ⛔ | The class-name embedding goes into Stage 1 / Stage 1 cannot rely on the class name for calibration. |
| Z ✅ | A zero-label candidate. It gets its own pre-registration with the logit-adjustment (Menon) and additive-bias comparison before any claim. Label-free calibration is not reopened by this run alone. |
| Z ⛔ | Label-free calibration stays closed, now also for per-pixel probes. |

No feature, probe, λ, sample size, map, bar or gate is changed after the run; a failed prediction is reported as
failed.

## 7. Limits stated now

- The probe is a quadratic logistic model on hand-made features. A pass shows room; a fail bounds what this feature
  set reaches. It does not bound a model that sees the image (hence the C1 ⛔ branch).
- Pixels labelled 0 (no-data) are outside every histogram, as in every recorded number.
- `spres` is cached per class (max over synonym queries), so multi-prompt classes are approximate (as lever 4).

## 8. Run (workstation, CPU; ~1–2 h)

Only after `~/logs/xtile.log` ends `ALL_DONE`; never `git pull` while a runner is running.

```bash
cd ~/FreeTraining-OVSS && git pull && mkdir -p ~/logs
python scripts/stage0_ceiling.py selftest | tail -n 1        # must print STAGE0-SELFTEST PASS
python scripts/stage0_ceiling.py check | tail -n 1           # must print STAGE0-CHECK PASS
nohup bash scripts/run_stage0.sh > ~/logs/stage0.log 2>&1 &
sleep 3; tail -F ~/logs/stage0.log
```
