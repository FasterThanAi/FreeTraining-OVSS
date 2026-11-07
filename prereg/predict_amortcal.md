# Pre-registration: learned zero-target-label calibration across datasets (idea 1)

**Written 6 Nov 2026, before `scripts/amortcal.py` has read any real cache.** The commit hash is the timestamp.

## 1. Why, from our own measurements

- The IoU-optimal per-class threshold is where the **local** precision at the threshold equals IoU/(1+IoU)
  (`THRESHOLD_LAW_RESULTS.md`). Given a monotone local-precision curve q_c(b) and the class's pixel count K_c, the
  threshold follows without a sweep, on 54 of 54 classes. K_c ≈ N_c(0), the pixels the class wins, costs only
  0.01–0.33 mIoU on SAM 3.
- So label-free calibration needs **one curve per class**, accurate to about ±0.05 (±0.05 costs ≤ 0.08 mIoU,
  ±0.10 costs ≤ 0.31).
- Every label-free estimator tried so far was **hand-made and unsupervised**: the raw score, cross-head agreement
  (×2), a two-component mixture. The best reached 0.111 curve error. 0 of 7 caches passed.
- Labelled calibration (lever 1, 200 tiles) is the reference: it gains on every recorded cell.

**The untried step.** Learn the map from a class's **unlabelled score statistics** to its local-precision curve,
**with labels from other datasets**, and apply it to a held-out dataset with **zero target labels**. The literature
search of 6 Nov found accuracy prediction from unlabelled data (ATC, Garg et al. ICLR 2022; "Learning to Evaluate",
arXiv 2605.23595) and a patent that meta-learns a single anomaly threshold. It found no method that learns per-class
operating points or precision curves across datasets for open-vocabulary segmentation. ⚠️ Two papers are unread
(UGDMoE, Remote Sensing 2026: "annotation-free … logit calibration"; TMPA, CVPR 2026, whose public abstract describes
test-time prompt optimisation by entropy minimisation). No novelty is claimed until both are read in full.

## 2. Data (all recorded, nothing new is run on a GPU)

- **Cells.** Every `results/fair/<dataset>_<method>.json` record whose evaluation cache (and, for Vaihingen/UAVid,
  calibration cache) loads through `label_value.load_hists` (alt root `~/outputs/resolve_hist`).
  - Datasets: LoveDA, Potsdam, Vaihingen, UAVid, DLRSD.
  - Up to 14 methods per dataset: the CLIP lineage incl. `-pub`, SegEarth-OV, ConInfer (batch 8), SegEarth-OV3,
    ProC-SAM3.
  - A cell whose cache is absent is dropped and listed; nothing else is dropped.
- **Draws.** The three recorded fair-eval draws (seeds 0–2). Their evaluation tiles are reproduced by digest
  (gate V0), so the comparison rows A (published τ) and B (lever 1 fitted on that draw's 200 labelled tiles) are the
  **recorded** `A_land` / `B_land`.
- **Per cell and class c (real classes only)**, from the 200-bin histograms H[gt, pred, bin]:
  - n_c(b) = Σ_gt H[gt, c, b]: the pixels c wins at score bin b. This needs **no label**.
  - q_c(j) = H[c, c, j] / n_c(j) on 20 coarse bins (10 fine bins each). This is the **target**, label-derived.
  - ⚠️ H covers labelled pixels only, so n_c excludes no-data pixels (LoveDA ~2.6%). A deployment would include
    them. Stated as a limitation, not corrected.

## 3. The method (fixed now)

**Features of class c in a cell** (label-free, standardised by the training cells' mean and sd):
1. the shape of c's winning-score distribution: n_c over the 20 coarse bins, normalised to sum 1;
2. log10 of c's share of all pixels won; the share of c's pixels below the published τ;
3. the shape of the top-score distribution over all pixels (20 bins);
4. log of the number of classes, and the published τ.

No class name and no method identity is used.

**Model (primary): k-nearest neighbours, k = 10.**
- Each training class-curve is first made monotone by weighted isotonic regression (PAV, weights n_c(j)), with
  empty bins filled by the nearest fitted value.
- The predicted curve is the unweighted mean of the k nearest training curves (Euclidean distance on the
  standardised features). It is monotone by construction.

**Secondary model:** ridge regression of the 20 curve values on the features, λ = 1, then PAV.

**Threshold from a curve** (`THRESHOLD_LAW_RESULTS.md` §11):
- q̂ is taken per fine bin as its coarse bin's value.
- N(t) = Σ_{b ≥ t} n_c(b); TP̂(t) = Σ_{b ≥ t} q̂(b) n_c(b); K̂ = N(0).
- τ̂_c = argmax over the 201-point grid of TP̂ / (N + K̂ − TP̂); the first maximum is taken.
- The catch-all keeps the published τ.

**Score:** land-cover mIoU of τ̂ on the draw's evaluation tiles, with the same rule as `label_value.land`.

**Protocol: leave one dataset out (LODO).**
- Training uses every cell of the other four datasets, all their tiles, with labels.
- The test uses the held-out dataset's cells, features from each draw's evaluation tiles, and no labels.
- Every method of the held-out dataset is held out together, so no image is on both sides.

**Two label-free nulls, through the same threshold rule:**
- **N0 identity:** q(b) = the bin's score. This null won on 5 of 7 caches before.
- **N1 pooled:** the mean of all training curves, ignoring features.

## 4. Gates (a failed gate stops; nothing is reported from that cell)

| gate | condition |
|---|---|
| V0 | each draw reproduces the record's calibration and evaluation digests |
| VA | land(H_ev, published τ) reproduces the recorded `A_land` of every draw within 0.02 |
| VB | ground truth identical across the methods of one dataset (as `label_value` V2) |
| SELF | `amortcal.py selftest` passes: on synthetic cells with a known feature→curve map, kNN recovers held-out curves and the threshold rule returns the swept optimum when given the true curve and true K |

## 5. Predictions

Curve error = Σ_j n_c(j) |q̂_c(j) − q_c^iso(j)| / Σ_j n_c(j), against the target's own isotonic curve. It is averaged
over classes, cells and draws of the held-out dataset.

| | prediction | bar |
|---|---|---|
| ⭐ **P1** | the learned curve is accurate enough for the threshold law | curve error ≤ 0.05 on ≥ 3 of 5 held-out datasets |
| ⭐ **P2** | zero-target-label thresholds beat the published τ | land-cover gain over A > 0 on ≥ 2/3 of all cells, AND the median gain ≥ 0.5 × the median labelled gain (B − A) |
| P3 | learning beats both nulls | kNN curve error < N0's and < N1's on ≥ 4 of 5 held-out datasets |
| P4 | it crosses backbones | trained only on CLIP-lineage cells of the other datasets (vanilla … NACLIP, `-pub` variants, SegEarth-OV; ConInfer excluded, it adds DINOv3); gain over A > 0 on ≥ 4 of the 7 SAM 3-family cells (SegEarth-OV3 × 5, ProC-SAM3 × 2) |
| P5 | it rarely does harm | cells with gain over A < −1.0: ≤ 10% |

Ridge, and the oracle-curve row (the target's true isotonic curve with K̂ = N(0)), are reported beside kNN.
They are **descriptive**: neither replaces kNN after the fact. The oracle row prices the K̂ approximation.

**My expectation, stated so it can be wrong:**
- P1 fails (curve error 0.06–0.10). Appearance shift moves class-conditional score distributions 1.8–6.3× the
  noise floor across regions (`LABEL_SHIFT_RESULTS.md`).
- P2 is a coin flip; P3 holds; P4 fails.

## 6. Branches (fixed now)

| outcome | what follows |
|---|---|
| P1 ⛔ and P2 ⛔ | Zero-target-label learned calibration is **CLOSED** with a measured bound: needed ±0.05, learned value reported. No second model, feature set or k is tried. |
| P2 ✅ | A zero-target-label method. Next pre-registration: class-name text embeddings, a class-name hold-out (unseen vocabulary), the label-budget curve beside it (0/5/25/200), and a cost row. Then read UGDMoE and TMPA before any novelty sentence. |
| P2 ⛔, P1 ✅ | The curve is right but the K̂ approximation or the coarse bins lose it; reported, with the oracle-curve row as the diagnosis. |
| P4 ⛔ | The method is reported as within-backbone only. |

No setting, feature, k, λ, bin count, gate or bar is changed after the run; a failed prediction is reported as failed.

## 7. Run (workstation, CPU only; ~1 h, mostly cache loading)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/amortcal.py selftest | tail -n 1                     # must print AMORTCAL-SELFTEST PASS
nohup bash scripts/run_amortcal.sh > ~/logs/amortcal.log 2>&1 &
sleep 3; tail -F ~/logs/amortcal.log
```

## 8. Amendment A1 (6 Nov, after scoring; prior art only)

**Added after the run (`5f4ce36`).** Literature only: no setting, feature, k, λ, gate, bar, verdict or branch changes,
and §1–§7 stand as written before the run. It discharges the warning in §1 that two papers were unread.

Both were read in full: TMPA with its supplement, UGDMoE from the MDPI PDF (text and tables; figures not viewed).

| | TMPA (Yang et al., CVPR 2026) | UGDMoE (Qu et al., Remote Sens. 18:1349, doi 10.3390/rs18091349) |
|---|---|---|
| learns per-class thresholds or precision curves | no | no |
| learns anything across datasets | no; `α` is fitted per image (3 Adam steps, entropy minimisation) | a decoder, supervised on one source (DLRSD or iSAID) |
| unseen dataset, no target labels | yes, because nothing is trained | yes, evaluated with no fine-tuning |

**Corrections to §1.**
- TMPA's description in §1 is confirmed: test-time prompt optimisation by entropy minimisation.
- UGDMoE's "annotation-free … logit calibration" overstated it. "Annotation-free" describes only the alignment-risk
  cue `U0`; the model is fully supervised on the source (its Sec. 3.7).
- PELC is per-pixel, not per-class: by default `a(x)` and `b(x)` are scalars shared across channels. By our reading it
  cannot change the argmax of `S(x)`, unlike a per-class scale. This is an inference from its Eqs. 17–19, not a
  statement in the paper.

**Consequence.** Neither paper is prior art for §3. This covers these two papers only, not the literature. No novelty
sentence follows, because the method is closed by §6's branch (P1 ⛔, P2 ⛔).

**Separate observation for the audit paper.** TMPA states it works "without relying on labeled data", yet its released
code sets per-dataset values that neither the paper nor the supplement reports:
- `prob_thd`: 9 distinct values, 0.00–0.42 (`model/dataset_config.py`);
- learning rate: 1e-5 to 2e-2, with 2e-2 on Vaihingen, its largest gain, +14.3 (`TMPA.sh`);
- `cls_token_lambda`, `logit_scale`, `logit_weight`.

LoveDA uses τ 0.1 there against the recorded SegEarth-OV's 0.3, whose lever 1 alone is +4.41, so TMPA's +2.8 may mix a
threshold change with its method (untested). Code read, not run; whether these exact values produced the published
numbers is unknown. ⛔ Word it as "selection is not reported", never "tuned on labels".
