# Pre-registration: label-shift threshold transfer (Idea 1)

**Written 6 Oct 2026, BEFORE `scripts/label_shift_transfer.py` has read any real cache.** `git log` is the timestamp. This file is not edited afterwards; the outcome is appended below a rule.

## The question

Per-class τ must today be fitted on labelled tiles from the place it is used: copied thresholds lose (LoveDA rural→urban −1.11, urban→rural −0.40, train→val −0.12). Can a labelled SOURCE plus UNLABELLED target predictions recover the target thresholds?

Under label shift, `P(pred, bin | class)` is shared between source and target, so the target histogram is `π_t(g)·P_s(p, b | g)`. The target class priors `π_t` are estimated without labels by MLLS-EM (Saerens 2002) or BBSE (Lipton 2018), and τ is refit on the reconstructed histogram with the project's usual `fit`.

## Protocol, fixed now

- One command: `scripts/run_label_shift.sh`, default `--calib 200` (UAVid 25, the size its own learning curve supports), `--repeats 5`, `--seed 0`, `--objective real`, each dataset's published τ.
- Pairs, run where the cache exists:
  1. SAM 3 LoveDA rural → urban
  2. SAM 3 LoveDA urban → rural
  3. SAM 3 LoveDA train → val
  4. SAM 3 UAVid train → val (augmented frames excluded)
  5. SAM 3 Potsdam → Vaihingen
  6. SAM 3 Vaihingen → Potsdam
  7. SegEarth-OV (CLIP) LoveDA rural ↔ urban, two directions
  8. ConInfer (CLIP + DINOv3) LoveDA rural ↔ urban, two directions
- Arms (`label_shift_transfer.py` docstring): **A** published τ · **S** copied source τ · **R\*** true target priors (oracle ceiling) · **Rm** MLLS priors (the method, label-free on the target) · **Rb** BBSE priors · **M** 200 labelled target tiles · **O** peeking oracle.
- Metric: Δ land cover (catch-all-excluded mIoU) against A on the same held-out target tiles. Full mIoU reported beside it.
- Diagnostic: TV between the reconstructed and the true target histogram under true priors (TV\*), against a no-shift floor (the same reconstruction from held-in target tiles). Synthetic check: pure label shift gives TV\* ≈ floor; appearance shift gives ≥ 3× floor (`scripts/test_label_shift_transfer.py`).

"Within-domain pairs" = pairs 1–4 and 7–8 (same sensor). "Sensor pairs" = 5–6.

## Predictions

| | prediction |
|---|---|
| **L1** ⭐ *ceiling* | On ≥ half of the within-domain pairs, R\* closes **≥ 50%** of the S → M gap (where that gap is ≥ 0.25) |
| **L2** ⭐ *method* | On ≥ half of the within-domain pairs, **Rm − S ≥ +0.5** land cover and Rm is within 0.5 of R\* |
| L3 | MLLS prior L1 error < source-prior L1 error on **every** pair |
| L4 | Sensor pairs: TV\* ≥ 3× floor, and Rm − S < +0.5 (appearance shift; label shift is the wrong model) |
| L5 | Across all pairs, TV\* / floor is negatively rank-correlated with the share of the S → M gap that R\* closes |
| L6 | LoveDA rural ↔ urban has TV\* ≥ 2× floor (`forest` recall 9.9 vs 68.9 is an appearance difference, not a mix difference), so these are the weakest within-domain pairs |

Point expectation: works on train→val pairs (small appearance change), partial on rural↔urban, fails across sensors.

## Branches, decided now

| outcome | reading |
|---|---|
| R\* fails broadly (L1 ⛔) | label shift is not the shift that breaks thresholds in RS. Report the boundary with TV\* as the measured reason. The idea is closed; no second reweighting scheme |
| R\* works, Rm does not (L1 ✅, L2 ⛔) | the model is right and the prior estimate is the bottleneck. Report it; the follow-up is the estimator, not the model |
| **L1 and L2 hold** | ⭐ a label-free threshold transfer for open-vocabulary RS segmentation. Next: end-to-end `eval.py` verification on one pair, and a literature check before any novelty claim |
| works only on train→val | the method covers sampling shift, not regional shift. Stated as such |

⛔ **Not allowed after seeing a result:** changing τ, `--calib`, the repeats, the seed, the objective, the bin pooling of TV, dropping a pair, or adding a pair chosen after the fact. Any extra pair is reported separately as unregistered.

## Known limits, stated now

- The target marginal uses valid-mask pixels (`gt > 0`): the no-data mask, not the class labels.
- Prior estimation is transductive (on the evaluation tiles' predictions), as it would be in deployment.
- S uses all labelled source tiles while M uses 200 target tiles; source arms are therefore not data-starved.

---

## Outcome — 6 Oct 2026 (10 pairs, 4 datasets, 3 pipelines)

| pair | A | S copy | R\* true priors | Rm MLLS | M 200 labels | TV\* / floor |
|---|---|---|---|---|---|---|
| SAM 3 LoveDA rural→urban | 53.06 | −1.02 | −0.69 | −2.08 | +0.67 | 3.5× |
| SAM 3 LoveDA urban→rural | 41.03 | +1.09 | +0.03 | −23.81 | +2.84 | 2.1× |
| SAM 3 LoveDA train→val | 47.75 | −0.65 | +1.10 | −5.60 | +0.90 | 1.8× |
| SAM 3 UAVid train→val | 57.33 | +1.03 | +1.04 | +1.05 | +0.91 | **0.8×** |
| SAM 3 Potsdam→Vaihingen | 75.28 | +0.94 | +1.44 | −11.36 | +2.26 | 6.3× |
| SAM 3 Vaihingen→Potsdam | 66.08 | −1.00 | −5.73 | −17.98 | +0.90 | 4.2× |
| SegEarth-OV LoveDA rural→urban | 41.40 | +4.67 | +4.91 | −2.52 | +5.53 | 4.8× |
| SegEarth-OV LoveDA urban→rural | 34.57 | +4.34 | +3.80 | +3.62 | +4.76 | 6.1× |
| ConInfer LoveDA rural→urban | 46.38 | −0.33 | +1.46 | −4.01 | +2.56 | 5.0× |
| ConInfer LoveDA urban→rural | 33.32 | +1.14 | +0.18 | −0.53 | +2.44 | 5.1× |

| | prediction | measured | |
|---|---|---|---|
| **L1** | R\* closes ≥ 50% of S→M on ≥ half the within-domain pairs | **2 of 7** scorable (train→val 113%, ConInfer r→u 62%); UAVid unscorable (S ≈ M) | ⛔ |
| **L2** | Rm − S ≥ +0.5 on ≥ half | **0 of 8**; Rm is catastrophic on several (−23.81, −17.98) | ⛔ |
| L3 | MLLS prior error < source prior error on every pair | worse on 7 of 10 | ⛔ |
| L4 | sensor pairs TV\* ≥ 3× floor and Rm − S < +0.5 | 6.3× / 4.2×, Rm far below S | ✅ |
| L5 | TV\*/floor negatively rank-correlated with R\*'s share | ρ = −0.18 over 9 pairs | ⛔ (sign right, not established) |
| L6 | LoveDA rural↔urban TV\* ≥ 2× floor | 2.1–6.1× on all six | ✅ |

**Branch fired: R\* fails broadly → label shift is not the shift that breaks thresholds in remote sensing. The idea is closed; no second reweighting scheme.**

⭐ **What it establishes instead:** in 9 of 10 pairs, including same-sensor train→val, the class-conditional score distribution itself moves (TV\* 1.8–6.3× its no-shift floor). Only UAVid train→val (0.8×) behaves as label shift, and there plain copying already works (+1.03). The MLLS estimator makes the prior *worse* under that conditional shift, because the mixture components it assumes are wrong. **Threshold miscalibration across RS regions is appearance shift, not class-mix shift**, measured on four datasets and three pipelines.
