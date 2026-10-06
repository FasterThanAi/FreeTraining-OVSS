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
