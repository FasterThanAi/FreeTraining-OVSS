# Pre-registration: context + both levers on Vaihingen (train → val)

**Written 1 Oct 2026, BEFORE any Vaihingen context cache exists.** `git log` is the timestamp.

## Why this is a separate document, stated plainly

`prereg/predict_context_levers.md` **excluded** Vaihingen ("its lever 2 is null on tiles") and said
no dataset would be added after seeing the Potsdam result. Potsdam's result is now known (verified
65.79, +2.52 over tiles + levers). **This run is added at the user's request, after that result.**
So the *decision to run it* is post hoc. What this document fixes in advance is everything that
can still be fixed: the protocol, the predictions, and how each outcome is read.

## Protocol: identical to the recorded Vaihingen deployment, except the input

The recorded tile result (`VAIHINGEN_RESULTS.md` §10) fitted both levers on the **344 train tiles**
and applied them unchanged to the **398 val tiles** (`scale_transfer.py`):
**60.76 → 62.74 (lever 1, +1.98) → 63.02 (both, `eval.py`)**; lever 2 there was **+0.28** and failed
its permutation control (5.5% of shuffles matched it).

Here, the same with context windows (1024², real neighbourhood, labels *ignore* outside the tile):

1. `context_pad.py materialize --split train` → train windows (val windows already exist).
2. `measure_discard_rate.py --cache-full --cache-stride 2 --tau 0.1` on both splits.
3. `scale_transfer.py --src-cache <train> --dst-cache <val> --tau 0.1 --objective real
   --expect 63.54`, deploy config based on `cfg_vaihingen_ctx_c.py`.
4. `eval.py` on that config (398 val windows).

## Gates

- **G0.** The val context cache reproduces arm c: **63.54 ± 0.10** (`--expect` enforces it).
- **G1.** The train windows reassemble with zero disagreeing pixels under one box order.
- **G2.** `eval.py` reproduces `scale_transfer.py`'s rung-C prediction within 0.15.

## Predictions

| | prediction | point |
|---|---|---|
| ⭐ **V1** | context + both levers beats **tile** + both levers (63.02) by **≥ +1.0** on `eval.py` | +2.0 |
| **V2** | lever 1 adds **less** on context than on tiles: B − A **< +1.0** (tiles: +1.98) | +0.4 |
| **V3** | lever 2 stays small on Vaihingen: C − B **< +1.0**, and its permutation control is **not** passed (≥ 1% of shuffles match it) | +0.3 |
| **V4** | full and catch-all-excluded agree in sign for C(context) − C(tile) | |

Reasoning: on Potsdam lever 1 had nothing left to do once context was there (+0.09), and on
Vaihingen lever 1's gain came largely from `grass` pixels discarded by the threshold, which
context already recovers (`grass` +7.23). Lever 2 was null on Vaihingen tiles because `grass`'s
competitor (`tree`) is usually right; context does not change that structure.

## Branches, fixed now

| outcome | reading |
|---|---|
| **V1 holds** | Context + levers is the best Vaihingen configuration; report it beside context alone (63.58). |
| **V1 fails, C(context) ≈ context alone** | On Vaihingen the levers add nothing once context is there: **context alone is the method** for this dataset. |
| **C(context) < 63.58** | The train-fitted levers hurt on context: report it, deploy context alone. |

⛔ **Not allowed afterwards:** a different τ, search range, window, objective, or a within-val
5-fold to replace the train→val protocol if this one disappoints.

## Cost and disk

GPU: two caches (~398 + 344 windows, ~12 min) and one `eval.py` (~5 min). Disk: train windows
~1 GB; two stride-2 caches, the script estimates and refuses if short.
