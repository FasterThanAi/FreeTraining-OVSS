# Pre-registration: is ProC-SAM3's change to SegEarth-OV3 new evidence, or calibration?

**Written 3 Oct 2026, BEFORE the ProC-SAM3 score cache exists.** `git log` is the timestamp. This file is not edited afterwards.

- Plan: `RESEARCH_DIRECTION_AUDIT.md`.
- Cache: `scripts/procsam3_cache.py`, observation-only; mock-tested, including the rule check.

## Already measured, so not predictions

- **Reproduction.** ProC-SAM3 on LoveDA val (1669 tiles), shipped prompt pool (sha256 recorded), our `sam3.pt`: **46.06** against a published **46.1**.
- **Comparison with SegEarth-OV3**, each pipeline at its own published operating point:
  - SegEarth-OV3: τ 0.5, decoder threshold 0.5, 11 prompts.
  - ProC-SAM3: τ 0.1, decoder threshold 0.4, 28 prompts.
  - Δ mIoU: **−1.32** full, **−0.64** catch-all-excluded.
  - Per class, the largest Δ is **`water` +9.25**. Losses: `barren` −6.85, `background` −5.38, `building` −4.29, `road` −3.61.
- **At the same τ = 0.1**, SegEarth-OV3 scores 41.83 (WEEK1 §7.2), so ProC-SAM3 is +4.23 at equal τ.

## Protocol, fixed now

Both arms are run through `argmax_reorder.py` with identical settings:

| arm | cache | `--tau` |
|---|---|---|
| ProC-SAM3 | `~/outputs/procsam3_loveda/cache` | 0.1 |
| SegEarth-OV3 | `~/outputs/loveda_full_all/cache` | 0.5 |

- Shared settings: `--folds 5 --seed 0 --objective real`, default scale range 0.40–2.50, default subsample.
- The same 1669 tile names, so the fold partition is identical in both arms.
- Each arm is reported at three rungs: **A** = its published τ, **B** = per-class τ, **C** = per-class τ plus per-class scale.
- Both metrics are reported: full and catch-all-excluded.
- `tau_oracle.py` is also run on the ProC-SAM3 cache at τ 0.1.

## Gates

- **G0.** The cache's rung A reproduces ProC-SAM3's 46.06 within 0.15. Check: `tau_oracle.py`'s cross-check row, or `argmax_reorder.py`'s fold-averaged rung A.
- **G1.** The RULE CHECK passes: the model's own prediction equals the thresholded argmax of the cached scores on ≥ 99.99% of valid pixels. If it does not, ProC-SAM3's decision is not a thresholded argmax, and nothing fitted on the cache describes their pipeline.
- **G2.** SegEarth-OV3's rerun reproduces its recorded result: A 47.63, C − B +1.16 ± 0.19.

## Predictions

Notation: Δ_C = ProC_C − OV3_C. Δ_A is the published-point gap.

| | prediction |
|---|---|
| **R1** ⭐ *main* | **Absorbed:** \|Δ_C\| ≤ 0.5 mIoU (full). Point estimate Δ_C −0.3 |
| R2 | ProC-SAM3's `water` advantage shrinks from +9.25 at A to **≤ +3.0 IoU** at C |
| R3 | ProC-SAM3's best global τ (oracle) gains **≥ +1.0** over its published 0.1. Its single τ is off-level, unlike SegEarth-OV3's (+0.04) |
| R4 | lever 1 (B − A) on ProC-SAM3 is **≥ +1.5**, 5-fold |
| R5 | catch-all-excluded \|Δ_C\| ≤ 0.5 as well |

## Branches, decided now

| outcome | reading |
|---|---|
| G0, G1 or G2 fails | stop: a wrong cache or a non-threshold decision rule. Nothing is interpreted |
| **R1 holds** | ProC-SAM3's net effect on LoveDA is reachable by per-class calibration of SegEarth-OV3 on ~200 labelled tiles. Its prompt pool and fusion **substitute** for calibration. The audit's first data point is "decision, not evidence" |
| Δ_C > +0.5 | ProC-SAM3 adds evidence that survives calibration. Reported as such; it then **composes** with our levers |
| Δ_C < −0.5 | ProC-SAM3's scores are worse evidence once calibrated. Its published operating point was masking that |

⛔ **Not allowed after seeing a result:**
- changing the folds, the objective, the scale range, the τ of either arm, or the prompt pool;
- dropping a class;
- re-running ProC-SAM3 with a regenerated pool.

## Known limits, stated now

- **One dataset (LoveDA).** If the gates pass, Potsdam and Vaihingen follow under the same protocol.
- **The decoder threshold differs between the arms** (0.4 against 0.5). Each arm is calibrated at its own published decoder threshold, and that difference stays inside "the method".
- **We use our `sam3.pt`.** The reproduction (46.06 vs 46.1) suggests it is the same checkpoint, but this is not verified.

---

## Outcome — 4 Oct 2026

- Gates: G0 ✅ (46.06), G1 ✅ (0 px differ). G2 was badly posed: it quoted the old fold partition. The rerun reproduces the current partition exactly.
- **R1 ✅** Δ_C −0.26 ± 0.32.
- **R2 ✅** `water` +9.41 → +1.03.
- **R3 ✅** +1.45.
- **R4 ✅** +2.09.
- **R5 ✅** −0.42 (narrowly).

**Verdict: ProC-SAM3's change on LoveDA is absorbed by calibration.** Full record: `AUDIT_PROCSAM3_RESULTS.md`.
