# Pre-registration: is ConInfer's change to SegEarth-OV new evidence, or calibration?

**Written 4 Oct 2026, BEFORE any SegEarth-OV score cache exists and before SegEarth-OV has been run on our tiles.** `git log` is the timestamp. This file is not edited afterwards, except for the one `Gate value` line below, which is filled in from the SegEarth-OV paper in a separate commit before its cache is read.

Audit data point 3, and the first outside the SAM 3 family. Plan: `RESEARCH_DIRECTION_AUDIT.md`. Same absorption test as `prereg/predict_procsam3_absorption.md`.

## The pair

| | base | challenger |
|---|---|---|
| method | **SegEarth-OV** (CVPR 2025), upstream repo `likyoo/SegEarth-OV`, its configs unchanged | **ConInfer** (arXiv 2603.29271), its `configs_ConInfer` |
| backbone | CLIP ViT-B/16 + SimFeatUp, sliding window 224/112 | CLIP ViT-B/16 + DINOv3 ViT-L/16, GMM context fusion |
| what ConInfer claims | — | **+2.80 mIoU over SegEarth-OV** on average |

ConInfer's change is a **second feature source** (DINOv3) fused through a per-scene GMM. That is exactly the kind of change a per-class decision rule cannot reproduce: it re-ranks pixels by spatial context. So this is the first audit pair where I expect the gain to **survive**. If it does, the audit has shown it can tell the two cases apart.

### Already measured, so not predictions

ConInfer on our tiles, its published configs:

| | LoveDA (1669) | Potsdam (2016) |
|---|---|---|
| published τ | 0.8 | 0.1 |
| our mIoU | 36.99 *(published 39.33)* | 47.32 *(no published row known)* |
| lever 1, 5-fold | +2.51 ± 0.34 | +1.99 ± 0.17 |
| lever 2, 5-fold, `real`, 0.40–2.50 | −0.10 ± 0.14 | +1.77 ± 0.12 |

### Settings that differ inside each "method"

| | Potsdam | LoveDA |
|---|---|---|
| prompts | ⭐ **byte-identical** (`road,parking lot` / `building` / `low vegetation` / `tree` / `car` / `clutter,background`) | differ: SegEarth-OV `building,roof,house` / `water`; ConInfer `roof` / `river` |
| τ | 0.1 both | SegEarth-OV 0.3, ConInfer 0.8 |
| `bg_idx` | 5 both | 0 both |

⭐ **Potsdam is the clean pair**: same prompts, same τ, same catch-all. Only the inference differs. It is run first, and it carries the main prediction.

## Protocol, fixed now

1. SegEarth-OV cached with `scripts/coninfer_cache.py --cache-full` (now generic: it wraps whatever segmentor the config builds; observation-only, with a rule check and `_meta.json`), run from the upstream SegEarth-OV clone in the `coninfer` env.
2. Both arms through `argmax_reorder.py --folds 5 --seed 0 --objective real --json`, default scale range 0.40–2.50, each at its own published τ.
3. Compared with `audit_compare.py` (`--allow-renamed` only if G3 passes).
4. Both metrics reported. The catch-all-excluded metric carries the predictions, because on Potsdam full mIoU is levered by `clutter` (see the ProC-SAM3 arm).

## Gates

- **G0.** SegEarth-OV's `eval` mIoU on our tiles is within **1.0** of its published figure, and the cache's published-τ row equals that run within 0.15.
  - `Gate value` (filled from SegEarth-OV Table 1 before the cache is read): Potsdam ____ · LoveDA ____
  - If no published figure can be confirmed for a dataset, G0 is recorded as **unavailable** for it, not as passed.
- **G1.** Rule check: ≥ 99.99% of valid pixels agree.
- **G3.** The two caches hold the same tile names and identical `gt` on every tile.
- **G4.** ConInfer's existing caches are the ones the recorded lever results came from: its rung A per fold under this run equals the earlier `argmax_reorder` report.

## Predictions — Potsdam (main)

Notation: Δ_X = ConInfer − SegEarth-OV, paired, catch-all-excluded, at rung X.

| | prediction |
|---|---|
| **K0** | ConInfer leads at the published point: Δ_A ≥ **+1.0** |
| **K1** ⭐ *main* | **Not absorbed:** Δ_C ≥ **+0.5** and Δ_C ≥ **0.5 · Δ_A**. Point estimate: 70% of Δ_A survives |
| K2 | SegEarth-OV's lever 1 (B − A, full) is within **±1.0** of ConInfer's +1.99 |
| K3 | ConInfer's lead at C is **broad**: ≥ 3 of the 5 real classes have Δ > 0 at C |
| K4 | full-mIoU Δ_C has the same sign as land-cover Δ_C |

## Predictions — LoveDA (secondary; run only if disk allows after Potsdam)

| | prediction |
|---|---|
| L0 | Δ_A (catch-all-excluded) ≥ +1.0 |
| L1 | Δ_C ≥ +0.5 and ≥ 0.5 · Δ_A |

⚠️ LoveDA is confounded: the prompts and τ differ, and our ConInfer reproduction is **2.34 below** its published figure. A LoveDA result is reported, but it does not decide the audit.

## Branches, decided now

| outcome | reading |
|---|---|
| G0, G1 or G3 fails | stop; nothing interpreted |
| **K0 fails** (Δ_A < +1.0 on our tiles) | ConInfer shows no gain over SegEarth-OV on our Potsdam tiles to test. The absorption question is **moot** here; the published-point gap is reported as a reproduction finding, and LoveDA decides |
| **K1 holds** | ⭐ ConInfer's DINOv3 context is **evidence that survives calibration**. First "evidence" entry in the audit; the test discriminates. ConInfer **composes** with our levers |
| Δ_C within ±0.5 | absorbed, like ProC-SAM3. A second family where a published gain is reachable by ~200-tile calibration |
| 0.5 < Δ_C < 0.5 · Δ_A | partly absorbed; both numbers reported, no verdict |

⛔ **Not allowed after seeing a result:**
- changing τ, the folds, the seed, the objective, the scale range, either config or either prompt file;
- dropping a class;
- choosing which metric carries the verdict (it is catch-all-excluded, fixed here).

## Known limits, stated now

- ConInfer's own settings differ from SegEarth-OV's beyond the GMM: `feature_up=False`, `cls_token_lambda=0`, `attn_lambda=0.6`, no sliding window, `keep_ratio=False`. Each arm keeps its own; the comparison is **method against method**, not GMM alone.
- Our ConInfer runs use torch 2.4.1 instead of their pinned 2.7.1 (`CONINFER_RESULTS.md`).
- Potsdam has no ConInfer published figure, so the challenger has no reproduction gate there. Its internal consistency (G4) is the substitute.

---

## Outcome — Potsdam, 4 Oct 2026

Gates:
- **G0 ⏳ open.** SegEarth-OV on our 2016 tiles: **47.13**. The published figure has not yet been copied in, so 47.13 is not yet counted as a faithful reproduction.
- **G1 ✅** rule check: 0 of 490,655,997 valid pixels differ.
- **G3 ✅** same 2016 tiles, identical `gt` on every tile.
- **G4 ✅** ConInfer's rerun reproduces its recorded results exactly (B − A +1.99 ± 0.17, C − B +1.77 ± 0.12, same scales).

Predictions (catch-all-excluded, ConInfer − SegEarth-OV, paired over 5 folds):

| | prediction | measured | |
|---|---|---|---|
| **K0** | Δ_A ≥ +1.0 | **−0.08 ± 0.62** (full +0.21 ± 0.93) | ⛔ |
| **K1** ⭐ | Δ_C ≥ +0.5 and ≥ 0.5 · Δ_A | **−1.92 ± 0.66, 0/5 folds** | ⛔ (and moot: there is no lead to test) |
| K2 | SegEarth-OV lever 1 within ±1.0 of +1.99 | **+2.07** | ✅ |
| K3 | ≥ 3 of 5 real classes ahead at C | **1 of 5** (`impervious_surface`) | ⛔ |
| K4 | full and land-cover Δ_C same sign | −0.72 and −1.92 | ✅ |

**Branch fired: K0 fails, so the absorption question is moot on Potsdam.** ConInfer shows no land-cover lead over SegEarth-OV on these tiles, where prompts, τ and catch-all are identical. LoveDA decides.

⚠️ **A gap in this pre-registration:** it has no branch for Δ_C < −0.5. The ProC-SAM3 pre-registration had one ("worse evidence once calibrated"). The measured −1.92 ± 0.66 (0/5 folds, mean + 2sd = −0.60) is reported as a result but does not carry a pre-registered reading.

## Outcome — LoveDA, 4–5 Oct 2026

Gates: SegEarth-OV on our 1669 tiles **36.92** (G0 ⏳, published figure not yet copied in); rule check 0 of 1,704,296,271 px ✅; G3 ✅ (`check_pair_caches.py`); G4 ✅ ConInfer reproduces its recorded LoveDA levers (B − A +2.51, C − B −0.10).

| | prediction | measured (land cover, ConInfer − SegEarth-OV) | |
|---|---|---|---|
| L0 | Δ_A ≥ +1.0 | **+0.95 ± 1.14**, 4/5 (full +0.09) | ⛔ by 0.05 |
| L1 | Δ_C ≥ +0.5 and ≥ 0.5 · Δ_A | **−3.41 ± 0.93, 0/5** (full −3.45) | ⛔ |

L0 misses its bar by 0.05, so by the letter the absorption question is moot here too. ⚠️ That reading is too convenient to lean on: +0.95 is effectively at the bar. **Read either way, the outcome is the same: whatever lead ConInfer has at its published operating point does not survive calibration, and the sign reverses** (−3.41, every fold). Again no branch existed for Δ_C < −0.5; recorded as the same gap.
