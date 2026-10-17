# Benchmark resolvability (direction B), phase 1 — scored

**17 Oct 2026.** `prereg/predict_resolvability.md` (`0b8be61`), code `f516828`, run on the workstation
with `scripts/run_resolve_test.sh`, results `adab6c5`. G1 (synthetic) passed before the run; **every
method on disk passed G2 to the hundredth** against its fair-eval record, and G3 (identical tiles and
ground truth) held on every dataset with more than one method.

⛔ **Most methods were not on disk.** `run_fair_eval.sh` deletes each CLIP cache after scoring it, and
the audit's LoveDA SegEarth-OV cache is gone too. Measured: LoveDA 3 methods (ConInfer, ProC-SAM3,
SegEarth-OV3), Potsdam 4 (+ SegEarth-OV), Vaihingen, UAVid and DLRSD SegEarth-OV3 only. **The CLIP
lineage (MaskCLIP → … → SegEarth-OV), which holds most of the published steps, is untested.**

## 1. The scorecard

| | prediction | measured | |
|---|---|---|---|
| **P1** | DEFF of SegEarth-OV3 ≥ 2 on ≥ 2 of 4 grouped | **4 of 4**: LoveDA 8.24, Potsdam 7.19, UAVid 7.00, Vaihingen 3.23 | ✅ |
| **P2** | ≥ 1/3 of measured steps unresolved at the scene unit | 3 of 3 | ✅ *(thin, §3)* |
| **P3** | ≥ 1 cell resolved at the tile unit, not the scene unit | 1 — Potsdam SegEarth-OV3 → ProC-SAM3 | ✅ |
| **P4** | every UAVid cell has MDE > 2.0 | no UAVid cell on disk | unscorable |
| **P5** | every backbone-generation gap resolved | 3 of 3 | ✅ |
| **P6** | an adjacent rank pair kept < 80% wherever ≥ 5 methods | no dataset has 5 | unscorable |
| **K** | kill | not fired | — |

Pre-registered branch printed: *P1 and P2 hold → proceed.* §3 says how much weight that carries.

## 2. One method's benchmark score is far less precise than its tiles suggest

Land-cover mIoU, rung A, jackknife standard error:

| dataset | scenes | SE, tile unit | SE, scene unit | DEFF | effective independent tiles |
|---|---|---|---|---|---|
| Potsdam (SegEarth-OV3) | 14 images | 0.48 | 1.29 | **7.19** | 2016 / 7.2 ≈ 280 |
| LoveDA (SegEarth-OV3) | 17 id-blocks | 0.51 | 1.48 | **8.24** | 1669 / 8.2 ≈ 200 |
| UAVid val (SegEarth-OV3) | **7 flights** | 1.01 | **2.68** | **7.00** | 70 / 7 = 10 |
| Vaihingen (SegEarth-OV3) | 17 areas | 0.73 | 1.31 | **3.23** | 398 / 3.2 ≈ 120 |
| DLRSD *(control: image = scene)* | 2100 | 0.66 | 0.66 | 1.00 | — |

Every method on disk shows the same: DEFF 6.8–12.2 on LoveDA, 7.0–8.9 on Potsdam. ⭐ **UAVid val's
95% interval for a single method's land-cover mIoU is about ±6.5 points** (t₆ × 2.68): on new flights,
57.2 means anything from about 51 to 64.

⚠️ **LoveDA's scenes are a proxy and the answer depends on it**: DEFF 4.45 / 8.24 / 16.38 at id // 50
/ 100 / 200. Correlation reaches past 100 consecutive ids, so the primary figure is not an upper bound.
LoveDA ships no scene identifiers, which is itself worth stating. ⚠️ DLRSD by category: DEFF 64.2
(descriptive): scene *type* is a far stronger unit than the image, as SCENE_ADAPTIVE_RESULTS found.

## 3. Paired steps — what the 3 of 3 actually rests on

| step (published order) | Δ land cover | 95% CI, tile unit | 95% CI, scene unit | paired DEFF | MDE, scene | P(order kept), scene bootstrap |
|---|---|---|---|---|---|---|
| Potsdam SegEarth-OV3 → ProC-SAM3 | +0.57 | [+0.21, +0.92] ✅ | [−0.04, +1.17] ⛔ | 2.39 | 0.85 | 0.98 |
| LoveDA SegEarth-OV3 → ProC-SAM3 | −0.63 | [−1.34, +0.08] ⛔ | [−1.30, +0.05] ⛔ | 0.78 | 0.95 | 0.98 |
| Potsdam SegEarth-OV → ConInfer | −0.11 | [−0.79, +0.57] ⛔ | [−1.96, +1.73] ⛔ | 6.09 | **2.59** | 0.52 |
| *cross:* Potsdam SegEarth-OV → SegEarth-OV3 | +12.42 | ✅ | ✅ | 5.01 | 2.76 | 1.00 |
| *cross:* Potsdam ConInfer → SegEarth-OV3 | +12.53 | ✅ | ✅ | 2.52 | 2.26 | 1.00 |
| *cross:* LoveDA ConInfer → SegEarth-OV3 | +8.62 | ✅ | ✅ | 0.83 | 1.48 | 1.00 |

Read honestly:
1. **Only one cell is the phenomenon B is about** (P3): Potsdam's ProC-SAM3 step is "significant"
   with tiles as the unit and not with scenes. Two of the three unresolved steps are unresolved at
   the tile unit too: they are small, not hidden by dependence.
2. **The two SAM 3 steps are borderline, not nulls**: the scene bootstrap keeps their order in 98%
   of draws, while the jackknife-t interval just includes 0. With 14–17 clusters the bootstrap is
   known to be anti-conservative, and G1 is why the pre-registration chose the t interval; but
   "unresolved" here means p ≈ 0.06, not "no difference".
3. ⭐ **Pairing removes most scene variance when the two methods share a backbone, and much less
   when they do not.** Two SAM 3 variants: paired DEFF 0.8–2.4, MDE ≈ 0.9. Two CLIP methods with
   different context modules (SegEarth-OV vs ConInfer): paired DEFF **6.1**, MDE **2.6**. ⚠️ One
   cell each; this is the hypothesis phase 2 can test properly.
4. These three steps are the 2026 challengers the audit had already examined, so their being
   unresolved is consistent with, not new to, AUDIT_*_RESULTS.

## 4. What phase 1 establishes and what it cannot

| | |
|---|---|
| ✅ established | single-method benchmark scores carry scene-unit SEs 3–8× their tile-unit variance on all four grouped benchmarks; UAVid val is 7 independent flights with ±6.5 intervals |
| ✅ established | the unit can flip a published step's verdict (1 cell) |
| ⚠️ thin | "a third of published steps are unresolved": 3 cells, two borderline, all from the 2026 audit pairs |
| ⛔ untested | the CLIP lineage, where the published steps are 0.2–2 points — the actual claim a paper would make |

## 5. Next — phase 2, its own pre-registration

Re-score the CLIP family at the published setting **without full score caches**: a cache mode that
writes only each tile's (gt, pred, bin) histogram on the fair-eval grid, ~40 KB per LoveDA tile
against ~4 MB, so the 11 CLIP methods × 4 datasets fit in a few GB. Gate: every re-scored method
reproduces its recorded fair-eval `full_A_all_tiles` within 0.05. Then P2, P4, P6 are scored on the
full step list. GPU, not CPU: an estimated 8–15 hours on the workstation.
