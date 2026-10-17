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

---

# Phase 2 — the CLIP lineage, scored (17 Oct 2026)

`prereg/predict_resolvability_phase2.md`, run with `scripts/run_resolve_phase2.sh` (code `ded5442`,
runner fixes `b6f02f8`, `6f657d3`). 50 CLIP-family method×dataset cells re-cached as histogram-only caches on the
fair-eval grid (17:23–22:57, ~5.5 h on the workstation, most of it LoveDA/DLRSD SegEarth-OV's SimFeatUp).

**Gates.** G1 ✅ (synthetic + hist-only equivalence exact). ⭐ **G4: every re-cached method reproduced its
recorded fair-eval all-tile mIoU to the hundredth** (largest gap 0.01, 0 dropped). G2 ✅ for every method on
every dataset, G3 ✅ (identical tiles and ground truth across SAM 3, ConInfer and the re-caches).
On disk now: LoveDA 14, Potsdam 14, Vaihingen 12, UAVid 12, DLRSD 8 methods; 0 absent.

## The scorecard

| | prediction | measured | |
|---|---|---|---|
| P1 | DEFF of SegEarth-OV3 ≥ 2 on ≥ 2 of 4 grouped | 4 of 4 (unchanged) | ✅ |
| P2 | ≥ 1/3 of all steps unresolved at the scene unit | 10 of 29 = 34% | ✅ *narrowly; not the headline* |
| P3 | ≥ 1 cell resolved at the tile unit, not the scene unit | **7** | ✅ |
| P4 | every UAVid cell MDE > 2.0 | 5 of 6, min 1.77 (ClearCLIP → NACLIP) | ⛔ *narrowly* |
| P5 | every backbone-generation gap resolved | 7 of 7 | ✅ |
| P6 | every dataset with ≥ 5 methods has an adjacent rank pair kept < 80% | 4 of 5 | ⛔ |
| ⭐ **P2b** | **≥ 1/3 of the 26 NEW step cells unresolved** | **7 of 26 = 27%** | ⛔ |
| P8 | median paired DEFF of CLIP attention steps ≤ 3 on ≥ 2 of Potsdam/Vaihingen/UAVid | 0 of 3 (5.74, 3.12, 6.59) | ⛔ |
| K | kill | not fired | — |

⛔ **Pre-registered branch: P2b fails, P1 holds → direction B narrows to a reporting recommendation.**
The headline it was built for — *"a third or more of the published steps in this lineage are not resolved
for new scenes"* — is **not supported**. The run log's printed branch said "P1 and P2 hold → proceed";
that used the phase-1 rule, and the scorer is fixed so the committed SCORECARD carries the phase-2 branch.
P2's 34% must not be quoted as the headline: it passes only because of the three phase-1 cells.

## The 29 steps, read by outcome

| outcome | count | cells |
|---|---|---|
| resolved at both units, newer method better | 14 | the large steps: MaskCLIP → SCLIP (+3.6 to +6.8), NACLIP → SegEarth-OV (+3.1 to +6.9), … |
| ⭐ **resolved at both units, newer method WORSE** | **5** | Vaihingen SCLIP-pub → GEM-pub −5.05; Potsdam ClearCLIP → NACLIP −1.01; LoveDA ClearCLIP → NACLIP −0.40; DLRSD GEM → ClearCLIP −0.91, ClearCLIP → NACLIP −0.22 |
| ⭐ **significant with tiles as the unit, not with scenes** | **7** | UAVid MaskCLIP-pub → SCLIP-pub, SCLIP-pub → GEM-pub, ClearCLIP → NACLIP; Potsdam SCLIP-pub → GEM-pub, SegEarth-OV3 → ProC-SAM3; Vaihingen NACLIP → SegEarth-OV; LoveDA SegEarth-OV → ConInfer |
| unresolved at both units | 3 | LoveDA GEM-pub → ClearCLIP, SegEarth-OV3 → ProC-SAM3; Potsdam SegEarth-OV → ConInfer |

1. **Of the 26 steps significant with tiles as the unit, 7 (27%) are not significant with scenes as the
   unit.** That is the phenomenon B is about, measured on enough cells to quote, and it is the number to
   use instead of P2b. ⚠️ Not pre-registered as a statistic; it is P3's count over P3's denominator.
2. ⭐ **UAVid cannot resolve most of the lineage**: 3 of its 5 steps flip with the unit, scene-unit MDE
   **1.77–6.11**, and resolving a 1-point step would need **22–261 flights** against the 7 in val. A
   2–4 point published step on UAVid val is within one method's scene-level uncertainty.
3. **Five steps run backwards and are resolved.** ⚠️ Not new: four are among the methods whose `-pub`
   variants reproduce SegEarth-OV's Table 1 (residual check, 12/12 cells), so the reversals are already in
   that published table; and the CLIP methods' own papers made no remote-sensing claim. "Published order"
   here means chronological order of the methods, not a claim any paper made on these datasets.
4. ⛔ **P8 fails: pairing does NOT cancel scene variance within one CLIP backbone** (paired DEFF 5.74 /
   3.12 / 6.59). Phase 1's contrast (two SAM 3 variants 0.8–2.4) does not generalise: changing only the
   attention moves scene-specific errors as much as changing the context module does. A shared backbone
   is not enough for a benchmark to resolve small steps.
5. Backbone-generation gaps (7 of 7, +7 to +39) are resolved everywhere; the problem is confined to the
   small within-family steps, which is where published RS-OVSS progress actually sits.

## What direction B now supports

| | |
|---|---|
| ✅ | single-method benchmark scores carry scene-unit SEs 3–8× their tile-unit variance (P1, unchanged) |
| ✅ | ~1 in 4 tile-significant steps is not significant at the scene unit (7 of 26) |
| ✅ | UAVid val (7 flights) cannot resolve 2–4 point steps; ±6.5 for one method |
| ✅ | pairing does not rescue it, even within one backbone (P8 ⛔) |
| ⛔ | "a third of published steps don't hold" — **27% on new cells against a pre-registered 33%** |

**Reading.** This is a reporting recommendation (report scene-unit intervals, report MDE per benchmark,
don't rank on UAVid val), not a TGRS-level headline on its own. Per the branch table it is written up as
such; no setting, bar or step list is changed after seeing these numbers.

✅ **P6 per dataset** (results pushed, `fb2f4af`): the one unstable adjacent pair (kept < 80% of scene-bootstrap
draws) is LoveDA GEM-pub/NACLIP (gap 0.11, 0.685), Potsdam SegEarth-OV/ConInfer (0.11, 0.524) and ClearCLIP/GEM
(0.08, 0.766), Vaihingen SegEarth-OV/SCLIP-pub (0.48, 0.746), UAVid MaskCLIP/GEM-pub (0.15, 0.583). ⛔ **DLRSD has
none** (image = scene), which is why P6 is 4 of 5. LoveDA block sensitivity reproduces phase 1 exactly (DEFF 4.45 /
16.38 at blocks 50 / 200). Neither changes a verdict.
