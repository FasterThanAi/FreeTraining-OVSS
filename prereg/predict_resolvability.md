# Pre-registration — benchmark resolvability (direction B)

**Committed 17 Oct 2026, BEFORE any cache is read for this question.** Run so far: the synthetic
gate `scripts/test_resolve.py` and an end-to-end check on a fake cache. No real cache has been
opened by `resolve_test.py`. Bars are implemented verbatim in `scripts/resolve_score.py`, which
generates the verdict table from the prediction list.

---

## 0. The question

Every training-free OVRSS paper reports one mIoU per benchmark, with no uncertainty, and claims
steps of 0.5–3 points over its predecessor. The tiles of those benchmarks come in **scenes**:
Potsdam val is 14 aerial images, Vaihingen val 17 areas, UAVid val **7 flights**. If the
population a reader cares about is new scenes, the resampling unit is the scene, and the
uncertainty is larger by the design effect. Direction A measured within-scene correlation in
certificates (scene vs random split, LoveDA 0.342 vs 0.214, UAVid 0.346 vs 0.266). **B asks
whether the benchmarks can resolve the published steps made on them.**

## 1. What is measured

Each method at its **published decision rule (rung A)**, read from the cache and grid recorded in
its `results/fair/<dataset>_<method>.json`, on identical pixels (ground-truth hash per tile).

| quantity | definition |
|---|---|
| metric | **land-cover mIoU** (catch-all excluded) primary; full mIoU secondary, no bars |
| SE at a unit | delete-one-group **jackknife**, unit = tile or scene |
| interval | estimate ± t_(G−1, 0.975) · SE — chosen because G1 shows it covers ≥ 0.93 at 7 scenes |
| design effect | DEFF = (SE_scene / SE_tile)² |
| paired difference | same jackknife on the per-group difference of two methods |
| resolved | the 95% interval excludes 0 |
| MDE | (t_(G−1,0.975) + t_(G−1,0.80)) · SE_scene(Δ): smallest step detectable with 80% power |
| scenes for 1 pt | S · (MDE / 1.0)² — a projection assuming SE ∝ 1/√S; descriptive |
| ranking stability | scene bootstrap, 2000 draws, seed 0: P(each adjacent pair keeps its order) |

## 2. Units

| dataset | scene unit | expected |
|---|---|---|
| Potsdam val | source image `^(\d+_\d+)_` | 14 |
| Vaihingen val | area `(area\d+)(?=_)` | 17 |
| UAVid val | flight `([a-z]+[0-9]+)(?=[-_][0-9]+$)` (UAVID_RESULTS §8) | 7 |
| LoveDA val | id // 100 (proxy, as STUDENT_RESULTS); sensitivity id // 50, id // 200 — descriptive | — |
| DLRSD | **each image** (independent UC Merced photos) — control, DEFF = 1 by construction; sensitivity: the 21 categories, descriptive | 2100 |

## 3. The pre-registered comparisons

**Published steps** (older → newer), the increments the literature claims:
MaskCLIP → SCLIP → GEM → ClearCLIP → NACLIP → SegEarth-OV → ConInfer, and SegEarth-OV3 → ProC-SAM3.
The faithful `-pub` variant (residual kept; reproduces SegEarth-OV's Table 1, 12/12 cells) is used
where it exists, else the default variant (DLRSD has no `-pub`).
**Backbone-generation gaps** ("cross"): SegEarth-OV → SegEarth-OV3, ConInfer → SegEarth-OV3.

⚠️ **Availability is not known in advance.** `run_fair_eval.sh` deletes each CLIP cache after
its JSON is written unless `KEEP=1`. The SAM 3, ProC-SAM3, ConInfer and audit SegEarth-OV caches
were never deleted. A method whose cache is gone is reported as **absent**; predictions needing
more cells than exist are reported as **unscorable**, not as failed and not as passed.

## 4. Gates

| | | stop |
|---|---|---|
| **G1** | synthetic: no scene effect → DEFF 0.6–1.7; with a scene effect, scene-unit coverage ≥ 0.88 at S = 7, 14, 20 and tile-unit coverage ≥ 0.15 lower | ✅ **passed before commit**: DEFF 1.02; scene coverage 0.94 / 0.94 / 0.93; tile coverage 0.40 / 0.47 / 0.47 |
| **G0** | every tile matches its scene rule; scene counts as §2 | that dataset |
| **G2** | each method's all-tile full mIoU, recomputed per tile, within **0.05** of its fair-eval record | that dataset |
| **G3** | identical tile lists, ground truth hashes and class spaces across methods | that dataset |

## 5. Predictions (land cover, rung A)

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **P1** | scene dependence inflates benchmark uncertainty | DEFF of SegEarth-OV3 ≥ **2** on **≥ 2 of 4** grouped datasets | moderate |
| ⭐ **P2** | published steps are often not resolved for new scenes | **≥ 1/3** of measured step cells unresolved at the scene unit (needs ≥ 3 step cells) | moderate |
| **P3** | the unit flips a verdict | **≥ 1** step or cross cell resolved at the tile unit but not the scene unit | moderate |
| **P4** | UAVid val (7 flights) cannot resolve small steps | every measured UAVid cell has scene-unit MDE **> 2.0** | high |
| **P5** | sanity: backbone-generation gaps are resolved | every measured cross cell resolved at the scene unit | high |
| **P6** | rankings of close methods are fragile | every dataset with ≥ 5 methods has an adjacent pair kept in **< 80%** of scene-bootstrap draws | moderate |
| ⛔ **K** | **KILL**: the benchmarks are adequate | DEFF < 1.5 on every grouped dataset **and** every measured step resolved at the scene unit | — |

## 6. Branches, fixed now

| outcome | reading | next |
|---|---|---|
| **K fires** | tiles behave as independent and every step is resolved | ⛔ B closes as a negative |
| P2 unscorable (< 3 step cells on disk) | the CLIP family was deleted | report DEFF and existing cells; regenerating the CLIP family gets its **own** pre-registration (instrument writing per-tile confusions only, disk plan) |
| P1 ✅ P2 ✅ | dependence is real and a third of published steps are unresolved | ⭐ paper: MDE per benchmark, scenes needed, a reporting protocol; each extension pre-registered |
| P1 ✅ P2 ⛔ | dependence real, steps large enough | narrower: a reporting recommendation |
| P1 ⛔ P2 ✅ | steps unresolved although tiles are nearly independent | the steps are simply small; the scene unit is not the story |
| otherwise | partial | report per dataset |

⛔ **Not allowed after seeing data:** changing the metric, the units, the step list, the interval
method, the bars or the seed; dropping a method that is on disk and passes its gates. A different
setting is a new pre-registration.

## 7. How to run

```bash
cd ~/FreeTraining-OVSS && git pull
JOBS=4 nohup bash scripts/run_resolve_test.sh > ~/logs/resolve.log 2>&1 &
# results/resolve/SCORECARD.md, plus one .md/.json per dataset
```
