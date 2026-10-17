# Pre-registration — direction G: geographic disparity of training-free open-vocabulary segmentation

**Committed 17 Oct 2026, BEFORE any per-region number has been computed on real data.** Code:
`scripts/geo_pilot.py`, gate `scripts/test_geo_pilot.py`.

## 0. Why this direction, and what is new

Every result in this project is a dataset-level mean. The one global benchmark we hold,
OpenEarthMap (97 regions, 44 countries, 6 continents; our cache holds 384 val tiles from 73 cities),
has only ever been reported as one number. **No study we could find reports training-free
open-vocabulary RS segmentation per region or per country** (searched 17 Oct: SegEarth-OV,
SegEarth-OV3, ConInfer, GeoSeg-OV, DINOv3-based methods; all report dataset averages). The
closest analogue outside this field is WILDS-style worst-region evaluation for classification.

What the project already has that makes this measurable rather than anecdotal:
- scene/region-unit inference (`RESOLVABILITY_RESULTS.md`): tiles within a region are not
  independent, so region effects must be tested at the region unit;
- an appearance-vs-class-mix decomposition (`LABEL_SHIFT_RESULTS.md`): threshold miscalibration
  across regions is appearance shift, measured 1.8–6.3× the noise floor;
- caches of up to 14 methods per dataset and a calibration protocol, so "does progress help
  everywhere?" and "does a little local calibration close the gap?" are both cheap follow-ups.

⚠️ **Not claimed:** that geographic generalisation of land-cover models is a new topic (it is well
studied for trained models). The claim, if the pilot holds, is narrower: training-free
open-vocabulary pipelines have never been evaluated by region, and their region effects can be
separated from class mix.

## 1. The pilot (phase 0) — CPU, existing SAM 3 OpenEarthMap cache

`geo_pilot.py --cache ~/outputs/oem_tau0.1/cache --tau 0.1 --expect-regions 73 --expect-miou 44.16`

Region = city prefix of the tile name (`^(.*)_\d+$`). For each region, its per-class behaviour
P(pred | gt = c, region) is applied to the **global** class counts (direct standardisation), so a
region is never penalised for containing harder classes; a class the region holds fewer than
5000 px of keeps the global behaviour. Effect e_r = standardised mIoU (real classes) − global.
Statistic S = sd of e_r over regions with ≥ 2 own classes. Null: tiles re-dealt to regions at
random with sizes kept, 2000 draws.

**G1 (synthetic, passed before commit):** false-positive rate 0.03 with no region effect, **0.00
with class mix alone** (a raw per-region IoU fails this at 1.00, which is why standardisation is
used), power 1.00 against an injected region effect.
**G0:** all-tile mIoU reproduces the recorded **44.16 ± 0.05**. **G1-real:** 73 regions.

| | prediction | bar | confidence |
|---|---|---|---|
| ⭐ **P0** *(gate for all further work)* | a region effect exists beyond class mix and tile noise | permutation **p < 0.05** | moderate |
| **P1** | it is large | mean effect of the worst quarter of regions **≤ −5.0** IoU points | low |
| **P2** | the catch-all mechanism (WEEK3 §7) reaches region level | Spearman ρ(effect, region catch-all share) **< 0** | low — OEM's catch-all is 0.84% overall |

## 2. Branches, fixed now

| outcome | reading |
|---|---|
| **P0 ✅** | proceed to phase 1, which gets its own pre-registration before any covariate is joined: region → country, continent, World Bank income group, sensor and GSD (from OpenEarthMap's per-region attribution); the full labelled OEM split if available; the 12 methods (does a decade of progress help the worst regions as much as the average?); local calibration as mitigation |
| **P0 ⛔** | no region effect detectable at 73 regions × ~5 tiles → **direction G closes**. Reported with the synthetic power figure, not reopened with a different statistic |
| P1 / P2 | reported either way; neither changes the branch |

⛔ **Not allowed after seeing data:** changing the region rule, min-px (5000), min-classes (2), the
standardisation, the statistic, the null, or the seed (0); joining any covariate before phase 1 is
pre-registered.

## 3. How to run (workstation, any env with numpy; CPU, ~1 min)

```bash
cd ~/FreeTraining-OVSS && git pull
python scripts/test_geo_pilot.py && \
python scripts/geo_pilot.py --cache ~/outputs/oem_tau0.1/cache --tau 0.1 \
  --expect-regions 73 --expect-miou 44.16 --md results/geo/pilot_oem.md --json results/geo/pilot_oem.json
git add results/geo && git commit -m "geo pilot results" && git push
```
