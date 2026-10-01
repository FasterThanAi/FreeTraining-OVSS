# Pre-registration: height-grounded open-vocabulary decision (kill test)

**Written 1 Oct 2026, BEFORE any height data was read.** `git log` is the timestamp. Not edited
afterwards. Script: `scripts/height_prior.py` (tests: `scripts/test_height_prior.py`, all pass).
Frozen priors: `prereg/height_priors.json`.

## The idea

SAM 3 sees three colour channels. The confusions left after both levers are **height**
confusions: Potsdam `tree`↔`grass` is worth **+7.96** with peeking, Vaihingen **+6.59**
(`ERROR_CEILINGS_RESULTS.md`); SAM 3's scores separate that pair at AUC **0.83**, and lever 2's ratio
is within 0.006 of the best possible rule on those scores, so *new evidence* is required. The ISPRS
class is literally named *low vegetation*, and ISPRS ships a DSM for this reason. No training-free
open-vocabulary method uses it.

The class **name** implies a height range (`tree` 2–40 m, `low vegetation` 0–1 m, `building`
2.5–60 m, `road` 0–0.5 m), so a name becomes a likelihood `p(h | c)` with no labels, and an unknown
name becomes a uniform (it keeps the vocabulary open). Decision:

    pred = argmax_c [ log(w_c s_c) + β log p(h | c) ],  kept iff s_pred ≥ τ_pred,  β = 1

## Fixed now, not after

- Height = float DSM − ground surface (2nd percentile per **25 m** cell, then the mean of the 3×3
  neighbourhood's cells within 2 m of its lowest, bilinear). Negative clipped to 0. Bins 0.25 m,
  0–60 m. If only an nDSM in known metres is available, `--mode ndsm` instead, stated in the result.
- Priors: `prereg/height_priors.json`, written from the class names alone. Soft edge 0.5 m, 2%
  uniform mix. **β = 1.** The β 0.5 / 2 rows are a printed sensitivity, never a selection.
- Folds for `A+O`: 5, by **source image**, seed 0.
- Datasets: **Potsdam first** (cache `~/outputs/potsdam_full/cache`, τ 0.1, GSD 0.05), then
  **Vaihingen** (τ 0.1, GSD 0.09) only if Potsdam passes the kill line.
- Levers: Potsdam's deployed config `cfg_potsdam_scale` (default range) on its **held-out** split
  for the C rows. Same fit, untouched.

## Gates (a failure stops the run; nothing is interpreted)

- **G0.** Arm A reproduces the cached baseline: Potsdam **57.87 ± 0.10** (full split).
- **G1.** Heights are physically sane in ground truth: every class whose prior says *elevated*
  (`building`, `tree`) has a GT median above 2 m, every *ground* class (`road`, `grass`) below 1 m.
  The script exits otherwise.
- **G2.** Smoke test on 1 source image (`--limit 1`) first.

## Predictions

| | prediction | point estimate |
|---|---|---|
| **H0** ⭐ | height separates `grass`/`tree` at AUC **≥ 0.90**, above SAM 3's scores on the same pixels | 0.95 |
| **H1** ⭐ *kill line* | the **cross-fitted** oracle `A+O` − A **≥ +1.5** mIoU on Potsdam | +4.0 |
| **H2** ⭐ *the method* | the **label-free** language prior `A+L` − A **≥ +1.0**, both metrics agree in sign, ≥ 10 of 14 source images improve | +2.5 |
| **H3** | the WRONG-height control gains nothing: `A+Lx` − A **≤ +0.3** | negative |
| **H4** | it adds to the levers: `C+L` − C **≥ +0.8** on the held-out split | +1.5 |
| **H5** | `tree` and `grass` carry **≥ 60%** of the real-class IoU change in `A+L` − A | |
| **H6** | `car` **loses** under `A+L` (DSM from image matching smooths a 1.5 m car into the road) | −1 to −5 |
| **H7** | `A+L` captures **≥ 50%** of `A+O*` − A | |

## Branches, fixed now

| outcome | what we do |
|---|---|
| H1 fails | ⛔ **Closed.** Even a labelled height prior cannot help; record the ceiling and stop. No other ground model, cell size or bin width is tried. |
| H1 holds, H2 fails | The signal exists but the name→height step does not reach it. Report as a measured ceiling. **No re-written priors.** One separately pre-registered arm may test LLM-generated priors from a fixed prompt. |
| H1, H2 hold, H3 holds | Vaihingen next (same rules), then DFC2018 / GeoNRW / US3D with their own pre-registrations, then `eval.py` end to end. |
| H3 fails (wrong heights also gain) | The gain is a class-prior bias, not geometry. ⛔ Report it as that; no method claim. |
| H4 fails, H2 holds | Height and lever 2 substitute (as TTA did). Report; the method is then "height *instead of* labelled calibration". |

⛔ **Not allowed after seeing the result:** editing a prior, changing β, the ground cell, the
bin width, the soft edge, or dropping a class or source image.

## Cost

CPU only. Potsdam ≈ 40 min (two passes over 2016 cached tiles, 14 DSMs). No GPU.

---

## Amendment A1 — 1 Oct 2026, BEFORE any run (data availability, not a result)

The Potsdam DSM (`1_DSM.zip`) was never downloaded on the workstation; Vaihingen's per-area DSMs
(`dsm_09cm_matching_areaN.tif`, inside `ISPRS_semantic_labeling_Vaihingen.zip`) are present. So the
order is swapped: **Vaihingen runs first and carries the kill line**, Potsdam replicates when its DSM
arrives. Nothing else changes — same priors, β, ground model, bins, folds, gates, branches.

Vaihingen values, fixed now:
- **G0.** Arm A reproduces the cached baseline **60.75 ± 0.10** (`VAIHINGEN_RESULTS.md` §6).
- GSD **0.09**, τ **0.1**, same six class names as Potsdam (byte-identical `cls_*.txt`).
- **H1** kill line: `A+O` − A **≥ +1.5** (point +3.5; Vaihingen's peeking `grass↔tree` ceiling is +6.59).
- **H2**: `A+L` − A **≥ +1.0**, both metrics agree, **≥ 12 of 17** source images improve (point +2.0).
- **H5** now names the Vaihingen starved class: `grass` (low vegetation) and `tree` carry ≥ 60%.
- H0, H3, H6, H7 unchanged. **H4** (levers) uses `cfg_vaihingen_scale.py`, fitted on train, on
  the val tiles — the verified 63.02 configuration.
