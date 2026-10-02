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

---

## Amendment A2 — 1 Oct 2026, after the smoke test, BEFORE any full run

**What happened.** The smoke test (`--limit 1`, Vaihingen `area10` only) failed **G1**: `grass`
median **2.38 m** (p10 0.38, p90 5.38) where the frozen prior says ground level, and `road`
p90 **4.38 m**. `building` (7.62) and `tree` (6.38) were plausible. The script printed the arms
anyway; recorded verbatim so the change below cannot be read as result-driven: A 55.74,
A+L −0.05, A+O* +1.04, A+Lx −12.42, A+O +0.00 (no other image to fit on). **None of these is
interpreted.**

**Diagnosis, stated as two possibilities that one image cannot separate:** (a) our heuristic
ground surface (25 m cells) is wrong on Vaihingen's terraced, sloping terrain, which inflates
garden heights; or (b) ISPRS *low vegetation* genuinely includes shrubs and hedges, so the frozen
prior `[0, 1] m` is physically wrong for this class definition.

**Changes, and nothing else:**
1. **The instrument is replaced, not tuned.** Heights come from the benchmark's **official
   normalised DSM** (bare-earth filtered by the data providers, independent of us) wherever it
   exists: Potsdam `1_DSM_normalisation`, and Vaihingen's nDSM if ISPRS distributes it. Its
   metres-per-unit scale is **fitted without labels** (`--ndsm-scale auto`: high-pass of the float
   DSM regressed on high-pass of the nDSM). The home-made ground model is retired, not re-tuned:
   no cell size or other setting is tried.
2. **The gate is narrowed to what it was meant to check — alignment and scale.** G1 now requires
   `building` median > 2 m and `road` median < 1 m only. ⛔ The original G1 also tested the
   *priors* (`grass`, `tree`), which is a prediction, not an instrument check. **Badly posed, mine.**
   That half becomes a prediction:
   - **H8.** On the official nDSM, `grass` median < 1 m and `tree` median > 2 m on both datasets.
     If H8 fails for `grass`, possibility (b) holds and **the frozen prior is reported as wrong for
     this class definition. It is NOT edited.**
3. **Every further instrument check runs `--g1-only`**, which evaluates no arm, so no more
   outcomes are seen before a full run.

Unchanged: priors, β, bins, folds, kill line, branches. Potsdam (the motivating case: 95% of
`tree`'s missing recall is lost at the argmax, against Vaihingen `grass`'s 63%) runs as soon as its
DSM is downloaded.

---

## Amendment A3 — 2 Oct 2026, file choice before any Potsdam height was read

`1_DSM_normalisation.zip` ships TWO nDSM variants per image (`_normalized_lastools.jpg` and
`_normalized_ownapproach.jpg`) plus `.laz` point clouds. Fixed now, before any height is computed:
**`lastools`**, the variant used in the ISPRS literature. `ownapproach` is never run. The float
DSM (`1_DSM.rar` → `dsm_potsdam_XX_YY.tif`) is used only for the label-free scale fit.

---

## Amendment A4 — 2 Oct 2026, after a `--g1-only` check (no arm was evaluated)

**What G1 showed.** On Potsdam (lastools nDSM, label-free scale **0.105 m/unit**, all 14 images
0.098–0.118), `road` median **1.12 m** failed the gate. Every class bottomed out at **exactly
1.12 m** at p10: road, grass, car and clutter p10 = 1.12, building median 12.62, tree median 1.88.
A floor shared by every class is a **zero-point offset**: the 8-bit JPG codes ground as about 10,
not 0. That is a property of the file, not of any class.

**Change.** In `ndsm` mode, height = scale × (code − zero), where the zero is each image's **1st
percentile** code, fitted **without labels** (`--ndsm-zero auto`). Synthetic test: a zero of 0
and of 10 are both recovered, and with the fix switched off a road at +1 m fails G1.

**Unchanged:** priors, β, the scale fit, bins, folds, kill line, branches.

⚠️ **Noted before the corrected run, so it cannot be read as hindsight:** tree's median was only
0.8 m above that floor (1.88 vs 1.12). If that holds after the correction, **H8 (tree median > 2 m)
fails**, and many Potsdam `tree` pixels sit low in this nDSM. That would weaken the grass/tree
separation the whole idea rests on. Prediction H0 (grass/tree AUC ≥ 0.90) is the one to watch.

---

## Amendment A5 — 2 Oct 2026, after the second `--g1-only` check (still no arm evaluated)

With A4 (1st percentile), G1 **passes**: road median 0.12 m, building median 11.88 m. But two
images came out with ground code **0** where the other twelve are **10** (5_13, 6_13). Those images
carry no-data pixels coded 0, so a plain low percentile picked them up and left those two images'
ground at about +1 m.

**Change.** The ground code is now the **most frequent code among the lowest 30%** of pixels
(ground is the commonest surface). When the ground code is ≥ 3, a code of 0 is treated as no-data,
not as a 1 m pit. This is label-free and tested: no-data zeros next to a ground of 10 give 10, and a
true ground of 0 is still recovered.

**Recorded before the full run.** After A4, `tree` has median **1.12 m** (p10 0.12, p90 11.62),
`grass` median 0.12 m (p90 1.38). **H8 (tree median > 2 m) FAILS**: about half of Potsdam's
`tree` pixels sit within about 1 m of the ground in this nDSM. The tree distribution is bimodal, so
height can only help the upper half. **H0 and the kill line decide; this does not.**
