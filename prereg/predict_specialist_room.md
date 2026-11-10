# Pre-registration: room for a per-class specialist (direction A, step A0)

Written 11 Nov 2026, before any cache is read by `scripts/specialist_room.py`. Plan: `docs/RESEARCH_ASSESSMENT.md`,
direction A (the guide's question "can you integrate models?"). CPU only; Stage C keeps the GPU.

## 1. Question

Keep SegEarth-OV3 (frozen SAM 3) for the open vocabulary and let a public specialist model decide ONE class (fields,
buildings, roads, water, trees). Before any specialist is installed: **how much land-cover mIoU could that add, and
how good would the specialist have to be on our tiles?** If even a good specialist buys little, direction A stops here.

## 2. What is already known (so that nothing here is presented as a discovery)

- SAM 3's per-class IoU at settings A and C is in the fair-eval records and in `results/pointbudget/SCORECARD.md`,
  which I have read. The own-class part of a specialist's gain is therefore close to arithmetic:
  (specialist IoU − SAM 3 IoU) / number of land-cover classes. I expect O1 to pass for that reason.
- **What is not known, and what this run measures:** the effect on the *other* classes when one class is taken out of
  SAM 3's argmax (pixels SAM 3 wrongly gave to the class go to its second choice; pixels of the class that SAM 3 gave
  to others are taken back), and from that the specialist quality needed for a +2.0 gain, per class and dataset.

## 3. Closed results that predict failure, and why this step is still run

1. Cross-dataset student: evidence trained elsewhere added nothing on LoveDA, even with hindsight.
2. Per-class head fusion was null; per-tile switching failed although its ceiling was real.
3. On DLRSD the calibration tiles could not tell that the student alone was better.
4. Scores of different models are not comparable without labels (label-free calibration is closed).
5. The error analysis leaves little room for building and road specialists.

Five results, so the rule in CLAUDE.md applies. What is different: A0 costs minutes of CPU and runs no model; it
cannot confirm direction A, only close it or size it. Results 1–4 bear on step A1 (do real specialists deliver the
quality, with no fitted parameter), not on the room. Result 5 is tested directly (O3). **A pass here is a ceiling and
supports no claim.**

## 4. Design

- Pipeline SegEarth-OV3; datasets LoveDA, Potsdam, Vaihingen, UAVid, DLRSD; the three recorded fair-eval draws
  (`results/fair/<ds>_SegEarth-OV3.json`), recorded evaluation tiles and grid.
- **Bases.** A: published threshold. C: the record's per-class scale and thresholds of that draw (200 calibration
  tiles). **C is the primary base**: a specialist must add to what the labels already give.
- **Composition rule (nothing fitted).** Where the specialist says "c", the pixel is c. Elsewhere class c is removed
  from SAM 3's argmax and the segmentor's rule decides among the remaining classes.
- **Simulated specialist of quality q** (its IoU for class c on our tiles and our label definition): it misses a
  fraction a = (1 − q)/(1 + q) of the class's pixels and marks the same number of pixels of other classes as c,
  uniformly at random among labelled pixels. Expected confusion matrices are computed exactly; nothing is sampled.
  q = 0.50 … 1.00 in steps of 0.01; tables at 0.60, 0.70, 0.80, 0.90, 1.00. **Primary q = 0.80.**
- Also reported (descriptive): recall-only (the specialist only adds the class's missed pixels) and precision-only
  (it only removes SAM 3's false positives); own-class and other-class IoU changes; "IoU needed" (lowest q with gain
  ≥ +2.0) and break-even q, for every land-cover class.
- **Specialist classes** (concepts for which public specialists are plausible; existence and quality are step A1's
  business, after the papers are read): building (`building`, `buildings`), road (`road`), water (`water`), field
  (`agricultural`, `field`), tree (`forest`, `tree`, `trees`). Predictions use these only; tables show all classes.
- Metric: land-cover (real-class) mIoU gain over the base, mean of three draws; 95% scene bootstrap (1000 resamples,
  paired, as in the point-budget run). Full mIoU is not tabulated per cell; the catch-all is never a specialist class.

## 5. Gates (hard stops)

- SELF: `python scripts/specialist_room.py selftest` prints `SPECIALIST-ROOM-SELFTEST PASS` (synthetic: counts equal
  an independent implementation of the rule; expected confusion equals 300 sampled specialists; scoring end to end).
- V0: each draw reproduces the recorded tile digests.
- G-A, G-C: land-cover mIoU of bases A and C within 0.005 of the record, every draw.
- G-ev: every labelled pixel is counted once per base. G-ex: the exclusion never assigns the excluded class.

## 6. Predictions (bars fixed now)

| | prediction | bar |
|---|---|---|
| O1 ⭐ kill line | a specialist of IoU 0.80 for one specialist class adds ≥ +2.0 land-cover over base C, scene interval above 0 | on ≥ 2 of 5 datasets |
| O2 | on LoveDA, the field class (`agricultural`) has the largest gain at IoU 0.80 among the specialist classes | yes / no |
| O3 | building and road: gain at IoU 0.80 over base C is below +1.0 | on ≥ 4 of 5 datasets, for each of the two |
| O4 | a perfect specialist does not lower the mean IoU of the other land-cover classes | in ≥ 80% of specialist cells |

The +2.0 bar is step A1's stop bar from the assessment. IoU 0.80 is my choice of "a good specialist"; I have not read
any specialist's reported accuracy, so it is not a claim about any model.

**My expectation, stated so it can be wrong:** O1 passes (LoveDA, Potsdam `tree`, DLRSD `field`), mostly by the
arithmetic of §2. O2 fails: the records show `forest` lower than `agricultural` at C, so a tree specialist has more
room on LoveDA than the field specialist I named in the assessment. O3 holds. O4 holds.

## 7. Branches

- **O1 ✅:** step A1 may be pre-registered: public specialists as released, on our evaluation tiles, each compared with
  the "IoU needed" column of this scorecard. Only classes whose needed IoU a real specialist can plausibly exceed on
  *our* label definition go forward. Every specialist paper is read before it is named.
- **O1 ⛔:** direction A is closed before any specialist is run.
- O2 ⛔: the assessment's sentence that fields have the most room is corrected in the report.

## 8. Limits (stated in advance)

- Uniform false positives are a neutral error model. Real specialists err at boundaries and on look-alike classes, so
  the other-class effects of a real model can be worse or better than simulated.
- q is the IoU on our tiles under our label definition. A released model's own definition (e.g. cropland parcels vs
  LoveDA `agricultural`) is not modelled and may be the larger obstacle.
- One pipeline; label noise in the benchmarks bounds any real specialist below 1.00.
- No annotation, runtime or memory cost is measured here: no second model is run.

## 9. Files

`scripts/specialist_room.py` (selftest, run, score) · `scripts/run_specialist_room.sh` ·
outputs `~/fable_outputs/specialist` · scorecard `results/specialist/SCORECARD.md`, `specialist.json`.
