# Pre-registration: a released tree-cover specialist against SAM 3 (direction A, step A1, tree first)

Written 11 Nov 2026, before the specialist is downloaded or run on any of our tiles. Follows
`prereg/predict_specialist_room.md` (A0, O1 ✅). GPU, about 1–2 hours, only after Stage C prints `ALL_DONE`.

## 1. Question

Das and Saha (ICML 2026 GlobalSouthML Workshop; read in full) route a query to a class specialist whenever the class
is known, on the premise that the specialist is better. They test each specialist on its own training dataset
against OWLv2. **Does that premise hold for a released specialist outside its training data, against SegEarth-OV3,
inside a multi-class map?** A0 gave the bar: the specialist's IoU on our tiles must exceed SAM 3's own.

## 2. The specialist (paper main text read in full, pp. 1–10; supplement not read)

Veitch-Michaelis et al., "OAM-TCD: A globally diverse dataset of high-resolution tree cover maps", arXiv 2407.11743.
- Released model `restor/tcd-segformer-mit-b5`: binary tree / no tree, RGB, trained on 1024-px crops at 10 cm/px.
- Reported: holdout IoU 0.876; against a LIDAR canopy model over Zurich, IoU 0.791 (their out-of-domain test).
- Its model card warns that other resolutions "may not be reliable" and that shrubs are a known false positive.
- Loaded with `transformers` in the existing conda env `rs`. Nothing is installed; `segov3` is not touched.

Why tree first: A0 found the most room there (IoU needed for +2.0 over C: LoveDA `forest` 0.53, Potsdam `tree` 0.65,
Vaihingen 0.81, UAVid 0.84, DLRSD `trees` 0.98). No field specialist exists for our 0.3 m RGB tiles; building, road
and water specialists with out-of-domain evidence are not yet identified.

## 3. Closed results that predict failure, and what is different

1. Cross-dataset student (5,127 tiles) added nothing on LoveDA. **This predicts failure on LoveDA**: OAM-TCD is a
   training set of similar size from other imagery.
2. Per-class head fusion null; 3. DLRSD calibration could not choose between models; 4. scores of different models
   are not comparable without labels.
Different here: one class, a model trained only for it, and a rule with no fitted parameter (the specialist's own
argmax). The run is cheap, and a failure is itself the measured answer to §1. Results 3 and 4 are why the primary
arm fits nothing.

## 4. Design

- Datasets and classes: LoveDA `forest`, Potsdam `tree`, Vaihingen `tree`, UAVid `tree`, DLRSD `trees`.
- Tiles: the recorded evaluation tiles of fair-eval draw 0; bases A and C of that draw (as in A0).
- **Input policies (both run; R is primary):**
  - R: the image is resampled so that one pixel is 10 cm (Potsdam 5 cm → ×0.5; Vaihingen 9 cm → ×0.9; LoveDA and
    DLRSD 30 cm → ×3), predicted in 1024-px windows, and the tree probability is resampled to the cache grid.
    UAVid has no single ground sampling distance (oblique video): R = N there.
  - N: native pixels, as a user would run the released model without knowing the resolution.
  - Vaihingen is infrared-red-green; the model is fed the same three channels SAM 3 is. Stated in advance as a
    mismatch.
- **Arms.** Z (primary, zero target labels): specialist says tree where its tree probability ≥ 0.5; composition by
  A0's rule (specialist pixels are tree; elsewhere tree is removed from SAM 3's argmax). H (ceiling): the same with
  the specialist's threshold chosen with hindsight on the evaluation tiles for the best land-cover mIoU.
- Metrics: specialist tree IoU on our labels; land-cover (real-class) and full mIoU of the composition minus the
  base, both reported; per-class table; 95% scene bootstrap as in A0.
- Cost table: seconds per tile, peak GPU memory, forward passes per tile, for R and N.

## 5. Gates (hard stops)

- SELF: CPU self-test of the composition and resampling code with a synthetic specialist (prints `PASS`).
- G-A, G-C: bases reproduce the record's land-cover mIoU within 0.005.
- G-grid: every specialist map has exactly the cache tile's grid shape; every labelled pixel is counted once.
- G-det: the same tile predicted twice gives the same map.
- G-id: feeding the ground-truth tree mask as "specialist" reproduces A0's perfect-specialist gain for draw 0.

## 6. Predictions (bars fixed now; policy R, base C unless stated)

| | prediction | bar |
|---|---|---|
| T1 ⭐ kill line | ceiling H adds ≥ +2.0 land-cover, scene interval above 0 | on ≥ 2 of 5 datasets |
| T2 | zero-label arm Z adds ≥ +2.0 land-cover, scene interval above 0 | on ≥ 2 of 5 |
| T3 | the published premise: the specialist's tree IoU (threshold 0.5) exceeds SAM 3's tree IoU at base C | on ≥ 3 of 5 |
| T4 | resolution matters: specialist IoU under R exceeds N by ≥ 5 IoU points | on ≥ 2 of Potsdam, LoveDA, DLRSD |
| T5 | A0's error model is usable: Z's measured gain is within 1.0 of A0's simulated gain at the specialist's measured IoU | on ≥ 4 of 5 |
| T6 | safety: Z does not lose more than 1.0 land-cover | on 5 of 5 |

**My expectation, stated so it can be wrong:** T3 fails (the specialist wins on Potsdam and perhaps LoveDA only;
Vaihingen's bands, UAVid's oblique view and DLRSD's resolution go to SAM 3). T1 is a coin flip (Potsdam yes; LoveDA
depends on whether `forest` and tree cover mean the same thing). T2 fails. T4 holds. T5 fails (real errors sit on
look-alike classes, not uniformly). T6 fails: deferring by class name hurts on at least one dataset.

## 7. Branches

- **T1 ✅ and T2 ✅:** a deferral rule is worth building: pre-register the label curve (decide per class at 5 / 25
  tiles whether to defer) and the search for building / road / water specialists.
- **T1 ✅, T2 ⛔:** the specialist has value only with target labels to set its threshold; it joins the equal-label
  comparison as one more arm. No zero-label method claim.
- **T1 ⛔:** direction A is closed for the only specialist with room. The paper reports the measured answer to §1.
- T3 and T6 are reported either way: they are the test of the published premise.

## 8. Limits (stated in advance)

One specialist, one class, one draw. Label definitions differ (`forest` land versus tree cover; shrubs). The model
was released for 10 cm RGB; three of our five datasets are outside that. Licence: the model card lists training
imagery that is partly CC BY-NC; this is research use.

## 9. Files (script and runner are committed with their self-test before the run)

`scripts/specialist_tree.py` · `scripts/run_specialist_tree.sh` · outputs `~/fable_outputs/a1_tree` ·
scorecard `results/specialist_tree/SCORECARD.md`.

## Amendment A1 (11 Nov 2026, before the specialist is downloaded or any tile is predicted)

- Environment: `procsam3` (torch 2.4.1, transformers 4.46.3), not `rs`. `rs` has transformers 5.15, which refuses its
  own torch 2.3.1. Nothing is installed in either. No design change.
- Arm H's hindsight threshold is searched on 0.05, 0.10, …, 0.95, by the point estimate of land-cover mIoU.
- The probability map is stored as one byte; "≥ 0.5" is byte ≥ 128.
- Self-tests: `specialist_tree.py selftest` (segov3) and `selftest-predict` (procsam3, fake model). Both pass.
