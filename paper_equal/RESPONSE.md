# Response to the external review of the 9-page draft (14 Nov 2026)

Each point is answered with what we checked, what we ran (pre-registered), what changed in the paper, and what is
still open. Numbers are copied from generated files: `results/revision_cpu/SCORECARD.md` (CPU checks, 12 of 12
predictions held), `results/fusion_ext/SCORECARD.md` (parts U and K), `results/label_curve/SCORECARD.md` (GPU runs,
when finished). Plan: `docs/REVISION_PLAN.md`.

Status legend: **done** (in the paper and supplement), **running** (pre-registered, GPU), **open** (stated as a
limitation, with the reason).

---

## W1. Spatial leakage between labelled and evaluation tiles — done (LoveDA region run: prediction failed)

- **What we found in our own records.** Potsdam: the labelled pool comes from 2 of the 14 orthophotos, evaluation
  from the other 12 (scene-disjoint). Vaihingen and UAVid: pool from the official training split, evaluation from the
  validation split (other areas / other sequences). DLRSD: each image is its own scene. **LoveDA: the reviewer is
  right.** Its tiles carry no scene identity; our id-based groups are not spatial, and on the reassembled layout 36%
  of evaluation tiles touch a labelled tile. LoveDA was in effect a random tile split.
- **What we ran.** (R1, CPU, pre-registered) every LoveDA comparison re-scored on evaluation tiles that touch no
  labelled tile, and on tiles whose 4×4 spatial block holds no labelled tile. Fused − tuned at 25 tiles:
  +5.53 [+4.41, +6.60] on all tiles, **+5.22 [+4.11, +6.36] on clean tiles**; at 200: +12.09 → +11.83. No LoveDA
  gain of size ≥ 1 changes sign.
- **(G3, GPU, scored 15 Nov) labels from one connected LoveDA region, evaluation on the others: our prediction
  failed (X1 ⛔, X2 ⛔).** Fused − tuned at 25 tiles −1.80 [−2.72, −0.85] (200: −1.09); no use beats zero labels
  (tuned −1.61, fused −3.41, network alone −20.32). Each region is entirely rural or urban; on evaluation tiles of the
  labelled domain fused − tuned is still −1.01 at 25 (descriptive, `scripts/region_domain.py`). The reviewer's concern
  is therefore right in a stronger form than leakage: on LoveDA the lead needs labels spread over the area being
  mapped. Potsdam (labels from 2 of 14 orthophotos) keeps its lead.
- **Paper.** Sec. III states the split per dataset and that LoveDA is a random tile split; Sec. V-C "Is the 25-tile
  lead real?" (now also "Labels from one region of LoveDA"); abstract, introduction, recommendation 3 and conclusion
  qualified ("labelled tiles spread over the area to be mapped"); supplement S1 and S4; Limitations "LoveDA's split";
  "Predictions that failed".

## W2. Open vocabulary under fusion — done

- **What we ran.** (Part U, pre-registered before the review) 200 labelled tiles with a fixed third of the classes
  never labelled; the networks ignore those pixels and the fit never sees them. The reviewer's B/C/D grid (75%/50%
  labelled) was not run; our unit is 67% labelled, evaluated on both the labelled and the unlabelled classes.
- **Result.** The plain fused rule erases unlabelled classes (−19.5 to −76.6 IoU). The pre-registered neutral rule
  keeps them on 4 of 5 datasets (LoveDA +0.71, Potsdam −0.48, Vaihingen −0.34, DLRSD +2.68) while labelled classes
  gain +7.2 to +9.9. **UAVid fails** (−9.39). Diagnosis (descriptive): `tree` is labelled, its near-synonym
  `vegetation` is not; 89% of tree pixels go to vegetation, tree IoU 56.4 → 1.6. DLRSD shows the same, smaller
  (`trees` → `field`).
- **Paper.** Sec. V "Classes that were never labelled" (rewritten), supplement S6, Limitations.
- **Open.** The 50%-labelled split. At 25 tiles (part V, second round, point 2) the near-synonym failure is UAVid-only
  and a gated rule, named after it, removes it.
- **Added after the fine-tuning results (3 Dec).** The same question for fine-tuned SAM 3, at 200 tiles (scope,
  negatives, anchor; `SCORECARD_scope.md`, `SCORECARD_neg.md`, `SCORECARD_anchor.md`) and at 25 tiles
  (`SCORECARD_anchor25.md`). At 25 tiles fine-tuning lowers the never-labelled classes on 4 of 5 datasets (−4.16 to
  −10.91 IoU; Potsdam +0.23). Deferral to the zero-label model wins back 0.97-1.08 of that loss (no retraining). The
  anchor raises H over the plain fine-tune on 4 of 4 but beats the best known repair only on UAVid (Q2 ⛔), and ties
  the zero-label model on DLRSD (Q4 ⛔, −0.09). Paper: Sec. V-C "At 25 tiles", supplement Tables S20-S21.

## W3. The catch-all sentence — done (it was wrong)

- The reviewer's argument is correct: moving a wrongly labelled pixel to the catch-all removes a false positive and
  raises that class's IoU (this is how a threshold helps). Our sentence "cannot be raised by sending more pixels to
  the catch-all" was false and is removed.
- **What we ran.** (R2) coverage of every arm; risk–coverage curves; the tuned model shifted to the fused model's
  coverage. At 25 tiles the fused model labels **more** pixels than the tuned model on all 5 datasets; at matched
  coverage it leads by +2.08 to +6.40 (all intervals above 0); even the hindsight-best shift leaves tuned +1.44 to
  +4.75 behind. All-class mIoU with intervals is in S2.
- **Paper.** Sec. III metric paragraph rewritten (coverage defined); Sec. V-C; supplement S3 (figure and table).

## W4. Statistical robustness — done (more draws: not run)

- **What we ran.** (R3) an interval and the spread over draws for every cell of Table II, both metrics (S2); a
  two-level bootstrap over draws and scenes (fused − tuned at 25 stays above 0 on 5 of 5; LoveDA widest,
  [+0.28, +9.78]); fused > tuned at 25 on 15 of 15 dataset-draws; a paired interval for the textual-inversion
  comparison (it had none).
- **Done (part D, 22 Nov).** Seven more annotation draws at 25 tiles (ten in all): fused − tuned two-level interval
  above 0 on 5 of 5 (LoveDA +4.41 [+2.44, +6.39], Potsdam +4.98, Vaihingen +4.73, UAVid +1.96, DLRSD +3.18); fused
  ahead on 48 of 50 dataset-draws; the 10-draw mean inside the 3-draw interval on 5 of 5 (D1–D3 ✅). Main text
  Sec. V-C "The draws", supplement S12.

## W5. Textual inversion below its published support budget — done (ten support tiles run, 22 Nov)

- Ten support tiles per class do not fit our 16 GB card without changing the authors' code, which we ran unchanged.
  The paper now says "in the configuration we could run" everywhere the comparison appears (abstract, introduction,
  results, conclusion) and keeps the limitation.
- Paired intervals for (fused gain − TI gain) at 25 tiles: LoveDA +6.31 [+4.84, +7.65], Potsdam +2.32
  [+1.48, +3.19], Vaihingen +1.41 [+0.69, +2.19].
- **Done (G2).** Two more support draws per cell at 25 tiles: TI gain stays within 1.0 of the recorded draw (T1 ✅);
  fused gain − TI gain over three support draws +5.59 / +2.27 / +1.54, intervals above 0 (T2 ✅).
- **Done (T10).** Ten support tiles per class, its published setting, by keeping encoded support images in CPU
  memory and splitting each gradient step into chunks (both checked by gates, see round 2 §1). Ten − five: LoveDA
  +2.65, Potsdam +0.60, Vaihingen +0.62 (T3 ✅); fused gain − TI gain with ten: +4.66 [+3.66, +5.65], +1.88
  [+1.11, +2.68], +0.89 [+0.23, +1.60] (T4 ⭐ ✅); smaller than with five (T5 ✅). The qualification "in the
  configuration we could run" is replaced by "at its published setting".

## W6. Equal tiles ≠ equal effort — done (time: open)

- **What we ran.** (R4) labelled pixels, labelled share, scenes, classes present and classes per tile, per budget.
  A LoveDA tile is 1.05 M pixels on the label grid, a DLRSD tile 0.07 M; 25 DLRSD tiles contain 13.7 of 17 classes on
  average. The order of the uses at 25 tiles is the same on the dataset with the most labelled pixels (LoveDA,
  25.7 M) and the fewest (DLRSD, 1.6 M).
- **Paper.** Sec. V-C, supplement S5, Limitations "Tiles as the unit of labels".
- **Open.** Annotation time (we have no annotators); point labels remain simulated.

## W7. Reproducibility — done

- Supplement S9 lists what is released: every pre-registration (committed before its run, amendments dated inside),
  scripts with CPU self-tests, generated scorecards and records (tile lists and seeds inside), and the macro
  generators that write every number in the paper. An anonymised copy of the repository goes with the submission.

## W8. One foundation-model pipeline — done (part K, 14 Nov)

- (Part K, pre-registered before the review) the 25-tile comparison repeated on SegEarth-OV (CLIP), same tiles,
  networks retrained from Stage C's seeds (gate: they reproduce Stage C's fused SAM 3 within 0.93). K1–K5 all ✅
  (`results/fusion_ext/SCORECARD.md`).
- Fused − tuned on CLIP: LoveDA +10.43, Potsdam +14.73, Vaihingen +28.17, UAVid +20.38, DLRSD +4.46 (all intervals
  above 0), larger than on SAM 3 on 5 of 5.
- **What it does not show:** on CLIP the fused model is within about a point of the network alone on four datasets
  and −8.09 below it on DLRSD; the gain there is the network's. Fused SAM 3 beats fused CLIP on 4 of 5 (+3.49 to
  +6.21), not on LoveDA (−1.19 [−2.16, −0.15]).
- **Paper.** Sec. V-C paragraph "Another foundation model"; abstract clause; Limitations "One foundation model for
  most arms" (learned words and textual inversion were not run on CLIP); supplement S9 (Table S9). Example maps
  chosen by rule (median and 10th-percentile tile) in supplement S10.

## W9. The 22-step audit — done

- Supplement S8 is the full table, generated from the same records as the separate audit: every step's older →
  newer method, the step at published settings on our tiles, the label value (LEV) with its nested interval over
  10 calibration draws, the bracketing budgets, and the equal-budget difference. 17 of 22 steps within 200 tiles,
  median 5.

## Extra suggestions

- **Budgets 5, 10, 15, 25, 50, 100, 200 (Experiment C)** — done (G1): fused − tuned interval above 0 at 50 and 100
  on 5 of 5 (L1 ⭐ ✅), at 15 on 4 of 5 (L2 ✅; DLRSD −0.50 n.s.), within 2.0 of the best arm at every intermediate
  budget (L3 ✅), monotone (L6 ✅). Figure 3 now has seven budgets; supplement S12. Descriptive: the α fit is fragile
  at small budgets (LoveDA draw 1 at 25 tiles: two tied α values give 49.6 vs 52.7; the rerun chose the other one, so
  its 3-draw LoveDA lead is +4.55 against Stage C's +5.53). Stated in Sec. V-B and Limitations.
- **Full-pool network at deployment** — done (G1), **failed as a suggestion** (L4 ⛔): at 200 tiles FD − FS is
  above 0 only on DLRSD (+2.40); at 25 it adds +0.32 to +0.71 (L5 ✅). The two halves stay the rule; listed under
  "Predictions that failed".
- **Experiment B (unseen scenes)** — Potsdam, Vaihingen and UAVid already evaluate on other scenes; LoveDA region
  run is G3.
- **Citations.** SAM 3 is now cited as ICLR 2026 (proceedings page checked). M2C: we found no MICCAI 2026 record, so
  it stays an arXiv citation until the proceedings page is seen. SegEarth-OV3's author list matches arXiv
  2512.08730v2. Added (read before citing): Tsai et al. (few-shot SAM 3 with box support, natural images), Bai and
  Ni (training-free few-shot RS segmentation on SAM 3 entities, includes Potsdam and Vaihingen), Dabaja and Celik
  (SAM 3 box exemplars on aerial detection and instance segmentation). We did not run them; Limitations says so.
- **Positioning.** "What we do not claim" now says: an empirical study, no new method, and no claim that fusion
  beats every few-shot use of SAM 3.

## What we did not change, and why

- The scores in the review (7.4/10 etc.) are the reviewer's own judgement; nothing to answer.
- Algorithmic novelty: we agree it is limited and say so; the contribution is the controlled comparison.

---

# Second round (review of the revised draft, 14 Nov 2026)

Pre-registration: `prereg/predict_revision_gpu2.md` (parts V, T10, D), in the same GPU queue as
`prereg/predict_revision_gpu.md`.

## 1. Textual inversion below its published configuration — done (T10 and G2 scored, 22 Nov)

- The qualification "in the configuration we could run" is now in the abstract, the introduction, the results and the
  conclusion.
- Why ten support tiles did not fit: the authors' trainer keeps every encoded support image (eight dihedral variants)
  and the negative pool on the GPU. Part T10 keeps these encoded features in CPU memory and moves each step's batch
  to the GPU; the values are copied, not changed. Gate first: with five support tiles the offloaded run must
  reproduce the record (within 0.5). Then ten support tiles at 25 labelled tiles, three support seeds, three
  datasets. If ten still do not fit, the part stops and is reported as infeasible on this card.
- G2: five support tiles with two more support seeds.
- Predictions: ten > five (T3); fused still ahead with ten, averaged over three seeds (T4 ⭐); the margin shrinks (T5).
- **Outcome (15 Nov): the gate failed, so T10 was not run** (`results/label_curve/T10_GATE.md`). With offloading and
  five support tiles: LoveDA +0.33, Potsdam **+0.71**, Vaihingen +0.13 against the record (limit 0.5). T3–T5 are not
  scored. We do not know whether Potsdam's +0.71 is offloading or ordinary run-to-run variation (no rerun noise was
  measured). The paper's Limitations now say that the ten-tile run was attempted and stopped at its gate; the
  qualification "in the configuration we could run" stays.
- **Re-opened (amendment A1, 15 Nov).** Two plain reruns of the unchanged code differ from the record by up to 1.66;
  the support fits before training equal the record (the copy is exact). Gate G-off′ (within max(0.5, rerun noise))
  passed on 3 of 3. The ten-tile run then needed chunked gradient steps; gate G-chunk stopped it (12% vs a 2% limit).
  Cause (amendment A3): the authors' code trains in bf16, whose rounding depends on batch shape; in true fp32 the
  chunked and one-batch gradients agree within 3.3e-4 and their own bf16 step is 0.3–12% off fp32. Gate G-chunk′
  (fp32) passed; the run finished 22 Nov. T1–T5 all ✅ (W5 above). Paper: Sec. V-D, Limitations, supplement S7.

## 2. Unlabelled classes only at 200 tiles — done (part V; V1 ✅ V2 ⛔ V3 ⛔ V4 ⛔ V5 ✅ V6 ✅)

- Part V repeats the test at 25 tiles (the recommended budget) with part U's unit, and adds a near-synonym unit chosen
  by a fixed rule before training: on the labelled pools, the class that absorbs most of another class's pixels under
  the zero-label model is left unlabelled (LoveDA agricultural/barren, Potsdam grass/tree, Vaihingen tree/grass, UAVid
  vegetation/tree, DLRSD buildings/mobile home). It also tests one new rule, named before the run: an unlabelled
  class keeps a pixel only where the zero-network reference also gives it that class (gated rule). Part U's 200-tile
  verdict is not revisited. Scorecard `results/unseen25/SCORECARD.md`.
- **Third unit (a third of the classes unlabelled), neutral rule − reference.** Unlabelled classes kept on 4 of 5
  (LoveDA +1.67, Potsdam −0.58, Vaihingen −0.22, DLRSD −0.14; UAVid −8.21) (V1 ✅). Labelled classes gain on LoveDA,
  Potsdam, Vaihingen (+5.03 to +7.38) but **lose on UAVid (−12.26) and DLRSD (−3.70)** (V2 ⛔, V3 ⛔).
- **Near-synonym unit.** The failure is **not** general (V4 ⛔, predicted to hold): under the neutral rule the
  partner gains on LoveDA (+13.57), Potsdam (+2.39) and Vaihingen (+3.13), and collapses only on UAVid (tree −35.72).
- **Gated rule.** Partner and held class both ≥ −1.0 on 4 of 5 (V5 ✅; UAVid partner −0.26); LoveDA's held class
  `agricultural` −1.19 [−1.93, −0.54] fails it. Over all real classes the gated model is above the reference on 5 of 5
  in the near-synonym unit (+1.09 to +5.16) and on 3 of 5 in the third unit (UAVid −0.15, DLRSD −0.56, intervals
  contain 0). V6 ✅: gated ≥ neutral − 0.5 on 4 of 5 (LoveDA −0.61).
- **Limits (descriptive, `scripts/v_diag.py`).** DLRSD's partner `mobile home` has IoU 0.0 under the reference in all
  draws, so V4/V5 test nothing there for the partner. The fit set α = 0 in 3 of 30 unit-dataset-draws (every rule then
  equals the reference).
- **Paper.** Sec. V "Classes that were never labelled" (new paragraph "At 25 tiles, with a second rule"),
  recommendation 3 (use the gated rule; label near-synonyms together), Limitations, "Predictions that failed",
  conclusion; supplement S6 (Table S7).

## 3. Generalisation beyond SAM 3 — done (part K)

- K1 ✅ on 5 of 5: on the CLIP pipeline fused − tuned at 25 tiles is +4.46 to +28.17, every interval above 0. The
  paper reports both pipelines (pre-registered branch), and says plainly that on CLIP the network does most of the
  work and that LoveDA's fused CLIP model is slightly ahead of fused SAM 3. See W8 above.

## 4. Three draws — done (part D, D1–D3 ✅; W4 above)

- Part D adds draws 3–9 of the audit's ten calibration draws (rebuilt and checked against the recorded digests),
  so the 25-tile comparison rests on ten independent annotation draws per dataset. UAVid's pool is the same 200
  training frames in every draw; its draws differ in which 25 are labelled.
- Table V's caption now points to the supplement's Table S2, which gives the interval and the spread over draws of
  every cell in both metrics.

## 5. Supplement and repository — supplement ready; repository needs the authors' decision

- `paper_equal/supplement.tex` (7 pages) is built and must be uploaded with the paper.
- A permanent link needs a decision by the authors: the repository is the team's; for a double-blind venue an
  anonymised mirror of a release branch, and for the camera-ready a public release with an archived DOI.

# Added after the second round (22 Nov 2026)

- **CPR-SAM3 (a label-free 2026 method, released code, unpublished manuscript)** on the same tiles
  (`prereg/predict_audit_wave2.md` amendment A1, arm E; `results/audit_wave2/SCORECARD.md`). CPR − zero-label
  +1.59 / +2.22 / +2.31 (Vaihingen / Potsdam / LoveDA); fused(25) − CPR +4.92 / +8.04 / +1.45, intervals above 0
  (E1 ⭐ ✅); price of CPR in labelled tiles 5 / 5 / 25. With the same 200 labelled tiles for both (thresholds and scales for SegEarth-OV3, the
  choice of output family for CPR) its lead over SegEarth-OV3 survives on 0 of 3. Paper: Sec. V-D paragraph "A label-free 2026 method", abstract, introduction, conclusion; supplement S13.
- **Correction found during this pass:** the paper said "with α = 0 this is arm 2 exactly". It is the same rule
  refitted on the fusion code's own pixel sample (10,000 vs 40,000 per tile), so at 5–10 tiles the two can differ by
  fitting noise (DLRSD at 10 tiles, α = 0 on every draw: −1.28). Corrected in Sec. IV and V-B;
  `results/label_curve/ALPHA0_NOTE.md`.
