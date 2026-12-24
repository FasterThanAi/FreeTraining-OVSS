# Response to the 17 Dec review (papers/final_paper/01_dec_main.pdf, 01_supplement.pdf) — step 1 (text and release)

Every review claim was checked against the source before any change. "Done" items are in commit after `de0bd74`.

| review item | checked | action |
|---|---|---|
| LoveDA 5-tile textual-inversion interval −5.53 [−7.01, −4.11] (main) vs [−6.81, −4.11] (supplement) | real; cause: two scripts drew different scene-bootstrap resamples (`heo_audit.py` its own seed, `revision_cpu.py` Stage B's); no code fault | main now uses the supplement's source (`\rvTIVLoveCI`, Stage B resamples, as every other interval); a scan of both PDFs found no other cross-document interval conflict |
| supplement cites "Eq. (4)" for fusion | real | `Eq.~(\ref{M-eq:fuse})` |
| stale supplement overview pointers (S17, S12) | real | overview rewritten with `\ref` to every section |
| "five label-free substitutes gain at most +1.02" | real; Table S16 has the tree specialist at +8.44 on Potsdam | contribution bullet and Sec. VII now give the largest single gain (`\eqTreeAddPots`) and say all stay below 25 tiles |
| "Five runs were added" | count true for the first review, later runs unlisted | sentence now names the second-review runs |
| LoRA 5/200 missing from the released benchmark | real | `bench_score.py` exports LR at n5/n200 (30 arrays added, 0 changed); BASELINES regenerated; README coverage line updated; arm notes no longer say "25 tiles" in the 5/200 tables |
| cost table lacks adapted arms | real | FT, FTE, LR, FTS/FTES, LRS, FSA rows added from generated macros |
| "labels are necessary" too broad | fair | Sec. IV scoped to the estimators tested; contribution (4) the same; the 0.05 target stated as in THRESHOLD_LAW_RESULTS (bias of 0.05 costs up to a tenth of a point) |
| "zero-label" reference | fair | defined as a published-setting reference (no labels in our runs; thresholds and words set per benchmark by its authors) |
| Eq. (2) search details | fair | exact procedure from `argmax_reorder.fit_scale` / `prompt_stageb`: 11 log-spaced values, coordinate ascent in fixed order, ≤ 3 passes, strict improvement, geometric-mean renormalisation, 40,000 sampled labelled pixels per tile, thresholds refitted on the same pixels; local optimum |
| "adapt more of the model" causal | fair | contribution (2) now says the order mixes where and how much is adapted |
| missing literature | true | read 17 Dec (abstract pages, some full text) and cited: ProxyCLIP, CorrCLIP, Trident, Annotation-free SegEarth-OV (AlignEarth), Pi-Seg, OVEarth-Bench; protocol table `tab:s_protocol` (protocols, not scores) |
| OpenEarthMap 44.17 vs 46.69 | consistent, easy to misread | Setting sentence explains the two evaluation populations |
| DLRSD all-class = land-cover | consistent | stated in the supplement overview |

Not done in step 1 (need GPU or the authors): more training seeds; ConceptBank at equal labels; a second region-held-out
dataset; resolution-matched FSS-SAM3; the public release (archive, DOI, checksums) is the authors' decision; venue template.

## Second review of the same day (02_dec_main.pdf), remaining text items
| item | checked | action |
|---|---|---|
| "three networks" (cost table) vs two half-set networks (main text) | real: a fused arm trains two networks; the third is the separate network-alone arm | cost rows and caption corrected |
| supplement S14 still claims labels are needed in general and gives 0.05 without its evidence | real | S14 now defines the curve error (`agreement_calibration.curve_error`: pixel-weighted mean absolute difference of q over pooled score bins) and the measured tolerance (±0.05 bias costs ≤ 0.08 mIoU over seven caches, ±0.10 ≤ 0.31; THRESHOLD_LAW_RESULTS R3), scoped to the tested estimators |
| README file table omits LR at n5/n200 | real (coverage line was fixed, table row was not) | row updated |
