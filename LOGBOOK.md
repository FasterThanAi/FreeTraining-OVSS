# Logbook

## 2026-10-17 (night) — direction G pilot: closed

G0 44.16 exact; G1 stopped at 75 vs my expected 73 (my counting error, fixed by amendment A1 on file names
only). P0 ⛔: S 6.37 vs null p95 6.81, p 0.269. Null median spread 6.06 → per-region OEM scores are mostly
tile noise; ≤ ~2 points of true region sd. Closed per the prereg. GEO_RESULTS.md.

## 2026-10-17 (late) — new direction G: geographic disparity

Proposed label-free height/NDVI priors first, then found HEIGHT_PRIOR_RESULTS.md (3 Oct): already
tried, label-free version refuted. CLAUDE.md did not list it or six other results files; index added.
Searched prior art: no per-region evaluation of training-free OV RS segmentation exists; PPI for RS area
estimation does (arXiv 2407.13659), so that alternative was dropped. Wrote geo_pilot.py. **The synthetic
gate caught a confound before real data**: raw per-region IoU flags class mix alone 100% of the time;
direct standardisation fixes it (FP 0.03, class-mix 0.00, power 1.00). Pre-registered P0/P1/P2.

## 2026-10-17 (evening) — direction B phase 2: P2b fails, B narrows

Re-cached 50 CLIP-family method×dataset cells hist-only (~5.5 h). Every one reproduced its fair-eval mIoU to 0.01.
P2b 7/26 = 27% < 33% ⛔; P8 ⛔ (paired DEFF 3.1–6.6 within one backbone); P4 ⛔ narrowly (1.77); P6 4/5 ⛔.
Survives: 7 of 26 tile-significant steps lose significance at the scene unit; UAVid val cannot resolve the
lineage. Branch → reporting recommendation. **Broke:** three launch failures before it ran (my `<...>`
placeholders parsed as redirects; committing before the results dir existed), and the scorer printed the
phase-1 branch on a phase-2 run. Fixed: UAVid paths default from the fair record; `resolve_phase2_status.sh`
reports state and only commits when finished; scorer applies the phase-2 branch table.

## 2026-10-17 — direction B phase 1 (benchmark resolvability)

Prereg `0b8be61` → code `f516828` → workstation run → results `adab6c5`. All gates passed. DEFF 3–8 on
every grouped benchmark; branch "P1 and P2 hold", but P2's 3 cells are the audit pairs because the CLIP
caches were deleted by `run_fair_eval.sh` (KEEP=0). @RESOLVABILITY_RESULTS.md. Phase 2 pre-registered:
hist-only re-cache of the CLIP lineage, headline P2b on new cells only. Lesson: KEEP=0 cost a phase.

## 2026-10-17 — direction A kill test (certified maps)

Prereg `d147962` → code `046eeda` → run on the workstation (JOBS=4, CPU). UAVid first stopped on a
runner bug (config split on `|`, which its exclude regex contains); fixed to `;`, rerun alone.
Result: partial branch; P2 P3 P4 P7 hold, P1 P5 P6 fail. Pixel pooling invalid, tile-level
certificates valid and tight everywhere → no RS-specific novelty, direction A closed.
@CERTIFIED_MAPS_RESULTS.md. Lesson: "certified" must mean "keeps something" — vacuous
certificates counted as valid in my rated rule.

## 2026-09-23 → 10-17 — catch-up entry (the logbook fell behind; details live in the results files)

Dated summary of what ran since the last entry. Every number here is quoted from the file named
beside it; read that file before quoting anything.

- **23–25 Sep — threshold law, review prep.** Local-precision condition `q = IoU/(1+IoU)` holds on 6/7
  caches; label-free curve closed (needs ±0.05, best 0.111). @THRESHOLD_LAW_RESULTS.md,
  @HOW_THE_FIT_WORKS.md. ConInfer-Potsdam lever 2 +1.77 ± 0.12 (CLIP is not a null).
- **25 Sep — Vaihingen** reproduced 60.76 / 60.8; lever 1 +2.02 ± 0.89, lever 2 not readable; train→val
  verified 63.02. @VAIHINGEN_RESULTS.md.
- **26 Sep — vocabulary calibration = scale; error ceilings.** @VOCAB_CALIBRATION_RESULTS.md,
  @ERROR_CEILINGS_RESULTS.md.
- **30 Sep — tile context** +4.20 Potsdam / +2.79 Vaihingen, no labels; controls say it is the true
  neighbourhood; adds to the levers (Potsdam 65.79, Vaihingen 64.90, eval.py). Prototype head not
  verified end to end. @CONTEXT_PADDING_RESULTS.md, @PROTO_HEAD_RESULTS.md.
- **3 Oct — click calibration, label-free vocabulary, pairwise prompt check: all closed.**
  ProC-SAM3 reproduced; its land-cover edge absorbed by equal calibration. @AUDIT_PROCSAM3_RESULTS.md.
- **4 Oct — ConInfer vs SegEarth-OV audit**: no challenger keeps a land-cover lead. @AUDIT_CONINFER_RESULTS.md.
- **6 Oct — label-shift transfer and cross-model agreement: closed.** @LABEL_SHIFT_RESULTS.md, @AGREEMENT_RESULTS.md.
- **7–10 Oct — 200-tile student beats calibrated SAM 3; fusion beats both; break-even budgets; adaptive
  fusion closed; UAVid student.** E2E verified (Potsdam 69.61, Vaihingen 72.49, LoveDA 60.60). @STUDENT_RESULTS.md.
- **12 Oct — cross-dataset student fails; reframing to a realistic evaluation.** @prereg/predict_crossdata_student.md,
  @prereg/predict_realistic_eval.md.
- **13 Oct — realistic eval phases 1–2 + residual check**: ranking survives equal calibration on 4/4;
  published CLIP table reproduced 12/12 cells with the residual kept. @prereg/predict_residual_check.md.
- **15 Oct — UAVid realistic eval**: Kendall +0.81 / +1.00, spread halves (R2 met once). Stride bug in
  SAM 3 UAVid caches caught by the gt-digest check, fixed with `scripts/set_cache_stride.py`.
- **15–17 Oct — papers.** `paper_cv4eo/` (realistic evaluation + SALT, WACV kit) and `paper_levers/`
  (levers 1–2 on five datasets + CLIP, tile context on Potsdam/Vaihingen; WACV kit, 7 pp). Every
  number in `paper_levers/` checked against its results file; figures use TrueType fonts.

## 2026-09-22 (Tue, evening) — LoveDA costs us pixel accuracy, and it goes in the paper

**Ran:** `pixel_accuracy.py --preset loveda` — the last gap in a table I had just published,
which had LoveDA missing entirely. ✅ Gate passed on all three rungs, largest disagreement with
`eval.py` **0.02**.

**The result is a negative, and it is the first one this metric has produced:**

| LoveDA, 1469 held-out tiles | mIoU | aAcc | discarded |
|---|---|---|---|
| published τ | 47.64 | **64.07** | 42.90% |
| + per-class τ | 47.66 | **62.51** | 33.47% |
| + per-class scale | 49.03 | **63.70** | 35.05% |
| **total** | **+1.38** | **−0.37** | −7.85 pp |

**The method gains mIoU on LoveDA and costs pixel accuracy.** Three datasets gain on both
(DLRSD +6.79, Potsdam +3.77, UAVid +5.57); this one does not.

**The reading, which is consistent but not established.** LoveDA's `background` is a *scored*
catch-all covering 36.1% of ground truth, and 42.90% of labelled pixels land in it at the
published threshold — the largest in the project. A pixel correctly left there is *correct* for
aAcc. Our fit lowers most LoveDA thresholds and pulls pixels out (discard 42.90% → 33.47%), so
every true-background pixel pulled out is a new error. mIoU divides that cost by seven classes;
aAcc weighs it by pixels.

**✅ Then the per-class table was read, and the hypothesis is confirmed exactly.** `aAcc` is the
pixel-weighted mean of per-class recalls, so it decomposes with no residual: the six real classes
contribute **+3.30** and `background` alone **−3.67**, summing to the measured −0.37 to within
**0.001**. Every real class improves (`water` +15.28, `forest` +14.31); only `agricultural` loses,
by 0.23. `background`'s recall falls **69.69 → 59.55** across **36.17%** of every labelled pixel.

**⭐⭐ And our own reporting rule resolves it.** `WEEK3 §9h` tells other people to report the metric
over the real classes beside the headline. Applying it to pixel accuracy — the share of
*real-class* pixels labelled correctly — LoveDA reads **60.89 → 66.06, +5.16**. So LoveDA is not
the dataset where the method fails to improve the picture; it is a **third** instance of the
catch-all artefact, after OpenEarthMap's `background` inflating mIoU by +22.67 and LoveDA-urban's
deflating it by −3.51. ⭐ **The first two were about mIoU. This one is about pixel accuracy, which
this project had been treating as the artefact-free metric** — it is artefact-free with respect to
*rare* classes, which is a weaker property than we had been assuming.

✅ **An unplanned fifth consistency check fell out of it.** The rung-A column reproduces
`WEEK1 §7.6`'s per-class accuracy table from ten months ago, on a different split through a
different script: building 78.69/78.6, road 70.69/70.5, agricultural 62.10/62.0, barren
53.85/53.9, forest 45.24/44.7, water 55.63/54.7.

⚠️ Still true and still stated: four datasets do not order by catch-all share (UAVid at 16.16%
gains more aAcc than Potsdam at 4.29%), so the *cross-dataset* pattern remains a reading and not
a law. What is established is the *within-LoveDA* decomposition.

⛔ **A second thing the run exposed, and it corrects how we describe the method.** The discarded
share across our own rungs is **42.90% → 33.47% → 35.05%** — *not monotone*. Lever 2 re-discards
1.58 points that lever 1 released, because changing which class wins the argmax also changes
which raw score the threshold reads. **"The method recovers discarded pixels" is too simple**, and
the paper now says so.

**Written straight into the paper rather than left in a results file**, because the pixel-accuracy
table was already there and would otherwise have had a hole exactly where the answer is
unflattering: the table row is italicised, the figure caption names it, the contribution item
names it, and a body paragraph explains it. A reviewer computing aAcc on LoveDA must find it in
our table rather than discover it.

⭐ **One thing that needed no run at all:** UAVid's middle rung was never missing — `eval.py`
measured 79.24 / 79.52 / 84.81 back on 14 Sep and I had simply not made a macro for it. Checking
before running saved a pass.

## 2026-09-22 (Tue, later) — UAVid closes the scene line, and four of six predictions fail

**Ran:** `scene_oracle.py` on the UAVid train cache — 200 real frames, 20 flight sequences,
5 calibration frames per flight. The question was the one thing still open about the scene
result: **is DLRSD's +12.71 a finding, or is DLRSD simply the only dataset we have where the
scene restricts which classes can occur?**

**Predictions were committed first** (`prereg/predict_uavid_palette.md`, `3337682`): a palette
worth +0.5 to +3.0, led by `human`, with the wrong flight's vector costing almost nothing.

**Answer: DLRSD is the only one. M − C = +0.00.**

Not "small". Exactly zero, and the script reports **0.00% of held-out pixels belong to a
suppressed class** — because nothing is suppressed. All seven UAVid classes occur in all twenty
flights, including `human` at 0.19% of pixels.

⭐ **And the oracle closes the loophole.** My first worry was that 5 frames per flight is too thin
to see a palette. Rung P takes the palette from **each tile's own ground truth** — perfect
per-tile knowledge — and is worth **+0.02**. There is nothing to see, not too little data to see
it with.

**So the precondition can now be stated as a property of a dataset rather than a hope:**

| dataset | classes | groups | pixels suppressed | M − C |
|---|---|---|---|---|
| DLRSD | 17 fine | 21 *kinds of place* | 0.45% | **+12.71** |
| UAVid | 7 broad | 20 flights, one city | **0.00%** | **+0.00** |
| Potsdam | 6 broad | 14 source images | 0.00% | **+0.00** |

**A scene-conditioned vocabulary pays if and only if scenes genuinely exclude classes, and six or
seven broad land-cover classes never do.** DLRSD qualifies because its categories are different
*kinds of place* — `beach`, `harbor`, `freeway` — not different instances of the same kind.

**Predictions: UP4 holds, UP1/UP2/UP5 fail, UP3/UP6 are vacuous.**

⛔ **UP5's failure is the useful one.** I argued that 20 flights over one city are not 20 scene
types, so the wrong flight's vector should cost almost nothing (as on Potsdam, −0.26). It costs
**3.39**, while the right one gains **0.39** — an **8.7× asymmetry**. Being wrong hurts far more
than being right helps, which is an argument against deploying per-scene calibration even where
the headline is positive.

⛔ **And the +0.39 is noise, which its own error curve says out loud.** The scene-classifier curve
reads 0% → +0.39, **5% → +0.49**, **10% → +0.45**, 20% → +0.02, 40% → −0.48. Giving 5% of tiles
the *wrong* scene vector beats giving every tile the right one. Rung E can only bound rung G from
below if the scene label carries information; here it does not.

⛔ **The script still printed "⭐ Verdict — per-scene calibration pays (+0.39)".** Sixth time in
this project that a generated verdict has been wrong beside a correct table. Fixed: the verdict
now downgrades to "this is noise, do not deploy it" whenever any point of the error curve reaches
rung G. The tell was visible in the run's own output and I would have missed it if the curve had
not been requested in the same pass.

**Where this leaves the line — closed on every branch:**

- scene-adaptive **calibration**: DLRSD +1.77, Potsdam −2.03, UAVid +0.39 (noise). Three datasets,
  no gate cleared anywhere.
- scene-conditioned **vocabulary**: DLRSD-only, precondition measured on two more datasets with
  their per-tile oracles agreeing.
- what survives for the paper is the **precondition** and the fact that a +14.47 headline was 88%
  a control — both measurement results of the kind this project's other negatives already are.

**Nothing further to measure here.** Written up as `SCENE_ADAPTIVE_RESULTS.md` §9.

## 2026-09-22 (Tue) — the suppression curve, and a prediction of mine that was wrong

**Ran:** `scene_oracle.py --suppress 1e-6,0.1,0.3 --err-rates 0.05,0.2,0.4` on the DLRSD cache,
the last queued experiment in the scene-adaptive line. Two questions in one CPU pass: *how hard*
should an absent class be suppressed, and *how good* does the scene classifier have to be.

**What I expected:** that gentle suppression would win. The `beach` category loses 4 of its 6
ground-truth classes to the palette, so demoting an absent class instead of deleting it should
have let a scene that really does contain it recover it. I wrote that if the curve peaked at 0.1
or 0.3 the rule becomes *"down-weight what the scene is unlikely to contain"*, and that this was
the version worth putting in the paper.

**What happened — the curve is monotone decreasing and my prediction is refuted:**

| absent class scaled to | gain over the dataset-wide vector |
|---|---|
| ×1e-6 (delete) | **+12.71** |
| ×0.1 | +10.50 |
| ×0.3 | +7.45 |

**Why, and it is simple arithmetic.** A scale `f` does not make an absent class harmless; it makes
it win the argmax wherever its score beats the true class's by more than `1/f`. At ×0.3 that is
any margin above 3.3×, and the classes the palette suppresses are precisely the over-firing ones
(`field` fires at 16.39% precision across the whole dataset). They clear that margin often enough
to give back 59% of the benefit. **The rule stays "delete what the scene cannot contain."**

⚠️ **What I can and cannot say about `beach`.** This run reports the pooled figure only, so the
per-category fixed-denominator columns were not recomputed under soft suppression. The honest
statement is that softening is a net loss pooled — not that `beach` is unrepairable. Repairing it
is a *per-class* question (which absent classes are safe to delete), which is a different
experiment from how hard to delete them.

**The second arm is a clean positive, and it corrects a number I published four days ago.** The
scene-classifier error curve:

| classifier error | gain | keeps |
|---|---|---|
| 5% | **+12.59** | 99% |
| 10% | +11.51 | 91% |
| 20% | +7.43 | 58% |
| 40% | **+3.41** | 27% |

A classifier wrong one time in twenty costs **0.12 mIoU**. On a taxonomy whose categories are
`beach`, `harbor` and `freeway`, that is a solved problem — and it is the strongest evidence yet
that the scene-conditioned vocabulary is deployable rather than an oracle.

⛔ **The correction:** §7 of `SCENE_ADAPTIVE_RESULTS.md` linearised a single 10% measurement into
"≈ −0.30 mIoU per 1% of error, vanishing near ~48%". The curve is **convex**, so that rule
predicts +0.71 at 40% error where the measurement is **+3.41**. The extrapolation is withdrawn and
the four measured points replace it. **Fitting a line through one point and quoting where it
crosses zero was the mistake**, and it happened to be pessimistic rather than flattering, which is
why it survived a read-through.

⭐ **One coincidence that prices the two risks against each other:** a 20%-error scene classifier
(+7.43) and ×0.3 suppression (+7.45) cost the same. Both are ways of letting an absent class back
into the argmax, and the method does not care which route it arrives by.

✅ Every other rung reproduced the 22 Sep run to the hundredth (A 37.47 · C 44.59 · G 59.06 ·
M 57.29 · S 33.83 · P 59.22 · O 60.20 · T 52.35), so the two new arms are the only thing that
moved. Written up as `SCENE_ADAPTIVE_RESULTS.md` §8.

## 2026-09-22 (housekeeping) — 47 GB reclaimed, and what it cost us

The workstation disk was at **95% full (386 G of 433 G used, 24 G free)** with a job running, so
we cleared space. Nothing that any recorded number depends on was touched.

**Deleted — the score caches of three CLOSED experiments:**

| folder | size | experiment |
|---|---|---|
| `~/outputs/loveda_heads/cache` | 23 G | lever 3, per-class head fusion |
| `~/outputs/potsdam_heads/cache` | 15 G | same |
| `~/outputs/week3_heads/cache` | 9.3 G | same |

Lever 3 is closed as a null and fully written up (Potsdam +0.04 ± 0.11, LoveDA +0.22 ± 0.21, the
fitted rho per class, and the head-dominance analysis). Only the raw per-tile scores are gone; the
reports, confusion matrices and per-image CSVs beside them were kept, and each folder now carries
a `CACHE_DELETED.md` saying what was removed and how to rebuild it.

**What this costs:** revisiting lever 3 now needs a GPU re-cache (`--cache-heads`). On LoveDA that
meant an 800-tile sample last time, because the full stack is ~97 GB. Accepted — the experiment is
closed on two datasets with bounds.

**Not touched, deliberately:** the caches behind verified numbers (`dlrsd_full`, `potsdam_full`,
`loveda_full_all`, `uavid_train_full`, `coninfer_loveda`, `dlrsd_v2`, `uavid_train_lowveg`), the
Hugging Face cache (the SAM 3 checkpoint is symlinked out of it), `~/weights` (the licence-gated
DINOv3 file), and `~/data`. `conda clean` freed nothing — the environments were built from wheels.

**Next candidates if space is needed again:** `~/outputs/loveda_tta/cache` (12 G, TTA closed),
then the older superseded caches (`loveda_full`, `potsdam`, `week2_tau0.5_instrumented`).

---

## 2026-09-22 (evening) — the check passed, and it also showed the check cannot prove the point

Ran one scene category through the real pipeline: **38.86 against a predicted 38.81**. So the
model really does apply our "switch this class off" setting, exactly as the calculation said.

**But that run also made something clear.** For farmland tiles the report shows 15 of 17 classes
as blank — they simply do not occur there. So the score jumps from 13.40 to 38.86 partly because
it is now an average over **two** classes instead of seventeen. Measured over the same fixed set
of classes, the farmland score actually goes **down** slightly, and for beach tiles it falls a
lot: its word list keeps 2 classes while the images really contain 6, so four classes are deleted.

**Why the dataset-wide number is still +12.71 and this is not a contradiction:** the cost of
removing a word is felt in that scene, but the benefit is felt **everywhere else** — `field` stops
being guessed in harbour and beach images, which raises `field`'s accuracy measured across the
whole dataset. Looking at one scene at a time can only see the cost.

**Two fixes follow.** Stop deleting a class outright and merely demote it (now an option), and
re-tune the thresholds after restricting the word list — under the restricted list `field` is
right 97% of the time it fires but still finds only 38% of the farmland, because its threshold was
set when it had competition.

---

## 2026-09-22 (later) — the two risks are small, and an old metric bug tried again

**Risk 1, the word list comes from only 19 images per scene type.** A perfect list, taken from
each image itself, would be worth +14.63; ours is worth +12.71 — so **87% of the best possible**,
and only **0.45%** of pixels belong to a class we wrongly switch off.

**Risk 2, we must know the scene type.** With a scene classifier that is **wrong one time in
ten**, the gain is +11.51 instead of +14.47 — it keeps 80%. Roughly 0.3 mIoU lost per 1% of
classifier error, so it would take a nearly coin-flip classifier to erase it.

**Then the deployment step nearly produced a fake number.** Per scene category it reported
`agricultural` 13.40 → 38.81. About half of that is not real: our score averages over classes,
and a class we stop predicting **drops out of the average entirely** instead of scoring zero. So
the score goes up because we removed the classes we were failing on. **This is the same bug that
once reported +17.01 where the truth was +8.65**, arriving inside the experiment about not
predicting absent classes.

The per-category report now also averages both settings over the same fixed set of classes. The
dataset-wide +12.71 was never affected — pooled over all 1701 images every class still has real
pixels, so nothing drops out.

---

## 2026-09-22 — the "adapt per scene" idea, priced before building it

We have always used **one** setting for a whole dataset. The long-standing plan was to adapt it
per scene. Before writing that, we measured what it could possibly be worth.

**DLRSD looked spectacular: 44.59 → 59.06 (+14.47)** when each of the 21 scene types gets its own
setting. **Then the control explained it.** Keeping the single global setting and merely
**switching off the classes that cannot appear in that kind of scene** gives **+12.71** — 88% of
it. So the gain is not "better tuning per scene", it is **"do not offer words that cannot apply
here"**. Tuning per scene is only the remaining +1.77.

**And on Potsdam the same idea LOSES 2.03.** There every group contains all six classes, so there
is nothing to switch off, and fitting on 14 images per group is simply worse than fitting on 196.
Giving a tile the *wrong* group's setting costs only 0.26 more than the right one — the per-group
settings there carry no real information.

**What this means:**
- **Adapting the calibration per scene: closed.** +1.77 on one dataset, −2.03 on the other.
- **Restricting the word list per scene: big, where the dataset allows it.** +12.71 on DLRSD,
  +0.00 on Potsdam. It also makes inference *cheaper*, since a word we don't ask about is a
  model run we don't pay for.
- ⭐ It repairs `water`, the one class our own method hurts (45.94 → 82.08).

**Not proven yet, and I added the checks:** it needs to know the scene type, and giving it the
wrong one costs 10.75 — so a scene classifier's mistakes could wipe the gain out. The script can
now simulate a classifier that is wrong x% of the time, and can also compare against a perfect
word list taken from each image itself.

---

## 2026-09-18 (night) — the knob range, on all four datasets: wider is not better

Ran the wider knob range on the last two datasets. Both reproduced their old numbers first, so
the comparisons are fair.

| dataset | old range 0.40–2.50 | wider range 0.10–10 |
|---|---|---|
| DLRSD | +5.84 | **+6.88** |
| Potsdam | +4.86 | **+5.52** |
| **LoveDA** | **+1.16 ± 0.19** | **+0.97 ± 0.75** ⛔ |
| UAVid | +5.89 ± 1.51 | +5.65 ± 1.77 |

**So widening helps two datasets and hurts two.** On LoveDA it is clearly worse: the gain drops
and the spread across splits grows four times, with the fitted knobs jumping 145% between
splits — the fit is no longer finding the same rule twice. By our own rule that result does not
pass.

**Why:** more freedom only pays when a class was being held back hard — DLRSD's `mobile home`
needed about 100 times, Potsdam's `tree` needed 6. When the old limits were roughly right, the
extra freedom just adds noise.

**Decision: our method keeps the original 0.40–2.50 range.** Every checked number uses it, and
it is the only setting that passes on all four datasets. The wider range becomes an extra
table in the paper: this setting is worth anywhere from −0.19 to +1.04 mIoU depending on the
dataset, and nobody else reports it at all.

Also fixed a small nuisance: when a class sat at the edge, the report told you to re-run at
0.10–10 even when that was already the range you used.

---

## 2026-09-18 (later) — Potsdam checked too, and the two datasets disagree

Ran the wider knob range through the real pipeline on Potsdam: **63.82**, against a predicted
63.84, every class within 0.20. The old checked number was 63.27, so the wider range is worth
**+0.55** here, on the same 1816 test images.

**The interesting part is the comparison with DLRSD.** Both gained mIoU from the wider range,
but they paid very differently:

| | mIoU | pixel accuracy |
|---|---|---|
| DLRSD | +1.10 | **−2.13** |
| Potsdam | +0.55 | **−0.28** |

On DLRSD the wider range chases small classes (mobile home, tanks, ship) and takes the pixels
from big ones (buildings, water). On Potsdam it simply lets `tree` reach the value it wanted
(4.3, where the old limit was 2.5), and almost nothing is lost.

**So widening is not a free upgrade** — it is a trade, and how good the trade is depends on
the dataset. That sentence is worth more to the paper than either number.

⚠️ One thing not to quote: on Potsdam the catch-all class `clutter` came out at 9.9, right at
the new limit. The fit is not told to care about that class at all, so that number means
nothing.

---

## 2026-09-18 — the wider knobs, checked in the real pipeline, and a warning

**DLRSD, run through `eval.py`:** the wider knob range gives **45.52** against a predicted
45.52, every class within 0.20. So the prediction was right.

**But look at what it trades.** Against the checked 44.42 run:

| | old range | wide range |
|---|---|---|
| mIoU (average over the 17 classes) | 44.42 | **45.52** |
| pixel accuracy (all pixels) | 65.79 | **63.66** |

Four small classes (mobile home, tanks, ship, sand — together 7% of the pixels) gain 34 IoU
between them. `buildings`, `water` and `pavement`, which are 39% of the pixels, pay for it:
−9.4, −9.0 and −2.8. **mIoU counts every class once, so it likes the trade. Pixel accuracy
counts pixels, so it does not.** We keep **44.42** as our DLRSD number and report 45.52 as
"what happens if you widen a setting nobody ever reports".

**Potsdam is the opposite, and it is good news.** The same widening lifts lever 2 from
**+4.86 to +5.52**, no class hits the edge of the new range, and **no class pays**: `tree`
+23.4 and `car` +6.2 (both were being held back by the old limits), everything else still
improving. Potsdam's recorded number was simply too low.

**What this means overall:** the allowed knob range is a real setting that changes results,
and its effect differs per dataset. LoveDA and UAVid still use the old narrow range, and
their knobs also sit at its edges, so their numbers are probably a little low too.

---

## 2026-09-17 (evening) — letting the knobs turn further: +5.84 → +6.88

The knobs (lever 2) had only been allowed to go from 0.40 to 2.50. On DLRSD two classes
were stuck at the top of that range, so we let them go from 0.10 to 10 and ran it again
(11 hours, CPU only). Everything else identical.

**Result:** lever 2's gain goes from **+5.84 to +6.88**, all 5 splits positive. The old
range reproduced +5.84 exactly first, so nothing else changed.

**Where the extra came from:** almost all of it is **`mobile home`**, which we had called
"dead" — 0.00 IoU no matter what. Allowed a big enough knob (about **100 times** louder
than `buildings`), it reaches **about 14 IoU**. The price: `buildings` drops 4.41 IoU,
because mobile homes look like buildings and now win those arguments.

**Two of my four predictions were wrong.** I predicted the gain would change by less than
0.5 and that `mobile home` would stay under 5 IoU. Both failed, because I believed
`mobile home` was impossible to fix. It was not: the model sees it, it was just losing
every pixel to `buildings`. (`chaparral` really is different — still 0, and there a
better word, `shrubs`, is what helped.)

**Careful:** the extra +1.04 from widening is 4 of 5 splits, not clean enough to call
established. The checked number stays **44.42** until the wider setting is run through
the real pipeline. And the other datasets used the same narrow range, so their lever-2
gains may be a bit low too.

---

## 2026-09-17 (later) — pixel accuracy: why the threshold step does not raise it

Measured plain pixel accuracy (the % of all pixels labelled correctly) on the same held-out
tiles `eval.py` used, from the cache. `scripts/pixel_accuracy.py`,
`fig_pixel_accuracy.py`, `fig_pixel_maps.py`. **Checked against `eval.py` first:** mIoU within
0.06 on every step for both datasets, and DLRSD's pixel accuracy within 0.06 (59.00 vs 58.94)
and 0.01 (65.79 vs 65.78).

| pixel accuracy | A baseline | B + per-class τ | C + per-class scale |
|---|---|---|---|
| DLRSD | 59.00 | **58.51** (−0.49) | **65.79** (+6.79 total) |
| Potsdam | 76.99 | **76.98** (−0.01) | **80.76** (+3.77 total) |

**Lever 1 does not raise pixel accuracy, and on DLRSD it cannot.** In simple words: lever 1
only decides whether to KEEP or DISCARD the label the model already picked. A discarded
pixel on DLRSD always counts as wrong. So:
- making a class's threshold STRICTER turns right pixels into wrong ones, and wrong pixels
  into... still wrong. Pixel accuracy can only go down.
- making it LOOSER can only bring pixels back, so accuracy can only go up.

The fit made most thresholds stricter (discarded pixels **5.88% → 12.78%**), because it was
fitted to raise **mIoU**, and mIoU rewards removing wrong guesses: every false `airplane`
removed raises `airplane`'s IoU, while pixel accuracy does not care. That is why mIoU rises
**+1.77** while pixel accuracy falls **0.49**. Visible per class: under step B a class's
accuracy moves ONLY with its own threshold, and it falls for `water` 75.6→61.2, `airplane`
97.7→84.9 (precision 59→85, which is the point), `field` 47.8→36.7, `tanks` 45.4→25.5.

**Lever 2 is where pixel accuracy comes from** (DLRSD +7.28, Potsdam +3.78), because it
changes WHICH class wins a pixel, so a wrong pixel can become a right one. Biggest per-class
gains: DLRSD `grass` +26.5, `bare soil` +22.6, `court` +21.1; Potsdam `tree` +28.1.
⚠️ Per-class accuracy is recall: `water` −18.3 is real harm (IoU also falls), `airplane`
−12.8 is intended.

⭐ **Not a defect, a choice of metric.** If pixel accuracy were the goal on DLRSD the best
threshold would be zero for every class — never discard — which is not what the paper
optimises. Say plainly in the paper: lever 1 trades accuracy for precision; lever 2 raises both.

---

## 2026-09-17 — the corrected vocabulary, confirmed by the real pipeline

Ran the corrected words through the actual evaluation, not just the cache. It landed within
0.07 of the prediction on all three steps: **38.98 → 40.49 → 46.12**.

**The clean result:** our two adjustments add **+7.15** with the original words and
**+7.14** with the corrected ones. The better words add **+1.71** before our method and
**+1.70** after it. **The two simply stack.** On the earlier drone dataset, fixing one word
made most of our method redundant; here they fix different things. So the idea that "better
words and our method are substitutes" was true once and is not a general rule.

**Underneath, it is more mixed.** The better word for fields helped tennis courts a lot at
first — but our method had already fixed tennis courts, so that part disappeared. The field
class itself kept a gain our method never reached. And the trees-versus-shrubs fight that the
new word started, our method settled back to a draw.

**A correction I owed:** I had said the best published score on this dataset was 26.31. That
is the best among methods that, like ours, use no training. The same table lists **trained**
methods up to **45.64**. Leaving that out made us look further ahead than we are. It is now in
the notes.


## 2026-09-16 — the vocabulary test, where most of the predictions were wrong

We suspected three of DLRSD's seventeen words. Two classes scored **zero** however we
tuned things — `chaparral` and `mobile home` — and `field` was the worst-behaved word in
the set. So we wrote down what we expected, committed it, and then changed exactly three
words: `chaparral`→`shrubs`, `mobile home`→`trailer`, `field`→`crop field`.

**Score rose 37.89 → 39.58. Four of our six predictions were wrong.**

**The one thing that worked perfectly was the control.** Each class is scored by its own
separate pass, so the fourteen words we did *not* touch should produce byte-for-byte
identical numbers. They did — **560 checked, 0 different.** That matters: it means
anything else that moved, moved because classes compete with each other, not because we
accidentally changed the model.

**And what moved was not what we renamed.** `crop field` improved itself by 7.8 points —
but it handed **23.9 points to three classes we never touched**: baseball courts, bare
soil and grass. The old word "field" had been stealing their pixels. ⭐ **Three quarters
of the benefit of fixing one word landed on other words entirely.** That is a better
lesson than the score: a bad prompt does not just fail, it takes territory from its
neighbours.

**One fix made things worse.** `shrubs` does work where `chaparral` did nothing — but it
then steals from `trees`, and loses more than it gains. **A word the model understands
better is not automatically a word that helps.**

**And one word could not be fixed at all.** `trailer` still scores essentially zero. The
model isn't confused about the word — it is confused about the picture, because mobile
homes look like buildings. We saw exactly this on Potsdam months ago, where renaming a
class changed its recall by literally nothing. **Renaming cannot fix seeing.**

**The most useful failure.** We hoped the bad words explained why this dataset throws
away more pixels than our theory predicted. Fixing them closed about a tenth of that gap,
and the number of pictures destroyed outright went *up*, from 22 to 29. **So the words
were not the cause.** That means our own theory has a real limit, and we now know it
isn't something a better vocabulary can paper over.

**A prediction I wrote badly.** One of the six said the untouched classes would not move —
and gave, as its reason, that they could only move through competition between classes.
Those are contradictory. The reason was right and the prediction was wrong, and the data
shows competition is the dominant effect. Third time in this project I have written a
test that could not measure what it claimed to.


## 2026-09-15 — DLRSD is the fifth dataset, and the one that cannot be argued with

**In one line:** a dataset with **no background class at all**, where our method takes
**37.27 → 44.42** on tiles it never calibrated on, and the pipeline reproduced the
cached prediction to **0.03**.

**Why this dataset was worth running.** Three times now a reviewer could have said
*"your gain is just the model getting better at the leftover class"* — on OpenEarthMap
110% of a +2.28 was `background`, on ConInfer a third of +2.51 was, and Potsdam's own
published score is dragged down 8.18 points by `clutter`. **DLRSD has no leftover
class.** All 17 are real things — airplane, dock, grass, ship — and every one of its
137,625,600 pixels carries one. So that objection is gone by construction, not by
argument. That was the point, and it worked.

**The clearest number of the day.** Tuning the single confidence threshold *perfectly*,
with the answers in hand, is worth **+0.04**. Giving each class its own threshold is
worth **+2.99**. Seventy-five times more, for the same kind of effort. And LoveDA's
figure for the same thing is also +0.04 — two very different datasets agreeing that the
threshold's *level* was never the problem, its *shape* was.

**What went wrong, twice, and what it teaches.** The code assumes every dataset has a
"none of the above" class. DLRSD does not, so the code picked the first class on the
list — `airplane` — and started throwing every uncertain pixel into it. The first time
this happened the program crashed, which was lucky. The second time it did **not**
crash: it produced two complete, sensible-looking tables that were entirely wrong. The
warning that would have caught it was printed at the top of a two-minute run and
scrolled away. **A warning at the start of a long job is not a safeguard**, so it is now
a hard stop that refuses to run, and the cache records where discarded pixels go instead
of leaving it to be guessed.

**A default I got wrong and a guard that now prevents it.** The deployment script's
vocabulary setting defaults to LoveDA's. Left alone, DLRSD would have been scored
against seven wrong class names with no crash and a complete table. It now refuses when
the prompt count disagrees with the data.

**Three of seven predictions failed, and the failures are the useful part.**
- We predicted the smallest residual yet, because DLRSD has no leftover class to absorb
  pixels. **We got the second largest.** So the rule linking "size of the leftover
  class" to "how much gets thrown away" — which held on three datasets and was
  confirmed by a prediction on Potsdam — **does not hold at the extreme.** That is a
  limit on our own explanation, found because the prediction was written down first.
- The go/no-go gate I wrote turned out to measure nothing: the same statistic reads
  anywhere from 2.31 to 5.41 depending on which of three equivalent runs you read.
  **Recorded as a badly designed test, not quietly relaxed**, because relaxing a bar
  after seeing the number is exactly what writing it down beforehand is meant to stop.

**Two words that do not work.** `chaparral` and `mobile home` score **zero** — not low,
zero. They never win a single pixel, and neither of our two techniques can rescue them:
the fit pushes `mobile home` as hard as the search allows and it still reaches 0.29.
That is a ninth of the whole score sitting idle because of two words we chose. ⛔ **We
are not changing them now** — the wording was committed in writing before any of this
ran, and editing a prompt because a result disappointed is the thing that
pre-registration exists to prevent. If we test it, it is a separate experiment with its
own prediction filed first.

**Looking at all 2100 pictures, not just the score.** Rendering every tile
side-by-side showed 769 of them get *worse* under our method, which is a fair thing to
be alarmed by. Counting them settles nothing, though: what matters is whether the wins
are bigger, and they are — each win averages 1.6x larger than each loss, so the winning
side outweighs the losing side **2.21 to 1**. The typical tile barely moves at all
(+0.07). The method leaves most scenes alone and acts hard on a few, which is what it
is supposed to do.

**And the browse found two different problems wearing the same disguise.** Farm scenes
lose 6.7 points across a quarter of their tiles; car parks lose 1.5 across nine tenths
of theirs. As averages they look similar. They are not the same thing at all: the farm
scenes are a handful of images being *destroyed* by one bad word (`field`, our worst
prompt by every measure, and 18 of the 22 tiles our method wipes out completely), while
the car parks are *every* image being nudged down slightly because one number tuned for
2100 pictures is slightly wrong for the ones that really are mostly pavement. The first
is fixable. **The second is the honest price of having a single setting for a whole
dataset, and it goes in the limitations.**

**Most of the harm is throwing pixels away, not labelling them wrong** — 11.1 million
against 4.7 million. That is why overall pixel accuracy still climbs nearly 7 points
despite the 769: the pixels being discarded were mostly wrong already.

**A mistake in my own analysis, and the fifth of this exact kind.** My script judged
"is the damage concentrated?" by counting how many losing tiles each scene type had. By
that measure farm scenes were 3.4% of the losses and it declared the damage evenly
spread. But counting tiles treats a tile that lost 60 points the same as one that lost
0.1. By *size* of damage, that one scene type carries about a fifth of it. Table right,
conclusion wrong — again.

**Something I had backwards, caught by measuring.** On the previous dataset, frames from
the same flight had to be kept together in a fold or the method scored itself on
near-duplicates. DLRSD has 21 obvious groups, so I said do the same. **The data says the
opposite**: three of its classes exist in only one group each, so keeping groups
together would leave those classes with nothing to learn from — and the guaranteed
failure would have looked like our method's fault. **Which correction to apply is a
property of the dataset, not a habit.**


One entry per working day: **what was tried, what broke, what the number was**
(`ROADMAP.md`, "Weekly rhythm"). Newest first.

The point of this file is week 12. When the results section needs "which config gave 47.2", this
should answer it with a `grep` instead of an archaeology session.

> ⚠️ **Entries before 28 Aug were reconstructed from git history and the results files on
> 28 Aug 2026, not written contemporaneously.** They are accurate as to dates, commits and
> numbers, but they record what landed rather than what the day felt like. Every entry from
> 28 Aug onward is written the same day.

---

## 2026-09-14 (Sun) — UAVid added as a fourth dataset. Three traps, each of which produced a good-looking WRONG number first.

**Plain-language summary, because the results files are dense.** Today we added a fourth dataset
(UAVid — drone video of city streets) and got the method working on it end to end. The final
number is **56.86 → 57.92 mIoU (+1.06)**, verified by the real evaluation pipeline. Getting
there needed three bugs found and fixed, and **every one of them produced a plausible, quotable,
wrong answer before it was caught**. That is the story of the day.

### What we were trying to do

The method is: instead of one confidence threshold for all classes, fit **one threshold per
class** on a small set of labelled images. It already works on LoveDA, Potsdam and ConInfer.
UAVid is a fourth test — and a different kind of imagery (low-altitude drone video, not
satellite), so it is a real test rather than a repetition.

### Trap 1 — the program ran out of GPU memory, and my first fix did nothing at all

UAVid pictures are **3840×2160**, about **8× bigger** than the satellite tiles we had been using.
The program crashed with "out of memory".

My first fix was to tell the data loader to shrink the images. **It changed nothing** — the
failure came back byte-for-byte identical, asking for exactly the same 2.63 GB. That identical
number was the clue: *if shrinking the input eight times doesn't move the memory, the input isn't
being used.*

And it wasn't. Deep in the model code (`segearthov3_segmentor.py:404`), the program **throws away
the picture the data loader hands it and re-opens the original file from disk**. So no amount of
shrinking in the loader could ever matter.

⭐ **The real fix costs nothing**, and that is the interesting part: the model resizes every input
to **1008×1008** internally anyway, and its main output layer is **288×288**. Feeding it a 4K
picture was paying for detail the model throws away in its first step. Shrinking to 1008 first
(`max_side`) made it fit, and later measurement showed it costs about **half a point** — going
*up* to 1344 gained +0.43, so if anything we are being slightly conservative.

### The baseline, and an honest unknown

**56.86**, where the paper we compare against reports **54.7**. We are **2.16 higher**, and
**I cannot explain why.** Same code, same config file, same word list, same thresholds. Their
config points at a folder with no published labels, and their release contains no document saying
how they prepared the data. **We report both numbers and move on** — the same thing we do for
ConInfer, where our reproduction is 2.34 *below* theirs.

**The labels were checked and are perfect**: every one of 597,196,800 pixels maps to a real class,
none discarded. The pixel count even decomposes exactly as 40 pictures at 3840×2160 plus 30 at
4096×2160 — UAVid ships two widths, and the arithmetic closing to the pixel is much stronger
evidence than "it looks right".

### Trap 2 — the first good result was measuring the model against copies of its own study material

The standard test is: fit the thresholds on part of the data, score on the rest. That gave
**+1.05, positive in all 5 of 5 splits** — a clean-looking win.

**It was wrong.** UAVid's 70 validation pictures are **7 drone flights of 10 consecutive video
frames**. Frame 3 and frame 4 of the same flight are nearly the same picture. Splitting at the
picture level put near-duplicates of the test pictures into the study set.

Fixed by splitting at the **flight** level, so a whole flight is either studied or tested, never
both. **The honest number is +0.51, and it is no longer significant.**
⭐ **The leak was worth +0.54 mIoU and flipped two of the five splits.** The giveaway had been
visible: the contaminated version claimed the method needed only **10 labelled pictures**, where
every other dataset needs 25–200. That "too good" number was the leak talking. Clean, 10 pictures
gives **−0.19**.

### Trap 3 — 400 of the 600 "training" pictures were flipped and shifted copies

We then needed more data, so we prepared UAVid's training split: **600 pictures**. But UAVid
officially has only 200 labelled training pictures. Reading the filenames explained it:

    200 shifted…   ← augmented copies
    200 flipped…   ← augmented copies
    180 file##-#   ← 18 flights × 10
     10 file-#     ←  1 flight  × 10
     10 ######     ←  1 flight  × 10   = 200 real pictures, 20 flights

An image and its own **mirror** sitting on opposite sides of a test is not "similar data" — it is
**literally the same pixels**. Excluded them (`--exclude-re`), leaving the 200 real pictures from
20 flights.

### A storage problem, and the insight that solved it

Saving the model's per-pixel output for 200 of these 4K pictures needed **35 GB**; we had 13 GB.
⭐ But the model only ever saw a 1008-wide picture — the program then *blows its output back up*
to 4K before saving. **We were spending gigabytes storing an enlargement of something smaller.**
Saving every 4th pixel (`--cache-stride 4`) is **16× less disk** and was measured to cost
**0.01 mIoU** (55.49 against 55.48). Reported numbers are still computed at full resolution, so
the safety check is unaffected.

### The results

- **Lever 1 (per-class thresholds), properly split: +1.34 ± 0.39, positive in 5 of 5.**
  This is *better* than LoveDA's +1.18 ± 0.45, the dataset the method was built on. And it is the
  only dataset so far where **no class gets worse**.
- **The gain is one class.** `human` — people seen from a drone — improves **+6.47**. The model is
  right **79%** of the time it says "person" but only finds **18%** of them, so it is being far
  too cautious; its best threshold turns out to be **zero**. `human` is **0.19% of the pixels**
  but a seventh of the score, so fixing it moves the headline a lot.
- **The thresholds TRANSFER.** Fitted on the 200 training pictures and applied unchanged to the
  70 validation pictures: **+1.03**, which is **71%** of what a cheating oracle could get.
  - A single *global* threshold fitted the same way gives only **+0.12**, so the per-class part
    is **89%** of the gain.
  - Shuffling *which class gets which threshold* makes it **−3.08**, and **0 of 200 shuffles**
    matched the real assignment. So what carries across is the specific per-class pattern.
  - **25 pictures from 3 flights already give +0.81.**
- ⭐ **This gives the project a rule it did not have.** The standing advice was "calibrate on the
  distribution you will evaluate on" with no way to check in advance. The **discard rate** — the
  share of pixels the model refuses to label — needs **no ground truth at all**, and across four
  split pairs it orders the outcome: UAVid train/val differ by 1.01× → **+1.03**; LoveDA's differ
  by 2.04× → −0.12; LoveDA's city/countryside differ by 2.1× → −0.40 and −1.11.
  ⚠️ Four points, two datasets, mixed protocols — a consistent **ordering, not a law**.
- ✅ **Verified by the real pipeline**, not just by arithmetic: `eval.py` reports **57.92** where
  the cached calculation predicted **57.90**. Fourth dataset to validate that shortcut.

### What I got wrong today, on the record

1. **Told the user to add a `Resize`** that could not work, costing one wasted GPU run.
2. **Forgot to `git push`** after committing, so the workstation pulled nothing.
3. **Printed a group count of `438`** from a one-liner I wrote against the wrong filename pattern.
   It was meaningless and I said so rather than letting it stand.
4. **Wrote "41% of the ceiling" where the arithmetic is 59%** — typed instead of computed. Fixed
   in its own commit.
5. **Predicted `car` would be the class that fails to transfer** (it is the only class whose
   discard rate moves between the splits, 28.92% vs 22.73%). It came back at **+0.07**, neutral.
   ⛔ **The per-class discard gap did not predict which class fails.** The loser is `road`
   (−0.68), which is fragile in *every* protocol tried.
6. **Prescribed a 24-minute LoveDA re-run** to re-check a change that a six-line diff already
   proved was dead code. Withdrawn — GPU time is the scarce resource here.

### Files

`UAVID_RESULTS.md` §1–§15 · `CLAUDE.md` (UAVid section) · `scripts/tau_transfer.py` +
`test_tau_transfer.py` · `max_side` in `reference/segearthov3_segmentor.py` +
`test_max_side.py` · `--cache-stride` in `measure_discard_rate.py` + `test_cache_stride.py` ·
`--group-re` / `--exclude-re` in `tau_cv.py` / `tau_oracle.py` / `metric_report.py` +
`test_group_folds.py`. 13 commits.

---

## 2026-09-13 (Sat) — I diagnosed the sliding-window loss wrongly, and the run caught it

**@SLIDING_WINDOW_RESULTS.md §2a.** I concluded the per-crop presence gate *caused* sliding
window's −3.85 and wrote it into the paper. That predicts loosening the gate recovers it.
**Tested: `max` 39.86 (−3.67), `global` 39.05 (−4.48). It does the opposite.**

⭐⭐ **Precision collapses as the gate loosens** — 68.1 → 58.2 → 56.7, `building` 77.0 → 49.4 —
**while recall barely moves. The per-crop gate was suppressing FALSE predictions, not valid ones.**
So the loss is not resolution-minus-gate: crops cost scene context, every head degrades, and the
gate partly rescues it.

⭐⭐ **A second job for presence gating, not previously identified:** beyond suppressing
`background` (§9.2b), it suppresses classes **outside the current field of view** — worth 3.67–4.48
mIoU. Fourth measurement showing loosening this gate costs more than it returns.
⚠️ Half the diagnosis survives: `water` recovers 37.16 → 44.33 (50.2%) under the global gate and is
the only class that improves.

⛔ **I advised against this run and was overruled. Running it was correct** — it caught a wrong
mechanism on its way into the paper. Record on "this should work": **0 for 5**. Paper,
CLAUDE.md and the results file all corrected. **Stopping here; the next work is writing.**

## 2026-09-13 (Sat) — sliding window costs 3.85, and WEEK1 had it wrong for a month

**@SLIDING_WINDOW_RESULTS.md.** WEEK1_RESULTS claimed in three places that the eval path runs
sliding-window inference. It never has — `slide_crop` defaults to 0 and instrumentation reports
`views per tile: [1]` across 2816 tiles. One of the three drew a conclusion from it that was the
opposite of the truth. All three corrected.

**Tested it: 47.38 → 43.53, −3.85.** W1 predicted a rise above +1.0. ⛔ Refuted.

⭐⭐ **And the mechanism is the presence gate, a third time.** mPrecision **+1.1**, mRecall
**−4.7** — tighter gate, not sharper features. `S_pres` is per view, so a class absent from a crop
is vetoed there. `water` **−14.28 IoU on −16.1 recall while precision rises**; `background` recall
**+12.9**, so the discard rate went UP (W2 refuted too). ⛔ W5 was backwards — I predicted per-crop
presence would be more informative; it vetoes instead.

⭐ The branch table named the mechanism before the run. Worth it for three reasons: it forecloses
"why not multi-scale?" with a number, it is the most nearly causal of the three presence-gate
demonstrations, and it shows the baseline's whole-image choice is correct and non-obvious.

⛔ **Not running the obvious follow-up** (global S_pres on crop-level scores) — fourth attempt at
the same family after three nulls, inference-time not methodological, and weeks from the freeze.

## 2026-09-12 (Fri) — lever 5 run and null; the experimental programme closes

**@AFFINE_RESULTS.md.** I closed the decision-side family after lever 4 by asserting it was
"exhausted by construction". That skipped **vector scaling** (`w_c·s_c + b_c`), which the
calibration literature puts next. Run: **−0.07 ± 0.18, 2/5 folds.** ⭐ The family is now closed by
**measurement**, which is the stronger statement, and it is the row a reviewer who knows Guo et al.
would ask for. ⚠️ Third lever running I predicted as a small positive and got a null.

⭐ **N3 held exactly and explains it:** `background` is the only negative bias (−0.12) against
+0.00…+0.08 for every real class — one statement, *suppress the catch-all where scores are small*.
⭐⭐ And WEEK1 §7.7 already says why that is worth nothing: background assignments are **94% the τ
rule, 6% argmax wins**, so `b` addresses 6% of the mechanism and lever 2 already reorders it.

**`freeze_selection.py`.** Should `road`/`agricultural` keep the published τ? ⛔ No — the hand-named
arm *loses* 0.07, the honest inner-CV rule loses 0.07, and ⭐⭐ **choosing on the evaluation fold is
worth only +0.08.** The question closes by an **upper bound**, not another failed rule. Rung B
lands at +1.18, reproducing §9b, so the per-class fit is not overfitting.

**@DISCARD_AFTER_RESULTS.md §3a.** Recovery replicates on Potsdam: 4.69% → 3.64%, **64.0%** correct.
⚠️ The 1.73 contrast stays labelled LoveDA — Potsdam's published τ is already 0.1.

**Five levers, two positive, three null, all pre-registered. The experimental line is closed.
Next is the paper.**

## 2026-09-12 (Fri) — the residual comes back, and lever 3's null is explained

**@DISCARD_AFTER_RESULTS.md.** The discard rate after calibration had never been measured — every
figure in the project is at the published τ. LoveDA, full 1669 tiles, 5-fold held out:
**29.25% → 25.01%**, and ⭐⭐ **79.2% of what it recovers lands on the correct class — 0.26 wrong
per right against τ→0.1's 1.73, a 6.6× better error rate.** That is the bridge between the
motivation section and the method, and nothing previously connected them.

⭐ It splits on which way τ moved: `water` 31.9% → 18.6% at 95.0% correct, `building` −4.3 at
95.2%, `forest` −4.4 at 92.4%, `barren` −5.5 at 88.5%; while `road` (τ up to 0.675) nets **+0.1**
with 0.0% of its recoveries correct. ⚠️ **My prediction was wrong** — I expected the total to
barely move.

**@HEAD_FUSION_RESULTS.md §3b.** `head_dominance.py` explains lever 3's null: for five of six real
classes the instance head wins **≤ 3.3%** of pixels, so `max` is already the semantic head and ρ is
structurally a no-op or a uniform rescale — lever 2's family. ⭐⭐ **`road` is the exception**
(instance wins 41.8%, 58% of won pixels flip head, 76.8% beyond lever 2) — real room, used, **and
one class in seven cannot move an unweighted mean.**

⛔ A statistic bug the synthetic caught: the first version counted only *flipped* pixels and
reported 0.0% on the construction built so that no `w` can help. Correct statistic is
`flipped + min(untouched, rescaled)`.

## 2026-09-11 (Thu) — lever 4 is a null too, and the family is closed

**@PRESENCE_POWER_RESULTS.md.** Per-class presence weight, LoveDA full 1669 tiles, no GPU.
**E − C = +0.16 ± 0.36, 4/5 folds, mean−2sd −0.57.** Null. Levers 1 and 2 reproduce on the same
run at **+1.17 ± 0.44** against the recorded +1.18 ± 0.45.

⭐⭐ **The fitted γ is exact:** Spearman(median S_pres, γ) = **+0.886, exact p = 0.017** over six
real classes, and **`forest` — the most-gated and worst class — takes the lowest γ (0.44) in every
fold.** That was M2, named before the run.

⭐⭐ **Four levers now, and the pattern is clean: everything that reshapes the DECISION works
(τ +1.18, scale +1.16); everything that reshapes the EVIDENCE does not (fusion +0.04/+0.22,
presence +0.16).** Post-hoc and labelled as such — but the decision side is exhausted by
construction, so there is no lever 5 to run. ⭐ Both null levers diagnosed correctly before failing
to help, which is a bound with an explanation rather than a dead end.

⛔ **A verdict-logic bug I wrote this session**: the "stayed at γ = 1" band was ±0.15 against a
grid step of 0.2, reporting 0 of 7 where the honest count is 3 of 7. Fifth occurrence of
table-right-prose-wrong. Band now computed from the grid.

**Next: the paper.** Four levers, two positive and verified end-to-end, two negative with
mechanisms. Content freeze 1 Jan.

## 2026-09-11 (Thu) — lever 3 tested on two datasets and NOT adopted

**@HEAD_FUSION_RESULTS.md.** Per-class head fusion, `ρ = 1` exactly the published `max`.
**Potsdam +0.04 ± 0.11 (3/5), LoveDA +0.22 ± 0.21 (5/5, mean−2sd −0.19).** Neither clears the
gate; the method stays two levers.

⭐⭐ **The fitted ρ is the result.** With no supervision it recovers the things/stuff duality —
Potsdam `car` 2.33 vs `building` 0.53, LoveDA `road` 3.83 vs `forest` 0.25 — and Potsdam keeps
`max` for 4 of 6 classes against LoveDA's 1 of 7.

⛔ **The object-scale hypothesis is refuted.** `building` takes **0.53 at 5 cm and 0.51 at 30 cm**,
a 1.04× ratio across a 6× GSD difference, against a committed prediction of the opposite sign.

⛔⭐ **And §4.5 has been quoted wrong since week one.** "building 14 masks / road 2" is cited
throughout as the instance head failing on stuff; the fit says road wants the instance head *most*.
§4.5's own table explains it — road's 2 masks score **0.81–0.85**, building's 14 score
**0.51–0.77**. **The fusion reads the scores, not the counts.** The duality stands; the inference
from fragment count to head preference does not.

✅ Query→class collapse validated (LoveDA's 11 prompts → 7 classes, gate 0.00000). Two bugs were
caught by unit tests before any GPU time: τ frozen inside the ρ search, and ties breaking to a grid
endpoint rather than the published rule. ⚠️ L5 failed, so the fit was checked before L1 was read,
per the prereg — gate exact, ρ stable, levers 1–2 reproduce. **Next: lever 4, the per-class
presence weight — CPU only, full splits, caches already exist.**

## 2026-09-11 (Thu) — substitution refuted, and urban comes back

**@SUBSTITUTION_RESULTS.md.** Four `argmax_reorder.py` arms off the existing 1669-tile
`--cache-full`, no GPU: rural (992), urban (677), and random controls at both sizes.
Predictions committed in `prereg/predict_substitution_domains.md` (`1b5ad24`) first.

⛔ **Substitution is dead.** Rural and urban span **35×** in τ gain (+2.77 vs +0.08) and their
scale gains are **+1.22 ± 0.53** and **+1.25 ± 0.56** — a **+0.03** difference against se
**0.35**, where the three-dataset range substitution was read off spans 5 points. **Refuted
with power**, not a null from weakness. Retired in place in `ARGMAX_SCALING_RESULTS.md` with
the original text folded into a `<details>`, same as the argmax-lost mechanism before it.

⭐⭐ **The real find: urban is repaired.** On identical folds, lever 1 gives +0.08 ± 0.22
(2/5, fails the gate) and **lever 2 gives +1.25 ± 0.56 (5/5, passes)**. The standing
"+1.18 is a rural result" caveat now scopes to lever 1 only. Per-domain totals **rural +3.99,
urban +1.33**, both positive in both metrics.

⭐ **Free reproduction of §9e** — rural τ +2.77 ± 0.92, identical, through a different script,
cache and fold partition. ⭐ The fitted `w` differs between domains on **`forest` alone**
(2.43 vs 1.33, 1.83×; six others within 25%), which is §9g's "opposite regimes" class —
recovered with no domain labels. ⛔ So `w` does not transfer either.

⚠️ Also fixed two stale status lines claiming OEM/Potsdam/ConInfer were untested for lever 2;
all three were measured 6 Sep (OEM underpowered, not missing). ⚠️ And a fourth instance of
generated verdict prose contradicting its own table — the `--control` arms are told they may
be reading "a partial or mixed cache" when the randomness is the design.

**Next:** verify urban's +1.25 end-to-end in the segmentor (§9c's rule), then lever 3 —
per-class head fusion, the only remaining global choice SegEarth-OV3 makes.

## 2026-09-11 (Fri) — the objective separates; the fix it suggested does not work

**Read @SEPARABILITY_RESULTS.md.** One proved result, one wrong claim found, one clean negative.

⭐ **The `real` objective SEPARATES across classes.** For a fixed argmax a pixel predicted `c`
either clears `τ_c` or becomes the catch-all — never another real class — so `TP/FP/FN` for `c`
depend on `τ_c` alone. Measured at **exactly 0.000000** on **19 class-sweeps across three
datasets**. Consequences: coordinate ascent is **exact rather than greedy** (one sweep = six,
everywhere), and the cost is `N×201` against `201^N` — on LoveDA **1,206 vs 6.6×10¹³**.
⛔ **Not true for `--objective all`.** A counterexample turns up in three random tables, and
Potsdam shows it in real data (`max |Δτ| = 0.0050` under `all`, `0.0000` under `real`). LoveDA's
0.0000 under `all` was a coincidence — which is exactly why it was worth checking rather than
generalising from one dataset.

⚠️ **§9d's stated mechanism is false.** It claims raising one threshold "changes every other
class's optimum". It does not. The conclusion holds; the reason needed replacing, and the
replacement is provable rather than asserted — and it explains the non-monotonicity in precision
that the coupling story could not.

⭐ **Captured share of the oracle, held out:** LoveDA **83%**, Potsdam **73%**, ⛔ OEM **11%**.
OEM's shortfall is **one class**: `water` fitted 0.710 against an oracle 0.240, **IoU 69.18 →
55.02**. Its calibration curve peaks near 0.7 and its held-out curve near 0.1 — the peak was noise
and the argmax rule followed it.

⛔ **The obvious fix does not work, and I proposed it.** A one-standard-error rule — among
thresholds statistically tied with the best, take the one nearest the published τ — was named as
the principled choice *before* the run. Result: **−0.19 mean against what is already deployed**
(LoveDA −0.47, Potsdam −0.35, OEM +0.26). Inner-CV averaging is −0.01, i.e. nothing.
⭐ **The mechanism is the useful part:** 1se cannot tell *flat because uninformative* from *flat
near a genuinely displaced optimum*. On LoveDA it dragged `water` 0.175 → 0.320 and lost 2.66 —
the one class that actually needed to move.

⭐⭐ **And it reframes the question.** OEM `water` at the published 0.100 scores 69.18 against an
oracle 69.84 — it never needed calibrating at all, while `road` had +3.59 available. So the open
problem is not *pick a better threshold* but *which classes should be calibrated at all* — a
per-class restatement of §9f, which was a negative at dataset level. ⛔ Do not try a fourth
selection rule.

---

## 2026-09-10 (Thu) — the review deck, and a table that was never computed

**Presentation for the mid-project review, and the per-class evidence behind the method.**

**`slides/review.tex`** — a second, shorter deck beside the full one, following the committee's
mandated eight sections. Restyled to the department's Boadilla template (small-caps titles, blue
blocks, the Telugu/Hindi masthead). Rewritten for a formal register after the first draft read as
conversational.

⭐ **Objectives split into completed and in-progress on purpose.** Reproduce / quantify / design
are done; the scene-adaptive formulation, the head-fusion question and wider transfer are open.
A review deck that presents the work as finished invites the question of why it is still running.

**`slides/speaker_notes.tex`** — one entry per slide: purpose, the lines to deliver, and the
question most likely to follow with an answer. The failure tile and the partial solar detection
are both marked *point at this before anyone else does*.

⭐ **`scripts/pr_table.py`** — per-class precision / recall / IoU under each rule. Every result in
this project is reported as IoU, which hides the mechanism; only `water` and `road` had ever been
recorded by hand. The full LoveDA table reproduces the deployment run exactly (47.16 → 48.35) and
makes the argument visible:

| | precision | recall | fitted τ |
|---|---|---|---|
| `water` | 89.7 → 86.3 | 54.0 → **63.2** | 0.5 → **0.175** |
| `road` | 69.7 → **73.4** | 70.6 → 66.3 | 0.5 → **0.675** |

**Four classes move down, two move up, spread 0.175–0.675.** ⭐ And the ordering is **not monotone
in precision** — `barren` at 50.9 precision takes 0.375 while `road` at 69.7 takes 0.675 — which is
§9d's coupling result reproduced independently, and the reason no per-class formula replaces the
search.

⚠️ **`road` −0.54 and `agricultural` −0.25 are real per-class losses** accepted because the mean
improved. Report the table, never the mean alone.

**Bugs of mine, both from guessing instead of reading:**

- `pr_table` read `L.bg_idx`, which does not exist. `Labels` exposes `.bg` — the catch-all's **mask
  value**, 1-indexed because 0 is no-data — and every other consumer converts with `bg-1`. Guessing
  an attribute name from a sibling script rather than from `labels.py` is what broke it.
- The institute logo sat in `slides/` on the Mac and never reached the workstation: `.gitignore`
  has a blanket `*.png`, so `git status` never showed it. Exempted by name. Also renamed
  `iiitk _name with logo.png` — a space in a filename is fragile in `graphicx`.

---

## 2026-09-09 (Wed) — the full presentation, and a LaTeX trap

**`slides/main.tex`** — 8-section deck to the committee's mandated structure, 19 works cited
against a minimum of 10. ⛔ **No number typed in it**: every figure is a macro from
`paper/numbers.tex`, so a slide cannot disagree with the manuscript.

**`scripts/make_overleaf_bundle.sh --slides`** — the workstation's TeX Live had no `beamer.cls`
until `texlive-latex-recommended` went in, so the bundler learned to flatten the slides too. It
rewrites `\input{../paper/numbers}` and `\bibliography{../paper/refs}` alongside the existing
`\graphicspath` strip, and **refuses to ship a bundle in which any `../` survived** — Overleaf has
no parent directory, and that failure surfaces as a missing file on the day it is needed.

⚠️ **`trim=0 {.50\height} 0 0` is invalid** in `\includegraphics`. `\height` is an `adjustbox`
key, not a length `graphicx`'s `trim` accepts, and loading `adjustbox[export]` does not change
that. Beamer stopped at a `?` prompt rather than failing cleanly, which turned one error into a
cascade of `.cls not found` messages. Removed, and the India figure got its own full slide —
better design than the crop it replaced.

---

## 2026-09-08 (Tue) — the application section, on Indian imagery

**Two figures rendered, the deployment and India sections written, venue fixed on TGRS.**

**The open-vocabulary run.** 25 tiles cut from 5 openly licensed OpenAerialMap UAV scenes over
India at 4–5 cm, plus 32 from Chattogram, Bangladesh. Run unchanged under two class lists typed at
inference. ⭐ **The result is the stability, not the pictures**: on a flooded building the two
vocabularies partition the scene to within half a point — `water` **78.6%** vs `flood water`
**79.1%**, `concrete roof` **18.2%** vs `building` **18.3%**. Same regions, different names, and
the names follow the words. It called *brown, muddy* flood water `water`, so it is not a colour
prior.

⚠️ **The solar farm is a PARTIAL detection and is written up as one.** The settlement vocabulary
has no word for photovoltaic panels and puts **100.0%** of that tile in `vegetation`; adding
`solar panel` recovers **4.6%**, well below their visible extent. ⭐ That is our own argument
arriving unprompted — the model can see the panels but under one global τ with no calibration it
commits to a fraction of them, which is the `tree` shape (93.34 precision / 38.63 recall) that
per-class thresholds move +21.17. Here it cannot be fixed: no labels, and §9e says borrowed
thresholds are worse than none.

⛔ **No ground truth exists for any of this imagery.** Every number above is a per-class pixel
share with nodata excluded, and the figure caption says so. Nothing is an accuracy claim.

**Written:** `scripts/fig_vocabulary.py` (fig 9), the `\subsection{A vocabulary the benchmarks do
not contain}`, and `--source-meta` on `make_tiles.py` after renaming the downloads broke the
provenance chain (`ind.tif` records `ind`, which nobody can look up on OAM).

**Venue: IEEE TGRS.** Rolling, no deadline, and `ROADMAP.md` §7 named it as plausible once §7.1
(ConInfer) and §7.2 (a third dataset) landed — both now done. ⛔ **No CVPR build.** One source, one
paper; the EarthVision cut happens only if TGRS rejects, and it will be better informed then.

**Bugs of mine, four in the demo, and the last one is the lesson:**

| bug | how it presented |
|---|---|
| class list read off the model, not the config | 4 wrong classes, preset correctly refused |
| `matplotlib.imread` on a palette PNG | ground truth showed *display colours*; grass scored as `tree` |
| `reduce_zero_label` read from the config, where mmseg does not put it | every class id off by one |
| ⛔ **per-rung `nanmean`** | **+17.01 where the truth was +8.65** |

⭐ The first three produced obviously broken pictures and were caught by eye. The fourth produced a
**plausible number in our own favour** — deleting a false-positive class dropped it from the
denominator — and nothing visible would have revealed it. It is §8.1's error (a metric moving
without segmentation quality moving) reappearing inside the tool built to demonstrate the fix for
it. The page now prints a pooled IoU and the share of changed pixels that became *correct*, both
of which are harder to fool.

---

## 2026-09-07 (Mon) — a demo that can be checked, and the qualitative figure

**`scripts/demo_app.py`** — input / ground truth / baseline / calibrated / changed, per tile, with
per-class IoU. Dual-mode: Gradio if already importable, otherwise a self-contained HTML page.
⛔ It will not install Gradio into `segov3`; the three-way version deadlock is the only working
combination and every number in the paper rests on it.

**`scripts/fig_qualitative.py`** → `docs/fig8_qualitative`. Four Potsdam tiles: a normal urban
scene (+3.13, `tree` +15.6, and `building`/`car` left within a point), a canopy the baseline misses
entirely (+32.94), a tile it barely touches (14 pixels of 262,144), and ⭐ **a tile where it loses
7.72 mIoU**. The loss row is in the figure deliberately — the Potsdam five-fold is +4.86 ± 0.35, an
*average*, and four wins would misrepresent it.

**Paper:** `\section{Deploying the correction}` written (~580 words) — what the correction costs to
ship, that the vocabulary stays open and it degrades to the baseline class by class, what it looks
like, and the transfer failure restated as a rule. First cut done: `fig:auc` and the co-occurrence
prose moved to supplementary, `What else we built` became `The method` with the two levers promoted.

⚠️ **Also caught:** `--images .../*.png | head -8` takes the alphabetically first tiles, which on a
multi-scene directory is one scene. Same failure `WEEK3 §11` records for `--limit`, second
occurrence.

---

## 2026-09-06 (Sun) — Potsdam: a second positive, and `tree` is finally explained

**C − B = +4.86 ± 0.35, 5/5 folds, mean−2sd +4.16**, on 2016 tiles with every rung exact and
both gates passed (cache 57.87/4.68%, search subsample 0.052 vs 0.15). Every real class
improves; catch-all-excluded **+6.00**.

⭐⭐ **The finding: `tree` +21.56.** POTSDAM_RESULTS recorded in September that `tree` had the
largest precision–recall gap in the project (**+54.7**, precision 93.34 / recall 38.63) and
that per-class τ moved it **+0.32** — an anomaly that weakened §9g's ρ = +0.713. The
reachability run then measured it at **96.2% reachable but 19.2% self-reachable**: nearly all
of `tree`'s residual is below threshold *with another class winning the argmax*, so lowering
its own threshold returns those pixels wrongly labelled. **Scaling flips the argmax and
collects it.** Three experiments now line up: the P−R gap says a class is under-firing,
self-reachability says whether a threshold can reach it, and the scale is what reaches the
rest.

⚠️ `tree` is 72% of the gain, but excluding it the other four real classes still average
**+2.11** and full mIoU is **+1.27** — comparable to LoveDA. Unlike OEM, where four of eight
classes got worse and one class *was* the effect.

⭐ Calibration is cheaper here than for thresholds alone: positive at every size with worst
draws above +4.1 from **100 tiles**. And per-class τ alone is worth only +0.15 to +0.83 on
Potsdam — **the scale is the method here and the threshold is the ablation.**

⚠️ **Two of my checks fired wrongly and both are fixed.** The stability gate included the
catch-all, whose scale `--objective real` does not score and therefore barely identifies — it
spread 51% while every real class sat between 2.6% and 15.3%. And instability was vetoing the
verdict *before* the gain was read; overfitting is an unstable **gain**, not unstable
parameters, and +4.86 ± 0.35 over five folds is not overfitting. `road` at 15.3% is still over
my 15% bar and **the bar was not moved** — the check order was. Both changes are post-hoc and
recorded as such.

**Potsdam VERIFIED end to end: 57.60 → 63.27.** Every rung within **0.05** mIoU of its cached
prediction, every class within 0.23. Scale **+4.92** against the 5-fold's +4.86 ± 0.35.
⭐⭐ **`tree` 37.92 → 59.09, +21.17 measured against +21.11 predicted** — September's
unexplained anomaly, confirmed in the pipeline.

⛔ **It took two rounds, and the first was my bug.** The deploy templates hardcoded
`confidence_threshold=0.5` into every generated config. That is SAM 3's *decoder*
instance-confidence threshold, passed into `Sam3Processor`, and it changes `seg_logits`
themselves — so passes 2 and 3 ran a **different model** from pass 1. First attempt: 57.60 /
57.18 / 61.71, with rung A exact and rungs B and C off by 1.2 and 1.6.

⚠️ `cfg_loveda.py` happens to use 0.5, so it was a no-op on LoveDA and §9c's published
verification is unaffected — **the bug could only surface on a second dataset, and it did,
the first time one was tried.** It is in `tau_deploy.py` too.

⭐ **The step that mattered was eliminating the alternative.** `diagnose_vector_tau.py`
applied the segmentor rule per pixel with no binning and matched `confusion_at` **exactly**,
vector and scalar. Had that failed, every cached sweep in the project would have inherited
it — the oracle bounds, the cross-validations, the +1.18 headline. Exonerating the
arithmetic left exactly one candidate. **And the tell throughout was that rung A reproduced:
a control that works is what makes a broken result findable.**

**ConInfer: the scale is a NULL, and my pre-registered C1 is falsified.** C − B =
**−0.10 ± 0.14**, 1/5 folds, both gates passed (36.99 exactly, conf in [0.1601, 0.9611]).
Per-class τ reproduces §7.1a at **+2.51 ± 0.34**. Catch-all-excluded +0.27, catch-all −2.31.

⭐ **The pre-registration named this branch before the run:** *"C4 holds, C1 fails → the
scales move but buy nothing."* And they do move — `water` fitted at **7.94**, a 15.9× span —
and buy nothing.

⛔ **Worse for me than C1: the REASONING behind C2 is contradicted.** I argued the gain tracks
the argmax-lost share. Potsdam has the **lowest** argmax-lost mass (6.10%) and the **highest**
scale gain (+4.92); ConInfer has 8.56% and −0.10. The mechanism is withdrawn.

⭐ What three datasets do show is that **the two levers substitute**: τ +2.51 / scale −0.10 on
ConInfer, τ +0.75 / scale +4.92 on Potsdam, τ +1.16 / scale +1.16 on LoveDA. Post-hoc, three
points, and the totals are not constant (+5.67, +2.32, +2.41) — so it is a description, not a
law, and it needs a fourth dataset before it goes in the paper as more than that.

---

## 2026-09-05 (Sat) — the scale is real, verified in the pipeline, and free

**@ARGMAX_SCALING_RESULTS.md.** Full 1669-tile `--cache-full` (41.7 GB), gate passed exactly
(47.37 / 29.68%). **C − B = +1.16 ± 0.19, 5/5 folds, mean−2sd = +0.78** — clears the bar. Total
over the published baseline **+2.32**.

✅ **End-to-end.** Three `eval.py` passes on 1469 held-out tiles. Predicted increment **+1.31**,
measured **+1.34**; per-class `background` +1.55/+1.55, `building` +0.09/+0.09, `agricultural`
+0.17/+0.17. The segmentor printed its scale vector, so the config demonstrably reached the model.

⚠️ **A subsampling offset I had to chase.** Rung 3's raw absolute predicted 49.27 against a
measured 49.02 — a 0.25 miss that looked like a failure. It is not: the subsample carries a
**+0.28** absolute offset (rung 2 exact 47.68 vs subsampled 47.96) which cancels in the
increment. `reorder_deploy.py` now reports the debiased absolute, which for this run gives 48.97
against 49.02. **The increment was always the trustworthy quantity and the script said so; the
level was not.**

⭐⭐ **The calibration budget does not rise.** 13 parameters instead of 6, and 200 tiles is still
where every draw turns positive (increment +0.94, worst +0.66; at 100 the worst is −0.21). And
the combined rule at **200** tiles (+1.60) beats thresholds alone at **800** (+1.26) — adding the
scale is worth more than quadrupling the labels.

⚠️ The deployment draw was unlucky for τ alone (+0.03 against the 5-fold's +1.16), which is why
the 5-fold is the headline and this run is the verification.

⛔ **LoveDA only.** OEM, Potsdam and ConInfer are untested, and §9e gives no reason to assume `w`
transfers across domains any better than τ did.

**OEM settling run — the subsample was NOT the cause, and OEM is the wrong test.**
`--subsample 150000` made the scales *less* stable (15.7% → **28.6%**) and the increment
weaker (+0.95 → **+0.40 ± 1.41**). Rung A — the published baseline, independent of the
subsample — swings **39.64 → 49.79** across folds, and per-class τ itself comes out
**+0.40 ± 1.34** with a fold at −1.87. **384 tiles over 5 folds is 77 evaluation tiles; the
baseline's fold variance is 10 points against an effect of 0.4.** OpenEarthMap cannot measure
either lever. A measurement limit, not a result.

⚠️ **And the two runs were never comparable.** The fold partition came from the same RNG
stream as the pixel subsampling, so raising `--subsample` reshuffled the folds. Fixed: the
partition is drawn first from its own stream and depends on `--seed` alone. Verified by two
subsample settings giving identical rungs A and B. **Two settings of one knob must differ in
that knob alone.**

⭐ **Potsdam is the transfer test, not OEM** — 2016 tiles (more than LoveDA), 403 per fold,
512² so `--cache-full` is ~6 GB and ~35 GPU-minutes. Bigger and cheaper.

---

## 2026-09-04 (Fri) — a statistic for what a threshold can actually reach

**No measurement today — a script and a hypothesis, both written on the Mac.** The workstation
runs it.

**The observation.** Ordering every (pipeline, dataset) pair by the operating threshold it ships
with: ConInfer/LoveDA τ=0.8 **+2.51**, SAM3/LoveDA τ=0.5 **+1.18**, SAM3/Potsdam τ=0.1 **+0.60**,
SAM3/OEM τ=0.1 **+0.30**, ConInfer/OEM τ=0.1 **−0.09**. That is monotone across two architectures
and it has never been written down anywhere in this project.

**The mechanism it points at was measured in week one and then forgotten.** WEEK1 §7.7 split
catch-all assignment into (A) below the threshold and (B) argmax lost. Lowering a threshold cannot
change an argmax, so anything in (B) is outside what per-class τ can *ever* fix. At τ=0.5 the
threshold does most of the work; at τ=0.1 it barely does any, so most of what remains must be
argmax loss — which the method cannot touch by construction.

⭐ **The reason it matters: the statistic is label-free.** "Of the pixels the model sent to the
catch-all, what fraction were below the threshold" needs no ground truth. §9f went looking for
exactly this kind of rule, tested the **discard rate**, and closed it as a negative (U-shaped on
LoveDA, opposite sign on OEM). Reachable share is *not* the discard rate — so §9f killing one does
not kill the other, and the script checks that collinearity **first**, before anything else it
prints can be read.

⚠️ **The tautology risk, stated in the docstring rather than discovered later.** A higher τ
mechanically discards more *and* makes more of that discard threshold-driven, so part of the
ordering is arithmetic. The report prints ρ(published τ, gain) alongside, and prefers the
per-class evidence, which sits within one operating point and is free of it.

**Sharpened past §7.7 while writing it.** `reachable` is a *strict subset* of mechanism (A): a
pixel below the threshold whose argmax was already the catch-all is (A) and still untouchable. And
the per-class version has to be **self**-reachability — `pred == c`, not just `pred != bg` —
because a pixel of class c recovered as some other real class comes back wearing the wrong label
and does not help c's IoU.

**The prediction it exists to test:** self-reachability separates Potsdam's `tree` (P−R gap
**+54.7**, Δ IoU **+0.32** — nothing) from LoveDA's `water` (gap **+34.8**, Δ IoU **+6.78**) where
§9g's precision–recall gap does not. `tree` is currently an unexplained fact that *weakens* §9g's
ρ = +0.713.

**Verified before shipping**, since none of the five caches are on this machine: a synthetic cache
with seven hand-worked pixels, checking all seven per-class counts, five partition invariants
(`reach + unreach == to_bg`, `mech_A + mech_B == to_bg`, `reach ⊆ mech_A`, `self_reach ⊆ reach`),
and — the one that matters — that `to_bg` equals the background column of `confusion_at` **exactly**,
so the reachability columns and the gain describe the same pixels. All four verdict branches and
the <3-row guard exercised with shape-only fixtures. The toy also reproduces the target pattern in
miniature: its `water` is 100% reachable, **0% self-reachable**, has a +50 P−R gap and gains
**+0.00**.

⛔ **Not a result yet, and the verdict text says so in the winning branch.** Five points chosen
after the gains were known. The step that converts it into evidence is the Potsdam protocol:
commit the predicted Δ for Vaihingen from its reachable share alone, *then* run it.

**RAN IT — four rows, and two problems the run exposed.**

⛔ **A tie bug in my own Spearman.** `argsort(argsort(x))` hands tied values distinct ranks in
array order, so a **constant** vector gets ranks 0..n-1 and correlates with whatever it is paired
against. ConInfer/OEM has self-reachable = 0 for every class, and the first run reported
**ρ = +0.214** for it — that was the class ordering, nothing else. It also inflated the
`published τ` row, where two datasets tie at 0.1: **+1.000 became +0.949** under averaged ranks.
Fixed with tie-averaged ranks and a guard returning `nan` when either side is constant, so it
prints *undefined* rather than a number. Fifth time in this project that the tables were right and
the statistic printed beside them was not.

⛔ **ConInfer/OpenEarthMap's published threshold is INERT, and that is a real finding.**
Mechanism (A) is **exactly 0** — not one pixel scores below τ. `CONINFER_RESULTS.md` records that
cache's `conf` range as **[0.1042, 0.9195]** against a published `prob_thd` of **0.1**, so the
threshold sits below the score floor and never fires. Every catch-all assignment there is an
argmax loss. The row cannot carry a correlation (reachable share is 0 by construction, not by
measurement), and it was carrying the entire thing. The script now detects this, names such rows,
and reports every ρ twice — with and without them.

**Where that leaves the hypothesis, honestly:**

⛔ **The per-class half is REFUTED.** SAM3/LoveDA gives self-reachable ρ **−0.200** — `water`
gains **+6.78**, by far the most, on the *second-lowest* self-reachability (34.6%). Converting to
absolute headroom kills it too: discard × self-reachable is **10.4–13.3% of GT for all six
classes**, essentially flat. Self-reachability does not explain which classes move, and §9g's
precision–recall gap is not displaced.

⚠️ **The dataset-level half is UNIDENTIFIABLE at three live rows.** Reachable share orders the
gain (ρ +1.000) and beats the discard rate (+0.500), but the live rows are 91.4 / 88.7 / 86.6 —
a **five-point spread** standing in for a 2.35 mIoU range — and **published τ orders them
identically (+1.000)**. The tautology flagged in the docstring is total here, not partial.

⭐ **Potsdam is the discriminating row, and it did not run** (wrong cache path). It sits at
**τ = 0.1, the same as SAM3/OEM**, so τ cannot separate the two — while their gains differ
(+0.60 vs +0.16). If reachable share separates them, it separates from τ. One CPU pass decides it.

**RESULT — refuted, both halves. @REACHABILITY_RESULTS.md.** Potsdam ran (2016 tiles,
`~/outputs/potsdam/cache`) and killed it. Over four live rows, reachable share scores ρ
**+0.400** against the discard rate's **+0.800** and the published τ's **+0.949** — the
*worst* of the three, and worse than the statistic §9f already closed. Potsdam has the
highest reachable share (93.9%) and the third gain.

⭐ **The cleanest refutation is Potsdam alone:** its residual is **98.11% reachable**,
mechanism (B) is 1.25%, so a threshold can touch nearly all of it — and the gain is
**+0.59**. Maximum reachability, small gain, exactly backwards.

Per class it is backwards too: Potsdam `car` at **6.9%** self-reachable gains **+3.69**
while `tree` at 19.2% gains **+0.32**. `tree` was the case this was built to explain, and
it stays unexplained. §9g is not displaced.

⚠️ **The go/no-go criterion I wrote before the run was too loose, and the code was
stricter.** I said a Potsdam reachable share above 86.6% would break the τ confound — that
only checked the pairwise τ=0.1 comparison and ignored the *global* ordering. Potsdam came
in at 93.9%, above the stated bar, and the correlation **fell from +1.000 to +0.400**. The
script's verdict, which reads the whole ordering, called it right. Trust the coded
criterion over the prose one.

⭐ **One finding survives and it is worth having: ConInfer's published OEM threshold cannot
fire.** Mechanism (A) is exactly zero over 384 tiles — `conf` floor **0.1042** against
`prob_thd` **0.1**. Their OEM baseline is an un-thresholded argmax, so our §7.1a −0.39 row
was never a like-for-like transfer test, and the write-up now says so.

**Twelve label-free attempts, all bounded.** Stopping here — the Potsdam discipline applies:
no thirteenth statistic fitted to five points. Back to the paper.

---

## 2026-09-04, later — scaling before the argmax looks REAL, and my verdict said the opposite

**The experiment.** `argmax_reorder.py`: `pred = argmax_c(w_c · s_c)` then `keep if s_pred ≥
τ_pred`, fitting `(w, τ)` together on the same budget. Attacks the family the completeness
argument explicitly does **not** cover — the 6.0% catch-all argmax wins and the 9.9% real-class
confusion, neither reachable by any threshold. LoveDA, 500-tile `--cache-full`, subsample gate
passed (largest disagreement **0.061** against a 0.15 bar).

**C − B = +1.16 ± 0.97, 5/5 folds positive**, range +0.07 to +2.48. Roughly the size of the whole
per-class τ contribution again.

⛔ **My verdict function called this "buys nothing".** The positive branch required
`mean − 2·sd > 0`; the case *positive, every fold positive, spread too wide* had **no branch** and
fell through to the negative one. Sixth time in this project the table was right and the generated
prose was wrong, third time it was mine. Branch added, plus a fitted-scale stability diagnostic —
the first version could not distinguish "the fit is unstable" from "the fit is stable and the
evaluation folds are small", which need opposite responses.

⭐ **Four independent lines say it is probably real, not overfitting:**

1. **5/5 folds positive** — 1 in 32 under a sign test.
2. ⭐ **The fitted scales are stable across folds**: `water` **2.45 ± 0.08**, `background`
   **0.39 ± 0.01**, largest relative spread 13.8% (`road`). Stable fit, scattered gains — so the
   noise is in the evaluation folds (100 tiles each), not in the parameters.
3. ⭐⭐ **The fit rediscovered §7.7 without being told.** It scales `background` **down to 0.39**
   and `water` **up to 2.45** — and §7.7 measured, in week one, that *every* mechanism-(B) pixel
   (catch-all winning the argmax at `conf ≥ τ`) is **water**, 19.4M px in 24 tiles. Two
   independent measurements, the same fault.
4. **The gains land where every prior analysis pointed**: `water` **+4.06**, `forest` **+4.52** —
   §7.3's two deep-discard classes and §9g's 85% of the rural/urban gap. `forest` up to 1.45
   against `agricultural` at 1.03 is exactly §8.1's top confusion (forest→agricultural, 23.8M px).

⚠️ **Not established.** `mean − 2·sd = −0.78`, so it fails the bar this project uses elsewhere;
six extra parameters; and the 500-tile subset makes rung B itself noisy (**+0.85 ± 0.94** here,
against the published +1.18 ± 0.45, with fold 1 at −0.32). Next: the full 1669-tile `--cache-full`
(~24 GB, 128 GB free) for real error bars, then an end-to-end segmentor run as §9c did for τ.

---

## 2026-09-01 (Tue) — Phase 6 closes; ConInfer run, and the method transfers across backbones

**§6.1 vocabulary intervention — the mechanism is now causal.** Catch-all share is set by the
vocabulary, so it was manipulated directly instead of stratified. CPU-only, because every class is
an independent forward pass and the only cross-class op is the `argmax`, so dropping a class from
the vocabulary is *exactly* dropping its channel — 13 arms off one `--cache-full` stack, all
reading identical model outputs. Faithful arm (prompts dropped, pixels relabelled), share
0.84%→58.20%: `conf` **0.794→0.582** vs control 0.710 (2.5×), `conf2` **0.913→0.590** vs 0.855
(5.6×). §7a's "stratification, not a randomised intervention" concession is retired.

⚠️ **Two things I got wrong and had to fix.** The first verdict called it causal off a raw AUC drop
to 0.208 — but AUC is symmetric, so that is a 0.792 detector *inverted*, not a destroyed one.
Everything is scored on `det = max(AUC, 1−AUC)` now. And the pre-registered `A` arms merged
channels by max, which makes the catch-all a *union of well-detected prompts* — unnaturally
competent, the opposite of a real catch-all. That is why `conf` inverted. The `B` arms (drop the
prompt, relabel the pixels) are the faithful analogue and were added with their own predictions
committed first.

**§7c reverse arm — P8 fails, and the failure is worth more.** Removing `background` from LoveDA's
vocabulary moved detectability 0.592→**0.540**, not up. But it changes the *vocabulary* while
leaving the *label space* alone. Every arm across both datasets that does that moves ≤0.052; every
arm that raises GT share moves 0.213–0.323. **The lever is the label space, not the prompt list.**
Also: the effect saturates by ~35% share, which is why LoveDA's own dose arm is underpowered — and
means share cannot explain the urban/rural gap.

**§9f — no label-free rule for when calibration pays.** U-shaped on LoveDA (ρ +0.400), opposite
sign on OEM (−0.500), controls moving nearly as far. Unifies with §9d: one bound covers choosing
the thresholds *and* deciding whether to choose them.

**§9g — the domain gap is 85% `water`+`forest`.** P−R asymmetry ranks the movers (ρ +0.713,
p 0.013); precision alone does not (+0.168, p 0.60). ⛔ But `water` — 48% of the gap — has the same
share and same asymmetry in both domains and an 8× different gain. Half the gap still unexplained,
and the script now says so rather than claiming otherwise.

**⭐ §9h — OpenEarthMap turns positive.** Reported in both metrics: full **+0.30** decomposes into
**+1.56** from the eight real classes and **−1.26** from `background` alone. It was written up as
flat and filed as an artefact; on the catch-all-excluded metric it gains **+1.75**, more than
LoveDA's +1.36. **The paper gains a second positive dataset.** OEM's published baseline is also
depressed 3.38 points by one class at 17.13 IoU.

**Paper.** 7,101 words, 26 references, 1 `\todo`. Abstract/contributions/conclusion rewritten for
the causal framing; bibliography rebuilt (it had malformed author fields that would have rendered
as garbage); em-dashes 75→47 and 2-dash sentences 25→11. `make_overleaf_bundle.sh` flattens it for
upload. Two blocks marked SUPPLEMENTARY CANDIDATE — ~2,000 words must *move*, not shrink.

**ConInfer, start to finish — the afternoon.** The comparison row the paper cites without a
number. Environment first: their `requirements.txt` wants torch 2.7.1, for which no prebuilt mmcv
wheel exists, so the source build dies on `pkg_resources` and would then die again on nvcc 13.3 vs
torch 12.x — both recorded in WEEK1 §2 back in week one. Ran it on our own stack instead (torch
2.4.1 + mmcv 2.2.0 prebuilt), which is a **deviation that must be reported**.

Then a chain of things their repo does not ship: `segearth_segmentor.py` is **absent** though
`eval.py` imports it at line 4 (copied from upstream); `ftfy`/`regex`, `psutil` and `openpyxl` are
imported by packages that never declare them; `ConInfer_segmentor.py` **hardcodes the first
author's filesystem** (`/data/users/cwy/...`) for the DINOv3 repo and weights; and
`configs_baseline/` sets `gmm_temp=0` while `gmm_fitting` computes `1/temp` unconditionally →
`ZeroDivisionError`. DINOv3 SAT-493M is licence-gated (403 on fbaipublicfiles) until the form is
accepted. **Every one of these is a reason most people cite the paper without a number.**

⛔ **The reproduction gate FAILED, and that is the day's most important process outcome.** Their
published figures are **39.33 LoveDA / 41.95 OEM**; we get **36.99 / 29.90**. The split that
reproduces closely (−2.34) is the one we hold in **full**; the one that fails badly (−12.05) is the
one we hold **384 of 500** of. So: report LoveDA with *both* numbers, drop OEM entirely. Eliminated
as causes — label encoding (uint8 0–8, correct), prompt order (matches exactly), image format (RGB
8-bit 1000²), `feature_up` (setting it `True` changes **nothing**, identical to the digit), and
alphabetical subset bias (73 cities, aachen→zanzibar). Stopped there deliberately rather than
spend the timebox on what cannot be verified without the missing 116 tiles.

**⭐⭐ Then the experiment that mattered more than the comparison.** ConInfer thresholds per-class
scores at a global `prob_thd=0.8` — exactly what our method replaces. `coninfer_cache.py` wraps
their `predict()` **read-only** (mmseg leaves `seg_logits`/`gt_sem_seg` on each `SegDataSample`, so
**no edit to their source at all**) and writes our `.npz` format. Both gates passed: instrumented
run **36.99 exactly**, `conf` in **[0.1601, 0.9611]** so the [0,1] threshold grid is valid.

| | SAM 3 | **ConInfer (CLIP)** |
|---|---|---|
| five-fold Δ | +1.18 ± 0.45 | ⭐ **+2.51 ± 0.34** |
| worst fold | +0.84 | **+2.22** |
| Δ excl. catch-all | +1.36 | **+1.94** |
| calibration tiles | ~200 | ⭐ **~25** |

**Every one of the seven classes improves** — which our own SAM 3 result does not manage. Their
pipeline goes **37.00 → 39.52**.

⭐ **The claim stops being about SAM 3.** It is a property of any pipeline that thresholds
per-class scores: two architectures, two methods, two operating points, same correction — and
*larger* on the pipeline it was not developed for. ⭐ **And we compose with the nearest competitor
rather than beating it**, which is a better answer to "how is this different from ConInfer?" than
any margin would have been. Paper abstract, contribution 2, related work and a new
Table 6 rewritten accordingly.

⚠️ Honest notes kept beside the result: the deltas are a **delta on our reproduction**, their
catch-all gains **+6.01** (about a third of the full movement, and the excluded column is
independently positive), and `tau_cv.py`'s closing "train→val −0.12" line is **SAM 3 boilerplate**
that was never tested here.

**Bugs of mine, caught and fixed today:** the `MMCV_MAX` patch located mmseg *by importing mmseg*,
which is the very import it repairs, so it silently patched nothing — and the failure was hidden
behind `2>/dev/null || true`; the import check tested a narrower import than `eval.py` performs, so
it passed while `openpyxl` was still missing; and the path patcher rewrote *both* `WEEK_DIR` lines,
which would have pointed the `vith16plus` branch at `vitl16` weights — wrong only on a dataset we
never run, i.e. silently. **Two lessons worth keeping: never locate a package by importing it when
the import is what you are repairing, and a verification narrower than the thing it verifies will
pass and mean nothing.**

**Timeline reset.** EarthVision 2027 is ~March 2027 (**not officially published — verify**), so the
horizon is ~6 months, not weeks. ROADMAP Phase 7 written: ConInfer, datasets 3–4, the coupled
label-free objective. **Content freeze 1 Jan 2027.**

**ConInfer started.** `setup_coninfer.sh` refuses to run while `segov3` is active, builds a separate
env, and snapshots the package list. ⭐ **Behavioural gate re-run today, before any ConInfer
install: `eval.py ./configs/cfg_loveda.py` → mIoU 47.3700**, every per-class value within 0.02 of
record. That is the instrumented segmentor's documented figure (47.37, not the pristine 47.38), and
it is a dated proof that `segov3` was healthy at the moment the risky work began.

## 2026-08-28 (Fri) — the project gets a method: calibrated per-class τ, +1.18

**21 commits, 08:32–16:41.** The day per-class thresholds went from an untested idea to an
oracle bound to a cross-validated, end-to-end-confirmed method — and the day the argument for
why no label-free rule can match it was itself refuted and replaced with a better one.

### Meeting with supervisor

Explained the whole arc: 29.68% residual, the co-occurrence prior's failure, the detection wall.
Two suggestions came back:

| suggestion | disposition |
|---|---|
| "find which label is discarded most and improve that" | ✅ **Validated in a form not previously tested** — not by *recovering* the worst class, but by giving each class its **own threshold**. Worth **+1.46 mIoU**. See below. |
| "do some clustering" | ⛔ **Closed.** Detection already works on OEM (AUC 0.913) and recovery still fails there, so better features buy nothing. DINOv3 plan dropped. |

Also confirmed to him that the co-occurrence matrix is dead: **+0.2 mined, +0.3 with a perfect
ground-truth matrix.**

### Tried — figures 2–5 (`ca64d15`, `5ab62cb`)

`fig_mechanism.py` and `fig_results.py`. Six-panel mechanism figure across both datasets, plus
per-class decomposition, detection AUC, atom purity. Small multiples rather than a scatter,
deliberately — a scatter of "background share vs outcome" at n=2 asserts a trend two collinear
points cannot support.

**Broke:** two errors the figures surfaced that the tables had hidden.

- Fig 3 recomputed deltas from IoU rounded to 2dp and printed **+2.06** where the run reported
  **+2.05**. A figure that disagrees with its own table by 0.01 is uncheckable. Reported deltas
  are now carried explicitly.
- Fig 4's caption claimed "nine signals sit at or below the floor" on LoveDA. **Five do.**
  Corrected to *"every signal lands between 0.434 and 0.622, at most 0.09 above the floor"* —
  true, and the stronger statement.

### Tried — threshold tuning, oracle then rules (`191ff42`, `27778fe`, `ce6bed3`) ⭐

`tau_oracle.py`. Three rungs, each strictly more powerful. Both swept rows are **oracle bounds** —
they select thresholds on the evaluation labels.

| rung | free params | LoveDA | OEM |
|---|---|---|---|
| published τ | 0 | 47.37 | 44.16 |
| best global τ | 1 | 47.41 (+0.04) | 49.31 (+5.15) |
| **best per-class τ** | N−1 | **48.83 (+1.46)** | 49.44 (+5.28) |

**LoveDA's +1.46 is the only gain in this project where land cover genuinely improves.** Six real
classes **+8.63 IoU** in aggregate against background's +1.59. Driven almost entirely by `water` at
**τ = 0.170 → +6.70 IoU** (baseline precision/recall 89.5 / 54.7). Chosen thresholds span
**0.170–0.595**: one global value is wrong for different classes in *opposite* directions.

**OEM's +5.28 is the familiar artefact** — `background +49.22`, real classes **−1.71**, and 98% of
it comes from a single global change (0.1 → 0.025).

Then `tau_rules.py` — three label-free rules, each spending one knob or none:

| rule | knobs | LoveDA Δ | OEM Δ |
|---|---|---|---|
| per-class Otsu | 0 | **−0.17** | −5.80 |
| equal-commitment (q-th percentile) | 1 | **−2.98** | +3.53 |
| presence-scaled (τ_c ∝ `S_pres_c`) | 1 | **−0.74** | +4.77 |
| *oracle per-class* | N−1 | *+1.46* | *+5.28* |

**On LoveDA every label-free rule scores below the published τ.** On OEM the two that look good
capture the background artefact (real classes −1.90).

**Why — and this is the actual finding.** The oracle exploits per-class **precision**. `water` can
afford 0.170 because it is right 89.5% of the time it fires; `agricultural` needs 0.595 because it
is not. Across the six LoveDA classes the oracle threshold tracks the precision–recall gap at
**r = −0.618** (n=6, a direction rather than a law). Precision is label-derived by definition, and
confidence percentiles, presence scores and Otsu splits all describe how the *model is
distributed*, not how *often it is right*.

> Per-class thresholding is worth +1.46, and the quantity needed to set it is precisely the
> quantity a training-free method cannot have. **That bounds the whole family** and generalises to
> any training-free pipeline thresholding a per-class score.

> ⛔ **Superseded the same day, 16:32.** The first half of that reason is **false** — precision
> *is* predictable without labels (`mean_conf` ranks it at ρ +0.943). The bound survives for a
> better reason. See the 16:26–16:41 block below.

**Broke:** Otsu, silently. Between-class variance is **flat** across every split separating two
well-spaced modes, so `argmax` returns the leftmost tie — a threshold *below both modes*, which
keeps everything and defeats the point. Now takes the plateau midpoint; verified to split a
0.10/0.90 bimodal at 0.50.

**Also corrected the project's own record.** `CLAUDE.md` had said "threshold tuning is closed" —
asserted after sweeping only **one global τ**. The family was declared exhausted without testing
the variant that turned out to matter.

`GLOSSARY.md` added (τ, residual, background share, atom, purity, PMI, boundary vs area marginals,
base rate, oracle bound, supervision leak, validation gate).

### Tried — third dataset, pre-registered before inference (`c65d309` → `e115639`)

`predict_dataset.py` reads GT masks only — no model, no inference — and states what must hold
before the pipeline runs. A dataset that is merely measured adds a row; one whose behaviour is
**predicted then measured** tests whether the mechanism is a rule or a coincidence.

iSAID locked in: **97.11% background**, 458 masks, 3.22B labelled pixels. Prediction filed in
`docs/isaid_PREDICTION.md`: catch-all regime like LoveDA, so discard **higher than** LoveDA's
10.88% @ τ=0.1 and detection AUC **lower than** 0.622, near the ~0.53 floor. `S_pres(background)`
must **not** move — that is a property of SAM 3, not of the annotation scheme.

**Then found the confound, and it is load-bearing (`df2111b`).** Everything has been attributed to
the catch-all's **share** of GT. But across the only two datasets measured, share moves together
with **confusability**:

| | share | does the catch-all *look like* the real classes? |
|---|---|---|
| LoveDA | 36.1% | **high** — unlabelled roads, pavement, built structures |
| OpenEarthMap | 0.84% | **low** — rare genuinely-unlabelable leftovers |

n=2 cannot separate them. **iSAID discriminates**: 97.11% background, but that background is
visually *distinct* from ships and planes. **Share predicts detection fails; confusability predicts
it works.** Either outcome eliminates one explanation. My earlier "detection near the floor"
prediction was reasoning from the weaker hypothesis, and is now recorded as such.

**Broke — a real baseline issue (`1940d71`).** `labels.py` looked for the literal string
`background`. Potsdam and Vaihingen call the catch-all `clutter` and list it **last**, so on those
datasets it would have fallen back to mask value 1 and treated **`road`** as the catch-all —
wrong, and silent. Now checks an alias list. The check also surfaced that the segmentor takes
`bg_idx=0` as a constructor default and `cfg_potsdam.py` never overrides it, so on Potsdam the
**discard target is `road`** while the **catch-all is `clutter` at index 5**. On LoveDA and OEM the
two coincide at index 0, which is why nothing surfaced this until now. Not asserted as a defect in
the baseline without checking their published Potsdam number first.

**Broke — iSAID mask format (`9fd7745`).** iSAID ships semantic masks as
`*_instance_color_RGB.png`, where the class is a **colour**. Every script here reads integer class
maps, and PIL would hand them a 3-channel array numpy indexes without complaint — the same silent
corruption as `reduce_zero_label`, the class ladder and the hardcoded `.png`. `isaid_prepare.py`
now **aborts on one pixel of an unmapped colour**; unmapped colours would otherwise fall through to
class 0, inflating `background`, the single quantity the mechanism turns on. Palette read off the
data, not recalled.

### Tried — turning the bound into a method (`4c4c7a9`)

`tau_fit.py`: fit per-class τ on a disjoint **train** split, evaluate on **val**. The fairness
argument — SegEarth-OV3 tunes τ per dataset **with labels** (0.5 LoveDA, 0.1 OEM), so 6 parameters
on a held-out split is the same protocol with more parameters, and no weights are trained. Refuses
to run if any tile id appears in both caches, given how the earlier supervision leak happened.
Train mIoU printed beside val for every fitted row so overfitting is visible rather than assumed.

---

### Afternoon — 12:09–12:40: cross-validated, and the objective corrected (`820d8d0`, `87b053b`, `dcda688`)

**Tried:** not trusting one split. A single 50/50 partition gave **+1.44** with real classes +8.06,
and the fitted thresholds landed almost on the oracle's (water 0.195 vs 0.170, barren 0.375 vs
0.370, forest 0.445 vs 0.440). The generalisation gap was **positive (+0.52)** — six parameters on
835 tiles are not overfitting. But one split is one draw, so: k-fold for the spread, and a learning
curve for the label cost.

Cheap because confusion matrices are functions of a `(gt, pred, conf-bin)` histogram and
**histograms add** — each tile's own 7×7×200 histogram is built once (65 MB for LoveDA val) and
every split afterwards is a subset sum. Verified exact against histograms built directly from the
same subsets. The published-τ baseline is recomputed on the *same held-out tiles*, so both sides
are measured on identical pixels.

**Broke — the objective itself, on OpenEarthMap.** Five folds gave OEM **+5.80 mIoU** but real
classes **−1.77**, background **+53.93**. Background there sits at 17.13 IoU with 17.33% precision,
so ~54 points are available from one class, and a coordinate ascent maximising *full* mIoU trades
away road (−2.14) and building (−1.20) to collect them. **It optimised exactly what it was asked
for; the ask was wrong.** `--objective real` now excludes the catch-all from what the fit
maximises while still *reporting* full mIoU.

**The result (`WEEK3_RESULTS.md` §9b):**

| | LoveDA, 5-fold |
|---|---|
| **Δ mIoU** | **+1.18 ± 0.45**, every fold positive, worst **+0.84** |
| land cover | **+8.30 IoU** aggregate |
| catch-all | **−0.01** — untouched |
| `water` | **+6.78** at fitted τ **0.195** vs global 0.5 |
| share of the +1.46 oracle | **81%** |

Under the corrected objective OEM shows **land cover +12.45 with full mIoU flat** — background
pays for all of it. A caveat about the benchmark, not the method.

**Calibration cost: ~200 labelled tiles** for a reliably positive draw; **below 50 it actively
hurts.**

**Scope limit, and it cuts into the paper's mechanism.** Fitting on LoveDA *train* and evaluating
on *val* gives **−0.12**, because those splits differ **2.04× in discard rate (14.54% vs 29.68%)
at an essentially identical background share (35.8% vs 36.1%)**. Two consequences, both recorded:
calibration data must come from the evaluation distribution, and — more importantly —
**background share cannot be the sole driver of the residual, since holding it constant doubles
the residual.** That supports the *confusability* reading over the *share* reading, and it means
**29.68% is a LoveDA-val number, not a LoveDA number.**

### Afternoon — 14:45–16:26: end-to-end through the real pipeline (`0818fdc`, `e0ac9f9`) ⭐

**Tried:** proving the +1.18 is not just arithmetic on a cached histogram. The segmentor's
`prob_thd` now accepts a scalar (bit-identical to the published line, so the 47.37 gate is
preserved *by construction*) or a per-class vector indexed by the argmax class, with length checked
against `num_cls` — a misaligned vector would apply water's τ to forest and still print a plausible
mIoU. `verify_perclass_tau.py` checks equivalence on CPU over 20 random threshold vectors before
spending 25 GPU-minutes. `tau_deploy.py` fits, writes the held-out split, emits the config, and
prints the mIoU the GPU run must reproduce.

**Number:** fitted on **200 calibration tiles**, predicted **47.16 → 48.35** on the 1469 disjoint
tiles. `eval.py` measured **47.16 → 48.35**. Every per-class delta agrees to **≤ 0.04**, inside the
float16 cache noise called in advance. **The histogram is now validated as an instrument, not just
as arithmetic** — every τ sweep, oracle bound and cross-validation in §9a/§9b rests on it.

**Broke — a bin-edge bug the test found.** `confusion_at` built its bin edge with
`(tau * nbins).astype(int)`, which **truncates**: `29/200*200` is `28.999999999999996`, so it
scored a threshold one bin below the one it reported. Now `np.rint`. **No recorded number
changes** — 7 of 201 grid values are affected and none was ever chosen — but a *deployed* threshold
could have gone wrong, which is exactly what this step exists to catch.

**Two things recorded rather than smoothed over:** background gains **+0.85** here against −0.01 in
the 5-fold (10% of the total, not 110% as in the OEM artefact) — so §9b's "background untouched" is
a property of that protocol, not of the method. And **`road` LOSES 0.53**: the fit raised its
threshold on the calibration tiles and it did not transfer. **A per-class rule can hurt a per-class
result.** This run is one fit at n=200 on the learning curve (+0.79 ± 0.35), not the 5-fold
protocol; that it also lands at +1.18 is a coincidence of two protocols, and they are quoted
separately.

Also dropped the stale committed `measure_discard_rate.py.bak`, and routed `--tau` through
`set_prob_thd` so a vector from a config cannot survive a scalar override.

### Afternoon — 16:26–16:41: the impossibility argument refuted and rebuilt (`2e10b8f`, `c022e28`, `8e54fcf`) ⭐

**Tried:** eliminating the rule a reviewer would propose. §9a's argument rested on three rules that
all describe how the model's **scores are distributed** (Otsu, confidence percentile, presence).
None asks how often the model is **right**. Cross-head agreement does.

The signal was not in the cache — `fused = max(P_sem, P_inst_agg)` destroys the distinction — so
this needed instrumentation: the segmentor now carries `P_inst_agg` and `P_sem` separately
(`-inf` as the identity for `max`, so a head that never fires stays distinguishable from one
scoring 0.0), and the cache keeps each head's own top-1. `precision_proxy.py` tests eight
label-free proxies against three label-derived targets, screened by Spearman with an **exact
permutation p over all n! relabelings**, because at 6 classes |ρ| = 0.6 is not evidence.

**Broke — my own stated reason (`WEEK3_RESULTS.md` §9d).** `mean_conf` ranks the six LoveDA classes
by precision at **ρ +0.943, p 0.017** by exact enumeration of all 720 relabelings. **So precision
IS predictable without labels** — SAM 3 is rank-calibrated across classes, which the baseline does
not report. And it **buys nothing**: −0.18 mIoU, with no proxy beating the random control's p95 of
+0.58.

**The restated bound — and it is a real argument now, not a restatement:**

> The right per-class threshold solves a **coupled multi-class IoU objective.** Raising one class's
> τ moves pixels into background and changes every other class's optimum. **No per-class scalar
> can express that, measurable or not.**

The relation is not even monotone — water 88.5 → 0.175, road 68.5 → 0.675, barren 55.6 → 0.375 —
and **ρ(precision, oracle τ) = −0.429, p = 0.419**. This explains *why* the 6-parameter fit works
and every 1-parameter rule fails, rather than merely recording it.

Cross-head agreement is still pending its GPU re-run, but **the coupling argument predicts it fails
regardless of how good a precision estimate it is — written down before the number.**

### Numbers to remember from today

- ⭐ **the method: LoveDA +1.18 ± 0.45 mIoU, 5-fold, every fold positive, worst +0.84**
- land cover **+8.30**, catch-all **−0.01**, `water` **+6.78** at fitted τ **0.195**
- **81%** of the +1.46 oracle bound
- end-to-end: predicted **47.16 → 48.35**, measured **47.16 → 48.35**, per-class ≤ 0.04
- calibration cost **~200 tiles**; below 50 it hurts; train→val **−0.12**
- `mean_conf` ranks precision **ρ +0.943, p 0.017**; ρ(precision, oracle τ) **−0.429, p 0.419**
- OEM under the corrected objective: land cover **+12.45**, full mIoU flat
- iSAID background share: **97.11%**

### Open at end of day

1. **Cross-head agreement awaits its GPU re-run.** The coupling argument predicts it fails; the
   prediction is on record before the number.
2. **iSAID cannot run yet.** `ValidationData/val` holds 458 masks and **no images**; the DOTA-v1.0
   val tiles are a separate download. The pre-registration is locked in regardless.
3. **Share vs confusability** — still the paper's central risk, but no longer symmetric: today's
   train/val comparison (2.04× discard at identical background share) already **favours
   confusability**. iSAID settles it.
4. **`road` −0.53 in the deployed run** — a per-class rule can damage a per-class result. Needs a
   sentence in limitations, or a fix.
5. Potsdam's `bg_idx` / catch-all mismatch — flagged, not resolved.
6. `WEEK3_RESULTS.md` gives OEM's baseline as **44.19** (§7, §12) and **44.16** (§9a). Reconcile —
   44.19 is what is compared against the published 42.9.

---

## 2026-08-27 (Thu) — OpenEarthMap; the claim becomes a two-dataset mechanism

**11 commits.** The second dataset landed and changed the paper from a negative result into a
mechanism.

**Tried:** de-LoveDA-ing the entire codebase, then running OEM end to end.

`labels.py` is now the single source of class identity — names resolved from mmseg's
`dataset_meta` or the prompt file (a **line** is one class; commas separate synonyms, so
`building,house` is one class, not two), written into the `.npz` cache, read back by every
downstream script. **`background` is located by name, not by position**, because the whole project
is about pixels assigned to it and an off-by-one there would invalidate every number silently.
Regression-checked against pre-refactor values: `atom_quality` purity 0.807 / ceiling 80.6%,
`prior_ceiling` 3.5% reachable, `build_m_global` matrices `np.allclose`.

**Broke — five LoveDA assumptions, four of them silently:**

| assumption | what would have happened |
|---|---|
| `reduce_zero_label=True` | OEM's raw 0 **is** `background`; `valid = gt > 0` would have **deleted every background pixel** — the exact class this project is about. No crash. |
| class ladder hardcoded LoveDA **mask values** | `[2]` labelled "building" names **`grass`** on OEM. Clean table, wrong row labels. No crash. |
| `.png` hardcoded | crashed against a directory of `.tif` — the only loud one |
| `NCLS = 7` | "cannot reshape array of size 65 into shape (7,7)" |
| f-string followed by a parenthesised conditional | `TypeError: 'str' object is not callable`. Python had printed a `SyntaxWarning` and **I ignored it.** File now compiles clean under `-W error::SyntaxWarning`. |

Also: a run reported **"0 images"** and continued all the way to a report. An empty input should
never produce a report; it now `SystemExit`s with cwd, path existence and the layout mismatch.

**Broke — the filesystem.** `ln -s target dest` creates the link *inside* `dest` when `dest`
already exists, producing `images/val/val → images/val`. Use `ln -sfn`. The tell was a file count
of **385** where 384 was expected.

**Numbers:**

| | LoveDA | OpenEarthMap |
|---|---|---|
| tiles / τ | 1669 / 0.5 | 384 / 0.1 |
| baseline mIoU | 47.38 *(pub. 47.4)* | **44.19** *(pub. 42.9, +1.29)* |
| `background` share of GT | **36.1%** | **0.84%** |
| real-class pixels discarded | 29.68% | **3.78%** |
| catastrophic tiles (≥99%) | 198 | **0** |
| corr(`spres_max`, discard) | −0.750 | **+0.094** |
| best detection AUC | 0.622 (texture) | **0.913** (`conf2`) |
| region `mean_conf` AUC | 0.576 | 0.798 |
| detection base rate | 43.1% | 82.7% |
| SLIC oracle ceiling | 92.8% | 82.9% |
| honest recovery Δ mIoU | +0.04 | **+2.28** ⚠️ |

> **Presence-gated pipelines discard heavily into a catch-all class when the dataset provides one,
> and the residual is detectable exactly when it does not.**

**And the day's most important decision: refusing OEM's +2.28.** The per-class decomposition
(`113b3b4`) showed `background` **+22.67**, real classes **−2.11**, `building` **−3.75** —
damaging the baseline's best class. A background-assigned real-class pixel is *already wrong*, so
relabelling it either fixes it (27.5%) or leaves it wrong elsewhere, while `background` sheds 13.8M
false positives either way. Averaged over nine classes that reads as +2.28. **The method makes
land-cover classification worse.** Recorded as "never quote +2.28 without the per-class table".

**Two LoveDA claims relabelled as dataset-specific:** the presence-collapse correlation (−0.750,
198 catastrophic tiles) does **not** replicate on OEM, and **29.68% is not a general figure**.

---

## 2026-08-25 (Mon) — `M_global` built, validated, and found not to earn its place

**11 commits.** Week 3's method was built and killed in one day.

**Tried:** `build_m_global.py`, `validate_m_global.py`, `sweep_mining_tau.py`, `prior_ceiling.py`,
`selective_recovery_miou.py`, `recoverability_signal.py`, `atom_quality.py`, `atoms.py`.

**Numbers:**

- **Gate 1 initially failed** with background included — Spearman **−0.110**, 18/42 sign flips.
  Dropping background from both sides → **+0.311**; mining at τ=0.70 → **+0.757**, 6/30 flips, all
  on pairs GT calls ≈ chance. Circularity retired at **−0.257**.
- Mining τ sweep: **fidelity rises as coverage collapses** — ρ +0.418 at τ=0 (165% coverage) to
  **+0.757 at τ=0.70 (5% coverage)**. The prediction that threshold starvation was the problem was
  wrong: low-confidence pixels are noise, not sparse signal.
- **Gate 2 fails against ground truth too.** A *perfect* matrix would **reinforce** the baseline's
  top confusions (forest→agriculture +0.32, water→agriculture +0.25). Adjacency and confusability
  are the same signal.
- ⛔ **Ceiling test:** neighbour vote alone **48.4%**, best mined mixture 48.6%, **oracle GT matrix
  48.7%**. A perfect co-occurrence matrix adds **0.3 points**. Works only where 4+ classes border
  the region (+2.01 mined / +4.22 oracle) — **10% of the residual**.
- ⭐ **Atomisation settled:** connected components ceiling **72.8%**, SLIC **92.8%**. Pixels in
  unlabelable atoms 12.5% → 1.1%. The largest connected component was **an entire tile**.
- ⛔ **Detection:** nine signals, AUC **0.434–0.622** against a 43.1% base rate and a ~0.53 floor.
  `P_fused` before gating scores **0.559** — *worse* than the gated score, so presence gating is
  not hiding the signal.
- Selective recovery: honest **−6.19**, oracle **+3.62**, honest + best filters **+0.04**.
  Decomposition: oracle 61.3M correct / 48.0M wrong vs honest 59.5M / 228.0M — **same correct
  count, 4.7× fewer wrong.**

**Broke — a supervision leak in my own scoring script (`a0b39cb`).** The first version scoped
regions to `(gt >= 2) & (base == 1)`, only pixels GT says are real classes — handing the method
advance knowledge of where to look and immunity from damaging true background. It produced a
plausible, quotable **+3.47 that was not a result**. `--regions oracle` now reproduces it
deliberately, labelled as an upper bound.

**Broke — a hypothesis, instructively.** Per-class vote reliability on the oracle scope (building
86.8%, water 69.8%, forest 21.9%) **did not transfer** to the honest scope, where every class sits
at 35–43%. It was never a property of the class; it was a property of the oracle.

Added a hard **0.50 mIoU bar** to `selective_recovery_miou.py` so +0.04 cannot be reported as a win.

---

## 2026-08-23 (Sat) — housekeeping

One commit: trailing newlines in `measure_discard_rate.py`. No measurements.

---

## 2026-08-21 (Thu) — the correction day

**18 commits — the highest-value day in the project.** Three of my own claims died.

**Tried:** committing the empirical core, instrumenting it, then auditing every load-bearing claim.

- `measure_discard_rate.py` committed at last, with `reference/` pinning the exact baseline code
  behind 47.38. Until this, the project's empirical core existed on one untracked filesystem.
- Instrumented run **passed the validation gate exactly**: mIoU **47.37**, discard **323,184,908
  (29.68%)**, per-image mean/median/max **33.79 / 18.51 / 100.00** — every figure identical to the
  pre-instrumentation run. Patch is observation-only. `.npz` cache written for all 1669 tiles, so
  every future τ and ablation became a numpy pass instead of a 25-min GPU run.

**Broke — my own null model (`faf4f8e`, `c5791b9`).** `ANALYSIS §4`'s PMI compared a **boundary**
observation against an **area** marginal, systematically inflating high-perimeter classes.
Correcting it moves per-pair values ~0.9 bits and flips 5 signs.

- ⛔ **"Road is a hub" REFUTED** — it was measuring road's perimeter. `road–barren` +2.32 → **+0.17**,
  `road–forest` +1.96 → **+0.06**. The real hub is **agriculture** (row variance **0.04**).
- ✅ Premise **survives, restated**: mean |PMI_bnd| **0.574 bits vs a 0.003 permutation floor —
  216×** (not the published 1.3–1.7).
- ✅ **§4.4 survives** — hierarchical M still required: 10/15 sign flips urban vs rural, mean |diff|
  0.664 bits.
- ✅ `building–water` **−2.83** survives as the strongest constraint.

**Broke — my own causal claim (`e89bf24`).** The `--no-presence` counterfactual **refuted**
presence-head collapse as a *cause*: mIoU 47.37 → **35.39 (−11.97)**, and decisively
**corr(`spres_max`, recovery) = +0.018** over the 198 catastrophic tiles. If gating were
suppressing recoverable evidence, the lowest-presence tiles would recover most. Healthy tiles went
0.46% → **54.11%** discard. Presence gating is a **correlate, not a cause** — do not put a causal
claim in the paper.

**Found the real mechanism instead.** Median `S_pres(background)` = **0.022** against 0.45–0.91 for
every real class. SAM 3 essentially never detects `background` — it is LoveDA's catch-all, not a
visual concept. **This inverts SegEarth-OV3's stated motivation for gating**, and unlike the causal
claim it is measured.

**Broke — a terminology assumption (`81d8d73`, `b4ff65c`).** "Assigned to background" is **not** the
same set as "discarded by τ": **94.0%** fell below τ, **6.0% (19,378,177 px)** had `conf ≥ τ` and
background won the **argmax** — **all of it water, in 24 tiles**, and **unreachable by any τ**. 20
of those 24 are catastrophic tiles. Cached `conf` is float16, so τ-boundary counts differ by
100,493 px (0.031%) — use float32 before any fine sweep.

Also filled §7.2/§7.3 exactly at all three τ (per-class counts sum to exactly 323,184,908 — a
fourth independent consistency check) and committed `results/week2/tau{0.5,0.3,0.1}/`.

---

## 2026-08-20 (Wed) — diagnostics written up

**5 commits.** Discard-rate visualisations, confusion-matrix charts, class composition analysis,
presence-head diagnostic docs, `week2wrapup.md`. Documentation day; no new measurements.

---

## 2026-08-18 (Tue) — baseline reproduced ✅

**5 commits.** The gate that makes every later number meaningful.

**Tried:** `python eval.py ./configs/cfg_loveda.py` on 1669 LoveDA val tiles.

**Number: mIoU 47.38 against the paper's 47.4 (Δ 0.02).** 0.85 s/image, ~24 min wall, **6115 MB
peak** on a 16 GB RTX 2000 Ada at native 1024×1024. Mini run on 20 images gave 38.97 — filename-
ordered and unrepresentative.

**Broke — the environment, for most of a day.** Three constraints intersect at exactly one point:
SAM 3 needs torch ≥ 2.3; mmcv has prebuilt wheels only for torch 2.1–2.4; mmseg 1.2.2 asserts
`mmcv < 2.2.0`. Resolution: **torch 2.4.1+cu121 · mmcv 2.2.0 (prebuilt wheel) · mmseg 1.2.2 with
`MMCV_MAX` patched to 2.3.0.** `mmcv-lite` is unusable (mmseg eagerly imports compiled CUDA ops);
source builds fail (system nvcc 13.3 vs torch's 12.1). Captured in `scripts/setup_env.sh` — **do
not rebuild by hand.**

**The per-class table is the premise, visible in the baseline's own metrics:** water 89.5 precision
/ 54.7 recall (**+34.8**), background 56.9 / 69.4 (**−12.5**, the inverse), building −1.4 and road
−1.0 balanced. The weakness is confined to amorphous "stuff".

---

## 2026-08-12 (Wed) — the premise, measured

**7 commits.** ROADMAP, ANALYSIS, SETUP_SAM3 written; the co-occurrence premise tested before
anything was built on it.

**Tried:** `sam3_smoke_test.py --raw` (dumps `forward_grounding` outputs, wrapped in bfloat16
autocast), then `cooccurrence_gt.py` over LoveDA val GT masks.

**Numbers:**

- **Fragmentation asymmetry confirmed on our own data:** `building` → **14** instance masks
  (0.51–0.77); `road` → **2** (0.81–0.85) despite presence **0.957**. SAM 3 resolves countable
  "things" and collapses on amorphous "stuff" — SegEarth-OV3 Fig. 1, reproduced independently.
- **Co-occurrence premise holds:** mean |PMI| 1.3–1.7 bits against a **0.004** random control.
  *(⚠️ superseded 21 Aug — the null model was mismatched. Quote **0.574 vs 0.003** instead.)*
- Six of fifteen class pairs flip sign urban vs rural → hierarchical M required.

All required tensors reachable via `model.forward_grounding()`; the public `Sam3Processor` API
discards most of them. Tiles must be square — SAM 3 resizes to 1008×1008.

---

## 2026-08-11 (Tue) — project start

Initial commit. Environment diagnostics (`check_env.sh`, `diagnose_gpu.sh`).

## 18 Oct 2026 — new direction: context spillover in SAM 3 (pre-registered, not run)

- Why: the context gain (+4.25 Potsdam) and the presence transplant (`car` −26.7) suggest that
  S_pres is a frame-level switch. If so, a surround rich in class k should put k on pixels that are
  not k. Prior art checked (Rosenfeld 2018, Shetty 2019, CAFE 2605.09591, 2607.09583, 2608.05983):
  none measures dense, class-specific spillover from natural surrounds with an exact
  gate-vs-evidence split, or ties it to RS tiling.
- Built `scripts/context_spill.py` (11 frames per tile: flat, rich-in-k, poor-in-k from other
  source images; P_fused and S_pres read off the segmentor; recombination gate),
  `scripts/test_context_spill.py` (G-SYNTH PASS: null S=0 and kill fires; presence fake → P5 ✅;
  dense fake → P5 ⛔), `scripts/spill_status.sh`, `prereg/predict_context_spillover.md`.
- Next: one ~55 min GPU run on Potsdam val, 308 interior tiles.

## 18 Oct 2026 — spillover pilot scored (Potsdam): partial, two large effects

- Gate 0 px. P1 ⛔ 2 of 5 (building +3.89, grass +8.43 pp; road +1.05 n.s.; tree, car null). P2–P6 ✅.
  Branch: partial → per-class report, no phase 1 without a new prereg. `SPILLOVER_RESULTS.md`.
- Grass-rich surround paints +10.2 pp grass on grass-free tiles; building's effect is all presence gate,
  grass's mostly dense evidence.
- Pre-registered the Vaihingen replication (val+train, same settings, per-class bars V1–V5). Added
  `--splits` and the Vaihingen scorecard to `context_spill.py`; `spill_status.sh` takes the dataset.
- The run log was not committed (`*.log` is gitignored); the status script now copies it as `*_run_log.txt`.
- Vaihingen launch 1 stopped before inference: no ≤1%-road surround exists (road is in every ring).
  Amendment A1 (before any outcome): poorest-10 fallback only where no window meets the bar; Potsdam
  draws unchanged; surrounds now chosen up front with per-class fallback counts in the log.

## 18 Oct 2026 — spillover Vaihingen scored: pattern replicates, size and route do not

- V1 ✅ (grass +1.03, building +1.49 pp), V2 ✅ (tree −0.06, car +0.05), V3 ⛔ (building route is dense on
  Vaihingen), V4 ✅, V5 unscorable. Branch: the class pattern replicates across sensors.
- Effects are 3–8× smaller than Potsdam, partly from dose (small images; A1 fallback for road/building), and
  the gate/dense route flips for both classes. Grass recall +11.9 on both datasets.

## 18 Oct 2026 — CLIP contrast for spillover and context pre-registered (`prereg/predict_spillover_clip.md`)

- SegEarth-OV (published Potsdam config) on every 2nd pilot tile (154, all 14 images), identical surrounds,
  plus tile-alone and real-window arms for both pipelines. C1: CLIP spills < ½ SAM 3 (grass, building);
  C2: CLIP's context gain c − f < ½ SAM 3's; C3 (low confidence): CLIP contrast via [CLS] bias subtraction.
- `context_spill.py` gained `--backend mmseg`, `--arms`, `--thin`, `--img-dir/--ann-dir/--rzl`, `dirs`,
  `compare`; synthetic gate extended (thinned runs reproduce unthinned surrounds exactly; compare runs).
  Runner `scripts/run_spill_clip.sh`; `spill_status.sh clip`.

## 19 Oct 2026 — CLIP contrast scored: the gain is generic, the hazard is SAM 3's

- Launch failures before any frame: conda hook under `set -u`, SegEarth-OV's `name_path` key, and mmseg's
  `init_model` injecting `pretrained`. All three fixed; the runner now smoke-tests the real model first.
- C1 ✅ (CLIP does not spill: grass +0.12, building −0.19 vs SAM 3 +7.51, +3.54), C2 ⛔ (CLIP's context gain
  +5.04 vs SAM 3 +5.97; a → c +4.53 vs +4.49), C3 ⛔. Branch: context gain generic, spillover SAM 3's.
- Added a descriptive (not pre-registered) inner/border and per-class context table to `compare`.
- Descriptive inner/border table read (`39b8233`): SAM 3 c − a inner +4.92 / border +4.36, CLIP +4.19 / +4.65.
  SegEarth-OV resizes to 448 px, so its 224 windows span half the tile in the real-window arm: CLIP sees the
  neighbourhood everywhere, gains, and still does not spill. CLIP loses car (−5.92), likely resolution
  (unmeasured). Paper's CLIP section filled; only the author-block `\todo` remains.

## 19 Oct 2026 — four-pipeline context family pre-registered (`prereg/predict_context_family.md`)

- Adds ConInfer (CLIP + per-scene DINOv3 GMM) and ProC-SAM3 (SAM 3) to SAM 3 and SegEarth-OV on the same 154
  tiles and surrounds. F1: context gain c − a > 0 in all four; F2: spread ≤ 3.0; F3: ProC-SAM3 spills grass
  and building; F4 (low): ConInfer spills grass. New gate G0: arm a reproduces each recorded Potsdam cache.
- `context_spill.py`: `--backend procsam3` (shipped prompt pool frozen), `--ref-cache` same-model smoke check,
  `family` scorer. Tested with stand-in mmseg modules and in the synthetic gate (G0 exact on a matching cache,
  catches a corrupted one). Runner `scripts/run_spill_family.sh`; `spill_status.sh family`.
- Family run stopped at its same-model check: ConInfer alone agreed with its cache on 76.33%. Diagnostic
  (`coninfer_determinism.py`): deterministic (repeats 100%), but alone vs cache 78.74% and in its recorded batch
  of 8 vs cache 99.05% — ConInfer's GMM is fitted over the batch, so its output depends on batch-mates. ProC-SAM3
  smoke passed (100 / 99.93 / 100%). Amendment A1 before any frame was scored: all arms stay one frame per pass;
  new arm `ab` (tile in its recorded batch) for ConInfer, G0 read on it; batch effect ab − a reported, not scored.
  Side effect: every ConInfer number in the project is at batch 8 (theirs 50) — untested candidate for the
  reproduction gap.
- ✅ Family run scored (ConInfer 18.6 min, ProC-SAM3 84.6 min). G/G3/G0 ✅. F1 ✅ (+4.49 / +4.53 / +5.31 / +2.75,
  all CI > 0), F2 ✅ (2.56), F3 ✅ (ProC-SAM3 grass +8.45, building +4.21), F4 ⛔: ConInfer's S_k is significantly
  negative for every class (contrast, not "no spill"; the F4 branch text does not fit — recorded post hoc).
  ConInfer batch effect +6.18 (in batch 52.85 vs alone 46.67). Added a descriptive recall / inner / absent-class
  table to `family`; re-score from records, no GPU.
- Descriptive family table read: ConInfer's surround contrast costs the tile its own class (grass recall −41,
  tree −38). Read Lim et al. (IEEE Access 2026, Dual Context-Conditioned OVSS): closest prior art, context from
  other windows inside the benchmark image; ours is outside it. Paper's novelty claim and related work rewritten,
  5 refs added; CONTEXT_PADDING_RESULTS §12. Vaihingen family pre-registered (VF1–VF6) with G0 reference caches
  made by each pipeline's own eval code; runner `run_spill_family.sh vaihingen`; ref_confusion now reads the
  tiles a reference holds (≥ 20); procsam3_cache.py takes --img-dir/--ann-dir. Synthetic gate passes.

## 19 Oct (late) — Vaihingen family: ProC-SAM3 reference stopped on its prompt pool
- ConInfer Vaihingen G0 reference cached (val, batch 8, mIoU 28.43, rule check 0 px).
- ProC-SAM3 reference refused to start: `cfg_vaihingen.py` names `…_pgrf_max_expanded_prompt_pool_hybrid_strict.pkl`,
  which the repo does not ship; it ships `cfg_vaihingen_expanded_prompt_pool_hybrid_strict.pkl` (same mismatch for
  every dataset). Not a pipeline fault of ours; the frozen check did its job.
- Fix: `scripts/make_procsam3_local_cfg.sh` writes `cfg_<DS>_local.py` changing only the pool path, called by the
  runner when no local config exists. Prereg amendment A1 committed before any experiment frame.

## 20 Oct — Vaihingen four-pipeline family scored
- Ran clean after the ProC-SAM3 pool fix (A1). Gates all ✅ (G0 on 113 val tiles, Δ ≤ 0.02).
- VF1 ⛔ (SegEarth-OV c − a −3.57), VF3 ⛔, VF5 ⛔; VF4 ✅ (ConInfer contrast, 4/5), VF6 ✅ (batch +1.93).
- Scorer bug: `family` always printed the Potsdam F-lines and "Potsdam tiles". Added `--scorecard vaihingen` (VF1–VF6 +
  this prereg's branch table) and `--dataset`; runner and spill_status pass both. Verified against the run's numbers.
- Follow-up pre-registered (`prereg/predict_clip_rescale.md`): is SegEarth-OV's Vaihingen c − a −3.57 resolution or
  context? `context_spill.py run --resize-factor auto` (Resize scale_factor = the config's own factor on a tile, 0.875),
  arm `f` alone, `--max-tiles` early check, new `rescale` scorer (G-a: arm a bit-identical to the recorded run).
  Runner `scripts/run_clip_rescale.sh`, status `spill_status.sh rescale`. Synthetic gate extended; G-SYNTH PASS.

## 21 Oct — SegEarth-OV resolution vs context, scored
- Gates all ✅ (arm a identical to the recorded run on every tile). R1–R5 all ✅.
- Vaihingen c − a −3.57 → +0.61 at matched scale: the loss was resolution. Potsdam +1.76 at matched scale, but the
  half-resolution window was better there (−2.77): part of the recorded +4.53 is a coarser view, not neighbourhood.
- ConInfer at matched scale pre-registered (`prereg/predict_coninfer_rescale.md`). `rescale_factor` now also handles
  an exact (keep_ratio=False) resize that keeps the aspect ratio, refusing one that does not; `rescale --scorecard
  coninfer`; runner `scripts/run_coninfer_rescale.sh`; `spill_status.sh rescale coninfer`. G-SYNTH PASS.
- ConInfer rescale smoke test crashed on the 1024 frame (`view(784, 6)` on 3136 × 6). Cause in ConInfer's code: its
  DINOv3 branch re-opens the frame and applies its own fixed `Resize((448, 448))`, so CLIP (56²) and DINO (28²) grids
  no longer pair. Fix: `rescale_dino` gives the DINO transform the same factor (bit-identical on a 512 tile; refuses a
  DINO resize that differs from the test pipeline's). Prereg amendment A1 before any experiment frame. The smoke test
  caught it before any GPU hours; G-a on the first 3 tiles still guards the full run.

## 21 Oct — ConInfer at matched scale, scored
- Gates ✅ (arm a identical on every tile, both datasets). Q1–Q4 all ⛔: c − a −7.70 Vaihingen, −4.90 Potsdam at
  matched tile scale (was +3.52 / +5.31). The four-pipeline matched-scale claim narrows to three.
- Post hoc: the 896 flat arm also collapses, so a larger whole-image input degrades ConInfer itself; not separable
  from context with its unmodified code. Not chased (a sliding-window ConInfer would be a different pipeline).

## 21 Oct — context feasibility checks for iSAID and LoveDA (CPU, no model)
- `scripts/context_dataset_check.py` + runner `scripts/run_context_check.sh`. Decides, before any GPU time, whether
  the context protocol can be run on two more benchmarks.
- iSAID: mmseg v1.2.2's converter names patches `P####_y0_y1_x0_x1` (896, stride 512), so context is the source
  image; the check replicates the grid from the full-image masks and reports how much real context each patch has.
- LoveDA: tiles have no positions; mutual-best edge matching with a ratio test. The threshold is fixed on controls
  (LoveDA's own tiles cut into quadrants, scored on internal seams only; Potsdam, whose names carry boxes), never on
  the real tiles. Feasible iff ≥ 50% of val tiles sit in a complete 2×2 block and ≥ 99% of closed squares agree.
- Self-test PASS (synthetic scene recovered exactly; pure noise 0 links). Two flaws caught while testing: the
  synthetic's FFT wrap-around made edge tiles truly match (fixed in the synthetic), and the quadrant control would
  have counted true cross-tile abutments as errors (now scored on known seams only).
- First workstation run (`1eeb470`): iSAID 97.1% of 11,644 patches have ≥ 25% real context in a 1408 window (from
  the masks; stands). ⛔ Its "DOTA images found" was wrong: the runner took `~/data/isaid/ann_dir/val` (converted
  label maps) for images, so the ✅ about images on disk is void. Fixed: the script rejects single-channel or
  few-valued files as images, and the runner skips ann_dir/mask paths. DOTA-v1.0 val images are still needed.
- LoveDA stopped at the controls (real tiles never matched): quadrants 1.000 precision, but Potsdam 0.936. Cause, the
  same flaw already fixed in the quadrant control: Potsdam's source images are neighbouring patches of one mosaic,
  so a border tile can truly continue into another image, and name-based truth calls that false. Fixed before any
  LoveDA real tile is matched: Potsdam scored on edges whose partner the names give; links from other edges are
  reported as "plausible cross-image" vs "elsewhere", and the operating ratio now also requires ≤ 1% "elsewhere"
  (stricter, not looser). Feasibility rule unchanged.
- ✅ LoveDA reassembles (`results/context_check/loveda.md`): operating ratio 0.9 (quadrants precision 1.000; Potsdam
  1.000 on known seams, 228 plausible cross-image links, 7 elsewhere = 0.2%). 92.6% of val tiles in a complete 2×2
  block, 75.0% with a full 3×3, 0 conflicting squares. Mosaics: roads/rivers continuous; component 7 is one whole
  scene. ⛔ But two false joins visible: component 0 = a val scene and a train scene meeting at black no-data
  corners (black edges match perfectly), component 1 = a 16-tile train strip on a val scene. Fix: edges ≥ 50%
  no-data or flat are refused; report now counts val–train links and mixed components. Re-run before quoting.
- ✅ Re-run with no-data edges refused (626 of 16,764 edges): the black-corner join is gone (component 0 splits into
  304 + 300). LoveDA val: 91.7% of tiles in a complete 2×2 block, 74.6% with a full 3×3, 0 conflicting squares, 30
  components (largest 637, 336, 320, 320, 319, 304, 304, 300). Only ONE val–train link in ~7,500, and its mosaic
  (component 1, a 16-tile train column of another acquisition) is visibly false: val and train scenes never touch,
  as LoveDA's region-disjoint split implies. Decision: LoveDA context windows are built from val tiles only (no
  pool), which removes that link. iSAID deferred (DOTA images not on disk; ~97% catch-all), recorded as future work.

### 22 Oct — LoveDA context: layout code + pre-registration (before any GPU frame)
- `context_spill.py run --layout`: tiles placed from `results/context_check/loveda_map.json` (val tiles only), each
  component read lazily (`LayoutCanvas`; the largest is 27×23 tiles, ~2 GB if built whole); a window touching a hole
  refuses. `--eligible-window` makes the 2048 and 1536 runs score the same tiles. Arm c now asserts, for every
  dataset, that the window's centre is byte-identical to the tile. `--per-area 0` = all eligible tiles.
- New `context` scorer: gates (layout sha, complete, G, G-t, G0 vs the recorded cache), L1–L5, both metrics, inner
  region, per component, cluster sensitivity, rural/urban (descriptive).
- ⚠️ Only 4 components hold eligible tiles (525/252/238/221), so a component jackknife has 3 df. Primary cluster = 4×4
  tile blocks inside a component (102 blocks), with 2/8/component sensitivity and L5 (sign in ≥ 3 of 4 components).
  The 4 components are 2 rural + 2 urban by id: the reassembly respected the domain split without being told it.
- Real map: 1,236 of 1,669 val tiles eligible at 2048 (and the same 1,236 at 1536). Synthetic `layout_check` PASS.
- Pre-registered `prereg/predict_context_loveda.md` (L1 c−f, L2 c−a at 2048 with LOW confidence because the window
  halves the tile below native for SAM 3, L3 c−a at 1536, L4 f−a, L5 components). Runner `scripts/run_context_loveda.sh`.

### 22 Oct — LoveDA context scored (`a0733e7`)
- All gates ✅ (G0 47.80 = 47.80 on 1,236 tiles). L1 c−f +2.19 ✅, L4 f−a −1.52 ✅, L5 4/4 ✅; L2 c−a +0.67 ⛔, L3
  c₁₅₃₆−a +0.93 ⛔ (CI > 0 only at 2×2 blocks; unit fixed at 4×4, stays ⛔). Branch: content gain only.
- Full mIoU c−a −2.26 (CI < 0): `background` IoU −19.84 (−11.77 already under the flat surround). Road/water/barren
  gain +4–6 from content; agricultural −5.82 and forest −2.16 lose to resolution.
- Reading: the 2× window helps SAM 3 where it lifts the tile to native (Potsdam/Vaihingen 512 tiles), not where the
  tile already fills the 1008 input (LoveDA 1024). Recorded in SPILLOVER_RESULTS §12 and the prereg outcome.

## 22 Oct 2026 (later) — the two papers merged into one audit paper

- New `paper_audit/` (main.tex, numbers_audit.tex, refs.bib, README). Organised around five unreported choices:
  threshold and label budget, vocabulary, crop, batch, statistical unit; budget table in the introduction.
- New numbers sourced from the realistic-eval and residual-check outcomes, RESOLVABILITY, GEO and CERTIFIED_MAPS
  results; all others reused from the two existing numbers files (only collisions \vaiPub, \vaiTiles, identical).
- Bibliographies merged (18 shared keys identical) plus 10 genre / spatial-validation references, to be verified.
- Build: 11 pages, 0 errors, 0 undefined references, 0 overfull boxes. Old folders kept as sources.

## 25 Oct 2026 — GSD pre-registered

- New direction chosen after the merge: does ground sampling distance decide which training-free pipeline wins?
  Motivated by SegEarth-OV3 losing to SegEarth-OV only on GID (4 m) and by the crop result's scale reading.
- `prereg/predict_gsd.md` (G1–G4, G1v, branch table), `scripts/gsd.py`, `scripts/run_gsd.sh`, `scripts/test_gsd.py`
  (GSD-SYNTH PASS). Committed before any degraded tile was run.
- Plan changes before commit: native ground truth only; ProC-SAM3 dropped (cost); scale × area factorial deferred.
- First launch stopped at LoveDA k = 1 before SAM 3 ran: `measure_discard_rate.py`'s data_root guard refused
  `~/outputs/gsd/...`. Amendment A1: `--derived-manifest` accepts a degraded dir only when its `gsd.py make`
  manifest names sources under the config's data_root and these exact img/ann dirs. Guard otherwise unchanged.
- Prior-art check for GSD (search snippets; full-text hosts blocked): GEO-Bench-2 already coarsens the same
  scenes (fine-tuned GFMs) and must be cited; no GSD sweep across training-free OVSS pipelines or GID-reversal
  explanation found. Recorded in `prereg/predict_gsd.md` §7.

## 27 Oct 2026 — GSD scored

- Run finished and pushed (36 pipeline × level runs, every G-cache within 0.01, G0 exact on all three datasets).
- First score printed G-t ⛔ on Potsdam/Vaihingen: SAM 3 stores prompt words, CLIP caches dataset names, same labels.
  Amendment A2 (after scoring, stated): compare class count + catch-all index. Re-scored, numbers unchanged.
- G1 ✅ LoveDA only (gap A −6.52), ⛔ Potsdam (gap GROWS +9.83); G2 ⛔ (+2.81 at 4.8 m); G3 ⛔ (calibrated gap flat on
  LoveDA, growing elsewhere); G4 ✅. Branch: per dataset; LoveDA's shrinkage is the published threshold. GID's
  reversal is not resolution alone.

## 27 Oct 2026 — resolution section written; eqcal released as a tool

- `paper_audit/`: Choice 6 (ground sampling distance), Fig. 2 (`scripts/fig_gsd.py` → `docs/fig14_gsd`),
  GEO-Bench-2 cited; six choices throughout. 12 pp, 0 errors / undefined / overfull.
- `tools/eqcal/`: numpy-only package (`pip install ./tools/eqcal`): tile format + writer, rungs A/B/C on shared
  draws, scene-unit jackknife and DEFF, report card with the six-choice checklist, `compare` that refuses
  mismatched draws. `python -m eqcal selftest` PASS; `tests/test_against_fair_eval.py` PASS (random, scene,
  separate-calibration draws: identical draws, rungs, τ, w, recovery). ⏳ Real-cache check on the workstation:
  `scripts/run_eqcal_check.sh` (re-runs on the recorded caches, compares with results/fair/*.json).
- eqcal real-cache check: 9 recorded runs; draws, ground truth, rungs A/B/C, fitted τ and w identical on ALL 9.
  5 fully PASS; on the 4 SAM 3 / ProC-SAM3 LoveDA/Potsdam runs only the recovery pixel counts differ, on 6 of 12
  draws (not quoted in the paper). Added a three-way check (`check_recorded.py --rerun-fair`,
  `RERUN_FAIR=1 bash scripts/run_eqcal_check.sh`) to tell a tool difference from caches changed after 18 Oct.
- Three-way check done (28 Oct): on the 4 runs, eqcal = fair_eval.py today exactly; both differ from the 18 Oct record
  only in rung-C recovery counts, ≤ 34 px (≤ 0.0003%). Tool verified; paper wording upgraded to "reproduces ... exactly
  on nine recorded runs". Cause (argmax ties under w) is a hypothesis, not tested.

## 28 Oct 2026 — audit wave 2 pre-registered: CPR-SAM3 and RSCLIP

- Searched 2025–26 training-free RS-OVSS methods for runnable public code. Usable: **CPR-SAM3** (`Libai247/CPR-SAM3`,
  unpublished manuscript, built on SegEarth-OV3) and **RSCLIP** (JSTARS 2026, built on SegEarth-OV). No code:
  ReAttnCLIP, DR-Seg. Excluded: ReSeg-CLIP (no dataset configs/vocabularies), CAFe-DINO (fine-tuned on COCO-Stuff).
- Read from the code before any run: RSCLIP's released config runs plain SegEarth-OV (`model_type='SegEarth'`); its
  LoveDA vocabulary adds one word (`water,river`). CPR-SAM3 emits labels only, fixes a different output family per
  dataset, and builds its prototype bank from the evaluation images (transductive, in its own README).
- `prereg/predict_audit_wave2.md` committed first (`34eeb1f`). Code: `scripts/cpr_cache.py`, `scripts/audit_wave2.py`
  (+ `test_audit_wave2.py`, AUDIT-WAVE2-SELFTEST PASS), `scripts/setup_cprsam3.sh` (env cloned from segov3, pinned
  packages checked), `scripts/run_audit_wave2.sh`; `coninfer_cache.py` now also imports RSCLIP's `segmentor`.
  ⏳ Needs the DINOv3 LVD-1689M ViT-L checkpoint on the workstation.

## 31 Oct 2026 — the label value of a published step (LEV), scored

- Wave 2 RSCLIP finished: R1–R4 ✅; Vaihingen −0.58 / −0.64 (no lead anywhere). CPR-SAM3 setup fixed (DINOv3 hub
  layout) but paused; wave 3 pre-registered (`99ec868`) and paused.
- `prereg/predict_label_value.md` committed before the script. `scripts/label_value.py` reproduces the recorded
  fair-eval draws and fits lever 1 on n = 5…200 calibration tiles (20 subsets per n per draw).
- Result: gates exact; L1 8 of 12 positive steps ≤ 200 tiles, L2 median 12, L3 backbone gap > 200 on 3/3, L4 lineage
  > 200 on 3/3. LoveDA: every CLIP step ≤ 17 tiles. `LABEL_VALUE_RESULTS.md`.

## 1 Nov 2026 — the price list, scored

- `prereg/predict_price_list.md` committed before the script. Context caches rebuilt (Potsdam 62.07, Vaihingen 63.54,
  exact); UAVid lowveg cache stride recorded (4). Vaihingen G2 failed on 34 edge tiles (odd window offset), A1
  committed before any price; base re-phased by exact label match.
- Result: all > 200 tiles — Potsdam context +5.04 vs +0.73 at 200 tiles, Vaihingen +3.51 vs +2.16, UAVid word +4.30
  vs +1.02. Q1–Q4 ✅. Figure `docs/fig_price_list`. `PRICE_LIST_RESULTS.md`.

## 1 Nov 2026 — label value on Vaihingen and UAVid, and the paper reframed

- `paper_audit/` rewritten around the price list: Fig. 1, new Sec. IV (LEV + price list), RSCLIP rows in the
  challenger table (8 pairs), "price the step" recommendation, limits, conclusion; numbers generated by
  `scripts/make_price_macros.py` into `numbers_price.tex`.
- v2 run (workstation, `run_label_value_v2.sh`): gates exact; L5–L8 ✅. Pooled 16 of 21 steps ≤ 200, median 4;
  Vaihingen lineage 4 tiles. Title changed from "A Dozen" to "A Handful of Labelled Tiles"; figure re-rendered.

## 1 Nov 2026 (later) — external reviews (ChatGPT, Gemini) and the response, part 1

- Read both reviews (uploaded as markdown). Accepted: split ambiguity, tile not a fixed unit, price intervals,
  full mIoU beside land cover, "not resolved" vs "worse", DINOv3 cited as DINOv2, compressed definitions, code
  availability, 200-tile justification, in-split calibration caveat. Not accepted: annotation hours (no data),
  "make evaluation scene-disjoint" (it already is; the paper never said so).
- Paper: Testbed protocol now separates the five-fold development protocol from the 3-draw equal-calibration
  protocol and states each dataset's scene separation; challenger table rebuilt on the same 3 draws for all 8
  pairs with full mIoU (generated, `\auPairRows`); claim narrowed to "no RESOLVED land-cover lead" (RSCLIP
  Potsdam +0.11 / DLRSD +0.25, scene CIs include 0; ProC-SAM3 Potsdam full +0.49 = catch-all); estimators and
  certificates defined; tile sizes/areas stated; code-availability macro `\codeAvail`; dinov3 bib entry.
- Pre-registered `prereg/predict_price_robustness.md` (B1–B5), code `--boot` in label_value.py / price_list.py
  (identity gate R0), scorer, runner `scripts/run_price_robust.sh` (CPU, workstation). Self-tests pass.

## 1 Nov 2026 (later) — price robustness scored, written up
- Workstation run (`run_price_robust.sh`): B1–B5 ✅. Equal-budget gap 17/21 ahead; LoveDA ConInfer step reverses.
  Paper Table II now carries intervals and the equal-budget gap; price list has intervals and the Potsdam word row.
- ConInfer citation verified (CVPR 2026 Findings); DINOv3 citation checked against the arXiv PDF the user supplied.

## 1 Nov 2026 (night) — ConInfer at batch 50 and LoveDA train-split prices, scored
- Workstation run (`run_b50_trainsplit.sh`); first attempt stopped at `set_cache_stride.py`, which assumed cached
  gt = label + 1 (false for reduce_zero_label, LoveDA); fixed (`fed68b5`), rerun reused every cache.
- C1 ✅ (39.79 vs published 39.33), C3 ✅ (batch effect +2.80 / +3.19), ⛔ C2 (Potsdam ConInfer-b50 +1.60 after equal
  calibration, 3/3 draws). T1–T3 ✅ (train-split prices 1–7 tiles dearer, median 4 → 5). B50_TRAINSPLIT_RESULTS.md.
- Amendment A1 (descriptive) committed before computing: scene intervals and batch-50 price (`run_b50_followup.sh`).
- Follow-up runner fix: a tilde inside a bash associative-array value is not expanded, so the batch-8 cache
  looked missing; paths now read from the fair-eval records (`b6e3e7e`).
- Qualitative context figure built (`14af98d`): `context_spill.py run --only/--save-masks` (self-test: named
  tiles reproduce their records, saved masks are the scored predictions), `fig_context_qual.py` select/check/render
  (tile = closest to the mean effect, fixed rules), `run_fig_context.sh`. Paper: Fig. ctxqual (included once the
  PDF exists) and three numbered definitions (decision rule, equal-budget gap, DEFF); 7 equations, 16 pages.

## 1 Nov 2026 — GID pre-registered (real 4 m sensor)
- `prereg/predict_gid.md`, before any GID download: SegEarth-OV3's published loss to SegEarth-OV on GID (42.2 vs 46.3),
  tested on real Gaofen-2 imagery under equal calibration. Data cut exactly as SegEarth-OV3's own converter
  (30 TEST_IMAGES, NirRGB bands [1,2,3], 1024 windows); calibration from every 4th other labelled image; vocabulary
  `background, built-up, farmland, forest, meadow, water` (theirs is unreleased, so no reproduction gate).
  H1 reversal at A (low), ⭐ H2 SAM 3 leads at C with a 30-image interval > 0 (from the simulation), H3, H4.
- `scripts/gid_prepare.py` (+ `test_gid_prepare.py`, PASS, incl. P0 equivalence against their converter),
  `scripts/run_gid.sh` (disk gate, prep, install, both caches, eqcal, pair, scorer), `scripts/gid_score.py`.
- Fix before any run: `gid_prepare.py` chose the calibration images from the images ON DISK, so a partial download
  would have changed the pre-registered split. It now selects from the masks (exactly prereg §1a), refuses if a
  selected image is absent, and `--list-needed FILE` lists the 30 + ~30 images to download. Self-test extended, PASS.
- GID run 1: tiles prepared, P0 (== their converter) and P2 passed; SAM 3 step refused by measure_discard_rate.py's data_root guard (tiles outside data/GID). Runner now reaches the tiles through a link $SEG3/data/GID -> prepared tiles (never replaces a real dir); guard kept.

## 2 Nov 2026 — GID scored
- `run_gid.sh` on the workstation (~4.7 h): P0 tiles == SegEarth-OV3's converter on both splits; G0 exact.
  H1 ✅ (+9.67 full at A), ⛔ H2 (land −15.12 → −5.82 [−9.21, −2.43] under equal calibration), H3 ✅, H4 ✅.
  Absorbed: `built-up` (SAM 3 7.88 → 59.58); survives: `farmland` −14.5, `meadow` −12.9. GID_RESULTS.md; paper GSD
  section, Table I, abstract, failed predictions and conclusion updated; 16 pp, 0 errors/overfull.

## 2 Nov 2026 — review v2 (ChatGPT): LoveDA blocks, calibration draws, paper and supplementary
- `prereg/predict_loveda_blocks.md` scored on the reassembled layout: id blocks are not spatial (12% of adjacent
  pairs share a block vs 6% random; 36% of evaluation tiles touch a calibration tile vs 37% random split).
- `prereg/predict_calibration_draws.md` (+A1) written; A1 scored here (LoveDA pair verdicts unchanged, 4 of 4).
  Code: label_value `--draws/--nested/--group-map/--scene-map`, resolve_test and audit_wave2 `--scene-map`,
  self-tests 7–8 pass. Runner `run_calibration_draws.sh` pending on the workstation.
- Paper: dataset roles table, LoveDA split restated, censored intervals, two medians, calibration-tile price,
  GID as external check, student recipe, repository URL. 17 pp, 0 undefined/overfull.
- New `paper_audit/supplementary.tex` (8 pp), every table generated by `scripts/make_supp_tables.py`.

## 2 Nov 2026 — calibration draws scored and integrated
- Workstation run of `run_calibration_draws.sh` (`59cc3b3`): N1–N4, S1, S3, S4, P1 ✅; S2 ⛔ (region-disjoint
  LoveDA calibration: MaskCLIP → SCLIP and NACLIP → SegEarth-OV > 200). @CALIB_DRAWS_RESULTS.md.
- LoveDA ConInfer caches absent on the workstation: arm N has 21 of 22 steps; the LoveDA b50 ConInfer step keeps
  its 3-draw record (‡ in Table II). S4's one id-block flip (b8 ConInfer) could not be re-scored.
- New `scripts/price_cells.py`; `make_price_macros.py`, `fig_price_list.py`, `make_supp_tables.py` read it.
  Table II nested; LoveDA DEFF 4.62 over 175 spatial blocks; flip count 6 of 25 (recorded 7 of 26 kept).
- Paper: price protocol, Table II caption, "How firm", new paragraph on spatial / region-disjoint labels, DEFF
  table and text, limitations, failed predictions. Supplement: Table S-redraw, ten-draw price tables, LoveDA
  resolvability over spatial blocks. main 18 pp, supplement 9 pp, 0 undefined, 0 overfull.
- Later the same day: the batch-8 ConInfer step re-scored over spatial blocks from the stored eqcal runs
  (`scripts/resolve_from_runs.py`, gate exact): still not scene-significant, so the flip count is back to 7 of 26.
  The batch-50 price needs a GPU re-cache: `scripts/run_calib_draws_coninfer.sh` (prereg amendment A2).

## 3 Nov 2026 — calibration draws completed (amendment A2)
- Workstation `run_calib_draws_coninfer.sh` (`970ea50`): ConInfer b50 re-cached hist-only on LoveDA, V1 gate exact on
  the 3 recorded draws. All 22 steps now on ten draws: N1 12 / 22, N2 17 of 22, N4 19 of 22; S1 5 of 5 (median 8 vs 9);
  S2 ⛔ 2 of 5 (ConInfer step > 200 too); S4 1 vs 1 after the scorer reads `resolve_loveda_block4_coninfer_b8.json`.
- LoveDA SegEarth-OV → ConInfer 14 [7, 111]; ‡ marker removed from Table II; paper and supplement rebuilt (18 / 9 pp).

## 3 Nov 2026 — review v3 (ChatGPT): metrics, protocol, statistics
- Verified against the result files. Genuine: (1) UAVid word +3.53 is full mIoU and +4.30 land-cover on the same 70
  frames (catch-all −1.07; (6·4.30 − 1.07)/7 = 3.53), neighbourhood +4.25/+2.82 full vs +5.04/+3.51 land, never
  labelled in the abstract or Table I; (2) the testbed paragraph still said every price used 3 draws (my edit of
  2 Nov updated the price section only); (3) no inventory, no per-dataset medians, no multiplicity, B = 400 unchecked.
- Paper: metric labels in abstract and Table I, new Table (metrics and evaluation sets), new Table (experiment
  inventory, RSCLIP as an additional challenger), protocol split 3 / 10 draws, region-disjoint limit in abstract and
  conclusion, "unreported" defined, ConInfer batch effect reworded as batch-context sensitivity, Table per-dataset
  prices (tiles, Mpx, ha), multiplicity paragraph, MC-error sentence, three 2026 related-work citations, Holm 1979.
  Conclusion no longer says "uncounted labelled budget" (implied tuning on labels).
- `scripts/stat_checks.py` (CPU): Holm keeps 19 of 22 equal-budget gaps, 4 of 4 context gains, 0 resolved challenger
  leads; MC error from the stored 400 resamples: 3 of 22 endpoints could change side of the budget, pooled-median
  97.5th 21–30 (bar 50). Supplement gains Tables S-mc and S-holm; float16 wording now "unverified".
- Pre-registered, not run (workstation): `prereg/predict_coninfer_batch_permutation.md` + `scripts/run_coninfer_batchperm.sh`
  (GPU ~2–3 h); `prereg/predict_calibration_draws.md` A3 + `scripts/run_boot2000.sh` (CPU, hours).

- **4 Nov — review v3 follow-ups scored.** Batch permutations (prereg + A1, full caches): size effect real (Q1 ✅),
  LoveDA sorted-order effect +1.78 not predicted (Q4 ⛔); LoveDA's equal-calibration ConInfer gap reverses under random
  orders, Potsdam's lead holds. A3: 2000 resamples change no price. Two runner bugs on the way (image suffix, cache
  mode), both mine, neither touched a scored arm. Paper `sec:batch`, abstract and MC paragraph updated from
  `scripts/make_batchperm_macros.py`. Seminar deck `slides/seminar.tex` (18 slides) for 4 Nov.

- **4 Nov — review v4 (ChatGPT) assessed and fixed.** All eight concerns real and checkable (Table IX had no
  SegFormer numbers although the text cited it for five datasets; Table VIII said "CLIP" for ConInfer-b8; Guo cited
  twice; ProC-SAM3 cited as "ProC-SAM3 authors"). Title changed (reason in CLAUDE.md). No new experiment run: the batch
  orders are qualified as preliminary and shown per order; region-disjoint calibration stated as prices-only.
- **5 Nov — review v5 (ChatGPT, "minor revision") assessed and fixed.** Five of six points real; one (a script name in
  the wrong paragraph) is a column break. Real ones I missed last round: Table IX vs Sec. V-E SegFormer numbers came
  from different runs and nothing said so; the [0, 5] interpolation rule was in the code but not the paper; the
  abstract dropped the three-order qualifier; the supplement had a dangling S-XI heading and a main-paper pointer to
  the wrong supplement section (S-X for S-XI). Fixed in text plus a sensitivity script (prices barely move) and a
  doubled-se Holm check (19 of 22 unchanged). ConInfer DOI left out: unverifiable from here. 20 more batch orders
  pre-registered (A2), to run on the workstation.
- **5 Nov — batch-order amendment A2 scored: O6–O10 all ✅.** 23 random orders at batch 50; the sorted order beats
  all of them (+1.60 LoveDA, +0.75 Potsdam over their mean; sd 0.26 / 0.20). LoveDA's equal-calibration reversal and
  Potsdam's lead hold in all 23 orders. Paper drops "preliminary three-order check". Scorer bug (measured column
  printed `True`) fixed. ConInfer DOI still not found; kept as a to-do.
