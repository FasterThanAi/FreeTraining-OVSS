# Novelty, round 2: is there a task nobody has done? (25 Nov 2026)

The user asked (25 Nov, after scope turned out to be prior art): "start thinking again and find new major novelty task
never done before". This file records the search, what was read, and what survives. It is a proposal, not a
pre-registration. Every number is copied from the results file named next to it.

## Short answer

None of the seven candidate tasks below survives as "never done before". Each has close prior work, and the closest
four were read (in full, or the relevant sections where marked). Writing "first" for any of them would not survive
review. Three narrower things remain new, as far as the searches show:

1. **The equal-label study itself.** It fine-tunes SAM 3 on multi-class remote-sensing legends at equal labels against
   every other use of the same tiles, with scene intervals and never-labelled classes. No paper found does this. The
   closest, Blushtein-Livnon et al. (arXiv 2512.15564, read 13 Nov), fine-tunes per target type. The external review
   scored exactly this contribution 5.
2. **A cheap mechanism test (§2).** It could turn "fine-tuning costs the open vocabulary" (F6) into "it costs nothing
   if the labels are used correctly". That would be a recommendation every SAM 3 user can apply.
3. **An equal-human-time measurement of yes/no verification (§3).** It is new only as a measurement: the method is
   SAM 3's own (§A.3 of its paper).

## 1. Candidates and what disqualified them

| candidate task | closest prior work | read? | verdict |
|---|---|---|---|
| keep never-labelled classes when fine-tuning (scope, anchor) | DitHub, FC-CLIP (Eq. 7, α = 0, β = 1), ZiRa, WiSE-FT, calibrated stacking (Chao et al.) | full texts, 25 Nov (`docs/PRIOR_ART_SCOPE.md`) | scope is prior art. The anchor is close to distillation and partial-label losses (MiB, PLOP, LwF; read 3 Dec, `docs/PRIOR_ART_CONTINUAL.md`: the anchor is an LwF-type term, not new; the collapse itself is Yan, arXiv 2611.11926, Sec. 4.2). Calibrated stacking is the standard remedy in generalized zero-shot segmentation (search only). |
| valid class-area statistics from an open-vocabulary map plus a few labels | Lu, Bates and Wang, arXiv 2407.13659: prediction-powered inference and post-stratified estimators that correct remote-sensing map products with a small ground-truth sample | search summary only | the statistics are not new. Our direction A (certified precision) was closed on 17 Oct for the same reason: standard practice already suffices, "no RS-specific novelty". |
| open-vocabulary change detection with SAM 3 (two dates as a two-frame video) | OmniOVCD (arXiv 2601.13895); MemOVCD (arXiv 2604.26774) uses SAM 3's video memory across dates; SegEarth-OV3 v2 also does change detection | search summaries only | taken |
| adapt SAM 3 to a new domain from yes/no verification of its own masks | SAM 3 paper (arXiv 2511.16719) §4 and §A.3: mask and exhaustivity verification (MV, EV) by humans or AI verifiers; adaptation to a held-out domain ("Food&drink") from verified pseudo-labels, 1.5K to 750K items. Benenson & Ferrari (arXiv 2210.14142): model-generated yes/no point questions train segmentation models. iSAGE (arXiv 2606.10136, remote sensing): clicks on confident errors match dense training on Vaihingen | SAM 3 §4, §A.3 and the Tab. 9d text read; Benenson & Ferrari read in full; iSAGE abstract and introduction read | the method is not new. Only the measurement at equal human time for few-label SAM 3 in remote sensing is (§3). |
| label a coarse legend, map a fine one zero-shot | HG-RSOVSSeg (coarse-to-fine decoder) and others | search only | no exact match found, but niche, and the gain would be a decision rule. |
| what transfers across regions: the legend (words) and not the look | our own Stage B X ⛔ (learned prompts: Potsdam→Vaihingen −1.03, Vaihingen→Potsdam +2.37); "the same naming rule gives UAVid +3.53 and Potsdam −2.71" | our records | two closed results predict failure; not proposed. |
| meta-science of this project's pre-registered record | none searched | – | genuinely unusual, but not a computer-vision contribution. |

What the read papers establish (used below):
- **Benenson & Ferrari:**
  - yes/no answers take 0.8 s (PASCAL, sec. 5) and 1.1 s (Open Images, sec. 6.3), as robust means;
  - a polygon takes 80 s (the COCO figure, quoted in their sec. 5);
  - on PASCAL VOC, a segmentation model trained on 50 points per image reaches 96% of the densely trained one;
  - "it is better to have sparse samples covering the full domain, than dense samples on a small portion of it".
- **SAM 3:**
  - human and AI verifiers accept or reject masks (MV) and check exhaustivity (EV);
  - pseudo-labels verified by AI or by humans adapt SAM 3 to a held-out domain at scale;
  - mixing in general-domain data during that fine-tuning is beneficial.

## 2. A caveat on our own F6, and the cheapest test with the most to gain

Stage B's pre-registration set never-labelled classes' pixels to unlabelled "so they are neither positives nor
negatives for any query" (`prereg/predict_prompt_stageb.md`, line 56). P3 inherited this rule. In
`scripts/sam3_finetune.py`, `train_ft` zeroes those pixels, and the loss mask is `g_ > 0`.

This throws away information the user has. A user who draws every labelled class on a tile knows that the rest of
the tile is none of those classes. That is a negative for every labelled word, at no extra labelling cost. Without
it, nothing in training stops a labelled word from spreading into never-labelled regions.

That spreading is the competition route in `results/sam3ft/unseen_flow.json`. It counts pixels of never-labelled
classes given to a labelled class, published → fine-tuned:

| dataset | published | fine-tuned |
|---|---|---|
| Potsdam | 5.7% | 16.3% |
| Vaihingen | 3.6% | 22.9% |
| DLRSD | 19.0% | 33.1% |

The other route is discard: LoveDA 34.1% → 54.2%. Scope, phase 0's arm S, targets discard by construction.

This is a design choice written down in advance, not a code fault. But it may inflate F6, and phase 0 retrains with
the same rule.

**Test (needs its own pre-registration):**
- Retrain P3's 15 units with the never-labelled pixels as negatives for the labelled words: a one-line change in a new
  script, same tiles, seeds and steps.
- Score FT and scope as phase 0 does.
- Cost: about 6 GPU-hours of training (P3's log) plus scoring.

**If the competition share falls and scope removes the discard,** the paper's message changes. It goes from
"fine-tuning costs the open vocabulary" to "fine-tuning without negatives costs it; with negatives, and published
weights for unlabelled words, it does not". Before any claim, MiB (background shift) and the partial-label losses
(marginal and exclusion losses) must be read.

## 3. Yes/no verification at equal human time

**Task.** On each tile, SAM 3 shows its regions. A region is a connected part of its decision map, one class each.
The user answers "is this region <class>?" with yes or no. A "yes" is a positive for that word and a negative for
every other word. A "no" is a negative for the asked word only. Fine-tuning then uses the per-word loss already in
`train_ft`, restricted to answered pixels.

**Room, from the records** (`results/sam3ft/SCORECARD.md`; FT, land-cover mIoU, mean of three draws, no interval):

| | FT(5) | FT(200) | FT(200) − FT(5) |
|---|---|---|---|
| LoveDA | 47.11 | 59.95 | +12.84 |
| Potsdam | 72.75 | 81.13 | +8.38 |
| Vaihingen | 76.06 | 81.68 | +5.62 |
| UAVid | 65.87 | 71.22 | +5.35 |
| DLRSD | 39.48 | 67.32 | +27.84 |

**Feasibility, descriptive** (`scripts/verify_feasibility.py`, `results/verify/feasibility.json`). Setup:
- the 200 calibration tiles of draw 0, on the cache grid;
- oracle answers: yes if at least 90% of a region's labelled pixels are that class;
- regions and polygons under 0.1% of the tile are not counted;
- "yes px" is the share of labelled pixels inside yes-regions;
- "dense / verify" is (polygons × 80 s) / (questions × 0.8 to 1.1 s).

| dataset | GT polygons / tile | questions / tile | yes px (0.9; 0.8) | wrong class inside yes | dense / verify |
|---|---|---|---|---|---|
| LoveDA | 23.7 | 29.9 | 0.27; 0.41 | 0.034 | 58–80 |
| Potsdam | 14.3 | 14.6 | 0.49; 0.62 | 0.032 | 71–98 |
| Vaihingen | 21.4 | 30.7 | 0.66; 0.78 | 0.027 | 51–70 |
| UAVid | 49.4 | 57.1 | 0.56; 0.67 | 0.029 | 63–87 |
| DLRSD | 18.5 | 25.0 | 0.51; 0.58 | 0.024 | 54–74 |

Under these constants, verifying all 200 tiles costs about as much as densely labelling 2 to 4 tiles. The nearest
recorded budget is FT(5), which costs a little more than that. FT(200) − FT(5) above is the most verification could
buy, because answers can only carry less than dense masks on the same tiles.

LoveDA is the weak case: SAM 3's regions there are mixed, so only 27% of labelled pixels land in yes-regions. Asking
the argmax regions with no threshold, then re-asking each "no" region with its second class (the file's ARG2), gives
56 questions per tile and 21%.

**Closed results.** None predicts failure directly. Two are the nearest:
- P4: calibration from points needs 3,000 to 10,000. But a region answer labels many pixels.
- The zero-label student inherits its teacher's errors. But here a human removes the errors.

**Risks:**
- the novelty is a measurement, and reviewers will cite SAM 3 §A.3, Benenson & Ferrari and iSAGE;
- the answer times come from natural images;
- answers are simulated, so a timing pilot by the user on our tiles would be needed;
- LoveDA's region purity is low.

**Cost:** about 8 GPU-hours per answer protocol (15 units at 200 tiles, P3's step budget, about 6 hours of training
plus scoring), after a pre-registration.

## 4. Recommendation

1. **Run §2 first.** It is cheap, it tests our own headline claim, and it could produce the paper's one genuinely
   useful new recommendation. The user decides whether it runs before phase 0, after it, or instead of it. Phase 0
   measures remedies on models trained without these negatives.
2. **Pre-register §3 only if the user wants an effort axis** (review point: "tiles are not effort"). Its claim must
   be the measurement, never the method.
3. **Do not write "first" or "never done before" anywhere.**
