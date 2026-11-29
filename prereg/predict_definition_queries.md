# Pre-registration (ACTIVATED 29 Nov 2026): definition queries, a benchmark's written class definition as SAM 3 queries

**Written 28 Nov 2026, before any definition-term score map exists.** The commit hash is the timestamp. User's
go-ahead to write it: "write the pre-registration for the definition-based method … do this" (28 Nov). It is **not
queued**. It runs only if the activation conditions in §0 hold and the user approves the GPU run.

Fixed now:
- the term file `configs/definition_terms.json`, with verbatim source quotes and the extraction rule;
- the arms, bars, gates and branches below.

Owed before any run (nothing here is changed by them):
- the code, `scripts/definition_queries.py`, with a CPU self-test;
- the runner;
- amendment A1, which adds datasets, only if §2's source gate finds definitions for them.

## 0. Activation (all must hold; otherwise this file is withdrawn unrun)

1. **Legend swap** (`prereg/predict_legend_swap.md`):
   - S1 ✅, a definition beats the name on ≥ 4 of 6 cells;
   - the refutation line is not triggered.

   If SAM 3 already reads conventions from names, a method that feeds it definitions has no premise.
2. **The concept-bank ceiling** (`prereg/predict_concept_bank.md`) has been read. It is not a stop: it covers LoveDA
   and Potsdam, not UAVid, and uses generic concepts rather than the benchmark's own. If K1 shows under +1.0 even
   with peeking on both datasets, §3 counts that as a further closed result against this method.
3. **The user approves the GPU run.**

**Activation record (29 Nov 2026, before any definition-term score map exists):**
1. Legend swap scored 29 Nov 13:28 (`49a86f4`, `results/legend_swap/SCORECARD.md`): S1 ✅ (5 of 6), refutation line
   not triggered (0 of 6).
2. Concept bank read (`654b55d`, `results/concept_bank/SCORECARD.md`): K1 ✅ with peeking (+8.26 LoveDA, +12.14
   Potsdam), so it is not a further closed result against this method. Its split-half rows are far smaller
   (Cs_h − P_C −2.07 / +1.10): a warning that peeking ceilings over-promise, which is why O below is reported only
   as a ceiling.
3. User: "start the work don't wait" (29 Nov), in reply to the list that named this pilot as waiting for approval.

## A0. Implementation details fixed before the run (29 Nov 2026; nothing in §4–§6 changes)

- **Queries:** the 7 published words, plus 22 new queries: the two benchmark names that differ from the published
  words (`clutter`, `low vegetation`), the 15 OR terms and the 5 NOT terms of `configs/definition_terms.json`. §8 said
  "20 new words plus the legend words"; the two names are those legend words.
- **Frames:** draw 0 of the record: all 70 UAVid validation frames (draw 0's EV300 is all of them), and the 200
  calibration frames of the separate calibration cache (train split). P_C(k), D_C(k) use `prompt_stageb.cal_subset`.
- **Resolution:** SegEarth-OV3 at `max_side` 1008 (the recorded cache); score maps stored at stride 8 because 11 GB
  of disk is free (the recorded cache is stride 4). G-rec compares the new and recorded caches on the same stride-8
  grid, and P_A within 0.05 is checked against the recorded cache scored on that grid.
- **O (ceiling):** "the best subset per class" is found by coordinate ascent from P_A: for each class in turn, every
  non-empty subset of {published} ∪ OR, with the veto on or off (on only if the class has NOT terms), up to 3 rounds,
  objective land-cover mIoU at τ 0.3 on the evaluation frames. A coordinate optimum can be below the joint optimum,
  so O is a lower bound of the true ceiling; the ceiling gate is applied to it as found.
- **M4:** over the 6 land-cover classes; the catch-all is shown, not scored.
- **Intervals:** paired scene bootstrap (`prompt_stageb.boot_weights`, 1000 resamples), scenes from the frame names.
- **Label encoding (29 Nov, first launch stopped by me after the smoke step, before any arm was scored):** the smoke
  gate read 1.01 mIoU on 2 frames with every class shifted by one. Cause: `cache_word_scores.py` assumed mask 0 =
  no-data; UAVid's mask 0 is `background` (reduce_zero_label=False, declared on the dataset class). Fixed with
  `--gt-encoding zero` (stored label = class + 1, 255 → 0, as in the recorded cache; default unchanged for earlier
  caches). The partial cache was deleted. The runner now also checks the smoke frames against the record
  (`smoke-check`: labels identical, max|Δ| ≤ 0.02) before caching the rest.
- **Code:** `scripts/definition_queries.py` (CPU self-test: synthetic OR/veto worlds, G-max identity, the ceiling
  stop in a null world), `scripts/run_definition_queries.sh`, and a `--max-side` option in
  `scripts/cache_word_scores.py` (default 0, unchanged behaviour). The scorecard is generated from §6 by `card`.

## 1. Why

- **The thesis** (`docs/DIRECTION_SPECIFICATION.md`): what limits open-vocabulary segmentation is the
  benchmark's specification (where annotators put each class boundary), not recognition.
- **A zero-label method that follows from it:** give SAM 3 the specification that the benchmark itself publishes:
  - each noun the definition lists as included becomes a separate query, composed by max (OR);
  - each noun it lists as excluded becomes a veto query (NOT).

  Nothing is fitted, and no word is chosen by looking at labels.
- **How ConInfer's recipe maps onto this:** a property of the problem (benchmarks are defined by documents, not
  by names), a borrowed principle (composition of concept queries), and plug-and-play packaging (on top of
  SegEarth-OV3).

## 2. What the sources say (read 28 Nov 2026; this changes the scope)

| dataset | source read | written class definitions? |
|---|---|---|
| UAVid | Lyu et al., ISPRS J. 2020, arXiv 1810.10438v2, Sec. 2.4 | **yes**, all 8 classes, with exclusions ("Parking lots are not included", "Freestanding walls and fences are not included", "Bicycles and motorcycles are not included") |
| LoveDA | Wang et al., NeurIPS 2021 D&B, arXiv 2110.08733 v6 + GitHub README | **no**: no class is defined beyond its name; "barren" is not described at all; Appendix A.1 refers to an external national standard (not reproduced; unread) |
| Potsdam, Vaihingen | ISPRS 2D Semantic Labeling pages | **unread**: all three official pages return HTTP 404; Rottensteiner et al. 2012 is not yet fetched |
| DLRSD | Shao et al. 2018 | **unread** |

- **Consequence.** As of today the method is testable on **one** of our five datasets.
- **Source gate G-src (before any code):** read Rottensteiner et al. 2012, the DLRSD paper and, if it can be
  found, LoveDA's cited standard.
  - A dataset joins (amendment A1, same rule, same bars) only if its source lists included or excluded nouns
    for at least 2 classes.
  - If fewer than 3 datasets qualify, no general claim is made (review rule 7: generality across sensors). The run
    is then a single-dataset pilot, and what the paper gains is the descriptive finding: **most benchmarks used in
    remote-sensing open-vocabulary segmentation publish no class definitions**, so their "zero-label" results are
    specified only by names and hand-rewritten words.
- That finding needs no GPU, and it stands whatever the method does.
- **G-src result (29 Nov 2026, `docs/CLASS_DEFINITIONS.md`):** only UAVid qualifies.
  - ISPRS (Potsdam, Vaihingen) describes only clutter/background, the catch-all: 1 class.
  - DLRSD's paper names its 17 classes and defines none; it points to Chaudhuri et al. 2018 (unread, paywalled).
  - LoveDA's cited national standard was not found.
  - No amendment A1. The run, if activated, is the UAVid pilot.

## 3. Closed results that predict failure (the rule requires the list; at least two do)

1. **VOCAB_CALIBRATION:** label-chosen synonyms add +0.25 on top of the levers (LoveDA). This predicts that M3
   (definition terms on top of labels) is small.
2. **"Vocabulary is the largest lever, and no rule picks it":** the same word rule gives UAVid +3.53 and Potsdam
   −2.71. A fixed rule can lose.
3. **Parts U and V (UAVid tree and vegetation):** when `vegetation` absorbs tree-like appearance, tree collapses
   (89% of tree pixels to vegetation; tree 56.4 → 1.6). Adding "bush" and "shrub" to vegetation predicts tree
   losses (M4).
4. **Vetoes lose:**
   - the conflict veto-only rule: −0.16 to −3.52;
   - specialist override: −2.75 to −27.91;
   - the joint-query veto: −41.90 on UAVid.

   These predict the NOT arm (M5) fails.
5. **Stage B argmax competition:** raising one class's score steals pixels from others. Max over more words only
   raises scores.

**What is different this time** (the rule requires it, because ≥ 2 predict failure):
- the words come from the benchmark's own written specification, not from labels (1) and not from a generic rule (2);
- the legend swap will have shown, on the same pixels, that a max-composed definition beats a name (activation 1).

Items 3–5 are not answered by this: they are why M4 and M5 exist.

## 4. Design

- **Data and protocol.** UAVid, SegEarth-OV3 frozen, the recorded fair-eval protocol, draw-0 evaluation tiles,
  published τ 0.3 unless fitted. The 7 classes use SegEarth-OV3's legend: static and moving car merged as `car`;
  clutter is its catch-all `background`.
- **Metrics.** Land-cover mIoU (catch-all excluded) and full mIoU, both reported.
- **Intervals.** Paired scene bootstrap, 1000 resamples. UAVid has 7 evaluation scenes, so intervals are wide;
  this is stated, not fixed.

| arm | the class score is | labels |
|---|---|---|
| P_A | published words (the record) | 0 |
| N | the benchmark's own name ("low vegetation", "clutter" …) | 0 |
| D_only | max over {benchmark name} ∪ the definition's OR terms | 0 |
| **D** (method) | max over {published word} ∪ the definition's OR terms | 0 |
| D¬ | D, with a veto: the class score is set to 0 where the max of its NOT terms exceeds it | 0 |
| O (ceiling) | per class, the best subset of {published word} ∪ OR terms, NOT on or off, chosen **with peeking** on the evaluation labels | peeking |
| P_C(k), D_C(k) | P_A or D, plus scale and thresholds fitted on k = 5 / 25 / 200 calibration tiles (`prompt_stageb.cal_subset`, the record's recipe) | k tiles |

- The catch-all (background, "all objects not belonging to any of the classes above") gets no new term: it is the
  complement by definition.

## 5. Gates (hard stops; root cause first)

- **G-rec:** the published-word channels of the new cache reproduce the record. Max |Δ| ≤ 0.02, argmax agreement
  ≥ 0.999, ground truth identical, P_A within 0.05 of the recorded UAVid land-cover mIoU.
- **G-max:** with every added term's map set to 0, D equals P_A exactly (an identity; a failure is a code fault).
- **Ceiling first (the rule):** O − P_A ≥ +2.0 land-cover. Below that the run stops before any zero-label arm is
  scored: perfect use of the definition's words buys too little.
- **Budget:** smoke projection. Above 2 GPU-hours, or under 2 GB free disk, the runner stops with ASK_USER.

## 6. Predictions (UAVid; one cell each; amendment A1 applies the same bars per dataset, majority rule)

| | prediction | bar |
|---|---|---|
| **M1** ⭐ | the written definition beats the bare benchmark name, zero labels: D_only − N | ≥ +2.0 land-cover, interval > 0 |
| **M2** ⭐ | the method beats published SegEarth-OV3, zero labels: D − P_A | ≥ +1.0 land-cover, interval > 0 |
| M3 | definitions still add when labels are used: D_C(25) − P_C(25) | > 0, interval > 0 |
| M4 | safety: no class loses more than 3.0 IoU in D vs P_A | per-class table; tree is the named risk |
| M5 | the NOT clause adds: D¬ − D | > 0, interval > 0 (closed results predict failure) |

- **Descriptive:**
  - the price of D in labelled tiles (the smallest k with P_C(k) ≥ D), confounded by the levers' other-class
    gains as in the legend swap;
  - each class's IoU per arm;
  - the share of O − P_A that D reaches.

My forecast (not a bar):
- M1 passes; the benchmark names "low vegetation" and "clutter" are weak queries.
- M2 is uncertain: SegEarth-OV3's UAVid words are already good; the gains would come from car (bus, truck) and
  human (pedestrian, biker).
- M4 fails on tree.
- M5 fails.

**Branch:**
- **M1 and M2 pass:** a definition-query paragraph in the equal-specification paper, as a zero-label step priced in
  tiles. If A1 adds ≥ 2 more datasets with the same result, it is a method claim, after the prior-art reading below.
- **M1 passes, M2 fails:** definitions beat names but not hand-rewritten words. This supports the thesis
  (hand-rewriting transmits specification); no method claim.
- **M1 fails:** with the legend swap's S1 passing, written definitions help for merges but not for the real
  legends. Reported; the method is closed on these tiles.

## 7. Prior art to read before any contribution sentence (not yet read in full)

- **ConceptBank** (read 27 Nov, `docs/CONCEPTBANK.md`): LLM-written sub-type lists, weighted by labels. The
  difference here: the benchmark's own text, zero labels, max composition, NOT clauses.
- **Description-based zero-shot classification:** CuPL (Pratt et al.) and Menon & Vondrick's descriptors;
  both are unread.
- **Synonym prompting on SAM 3:** CoCo-SAM3; GR-CoT (class definitions from documents or LLMs).
- **Šarić et al., ICCVW 2025** (named in `docs/DIRECTION_SPECIFICATION.md` as owed).

## 8. Cost

- **GPU:** 20 new UAVid words (15 OR, 5 NOT; counted from the term file) plus the legend words, on about 500 tiles (evaluation +
  calibration). At about 1–2 s/tile that is about 15–30 min; stop at 2 h.
- **CPU:** about 10 min.
- **Disk:** under 0.5 GB.

## 9. Limits stated now

- One dataset until G-src finds more.
- One pipeline; one draw.
- The term extraction is a fixed rule applied by hand to verbatim text, recorded in the term file with each quote.
- An LLM-written definition for every dataset (ConceptBank's route) is not taken. The author of this file has seen
  these benchmarks' results, so definitions written here would not be blind. A blind external model call would need
  the user's go-ahead.
- The static/moving car distinction cannot be posed as a per-image query; SegEarth-OV3 merges it, and so do we.

## 10. Decisions (row D-query in `docs/DECISIONS.md`)

| decision | why | not taken, and why | status |
|---|---|---|---|
| the benchmark's own written definition | it is the specification the thesis names; no labels, no author choice of words | LLM-written definitions: a second variable, not blind here | argued |
| OR by max over separate queries | exact; joint queries are not read as "any of" (Joint query ⛔) | one joint phrase: closed | measured |
| NOT as a secondary arm | four closed veto results predict loss | NOT in the primary arm: would risk the main test on a predicted failure | argued |
| ceiling gate before zero-label arms | CLAUDE.md rule | none | rule |
| UAVid only until G-src | the only one of five with written definitions found | the five-dataset design: impossible without definitions | measured (sources read 28 Nov) |
