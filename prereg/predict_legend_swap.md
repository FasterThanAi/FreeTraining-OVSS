# Pre-registration: legend-swap test, specification vs recognition on the same pixels

**Written 27 Nov 2026, before any name map exists.** The commit hash is the timestamp. User's go-ahead: "do 1"
(27 Nov). Proposal and reasoning: `docs/DIRECTION_SPECIFICATION.md`.

Code:
- `scripts/legend_swap.py` (merges, arms, gates, scorecard);
- `scripts/cache_word_scores.py` (GPU cache, unchanged since `16c479a`);
- runner `scripts/run_legend_swap.sh`, which waits for the current GPU queue including the concept-bank run.

Nothing here changes after the run starts.

CPU checks passed:
- `legend_swap.py --self-test`:
  - merge arithmetic;
  - G-def identity;
  - a name that means exactly the union gives a gap of 0 and a price of 0;
  - a name that means one member gives +28.6 [+28.2, +29.2].
- End to end on real Potsdam records with fake name maps (scratchpad, not a result):
  - G-leg ✅ (max |Δ| 0.0000, agreement 1.00000), G-def ✅;
  - the "vegetation" map was built as grass ∪ tree: gap +0.00;
  - the "built-up area" map was built as building only: gap +9.93 [+8.79, +10.91];
  - about 7 min of CPU per dataset.

## 1. Why

The thesis (`docs/DIRECTION_SPECIFICATION.md`): frozen SAM 3 already sees most things. What limits open-vocabulary
segmentation is the **specification**, that is, where a benchmark's annotators put each class boundary. Labelled
tiles, hand-rewritten names and hand-set thresholds all transmit it.

The thesis is a reading of many closed results, and it needs one controlled test. The test keeps the images and
pixels fixed and changes only the convention, then measures what each way of telling the model is worth.

## 2. Design

**Merges** (fixed in `legend_swap.py`, chosen now as conventions that real land-cover legends use):

| dataset | merge 1 | merge 2 |
|---|---|---|
| LoveDA | vegetation = forest + agricultural | built-up area = building + road |
| Potsdam | vegetation = grass + tree (low vegetation + tree) | built-up area = building + road (impervious surface) |
| Vaihingen | vegetation = grass + tree | built-up area = building + road |

- Ground truth is re-labelled by the merge; every other class is unchanged.
- One merge per legend: 6 cells.
- Why these three datasets:
  - LoveDA (satellite, 0.3 m, RGB) and Potsdam (aerial, 5 cm, RGB) are the paper's primary datasets;
  - Vaihingen is false-colour IRRG with Potsdam's legend, so it tests the sensor (review rule 7).
  - UAVid and DLRSD are left out: UAVid's evaluation set has 7 scenes (wide intervals); DLRSD has no catch-all
    (the sink handling adds code).

**Arms** (SegEarth-OV3 frozen, draw-0 EV300 tiles, land-cover mIoU on the new legend; grid stride 8 for LoveDA and
4 for Potsdam and Vaihingen; published τ unless fitted):

| arm | the merged class is scored by | other classes |
|---|---|---|
| A_name | SAM 3's map for the new name ("vegetation"), one new query | published |
| A_def | max of the members' published maps: the one-line definition "forest or agricultural" | published |
| A_alt | a second phrasing ("vegetated land", "urban area") | descriptive |
| A_both | max(name, definition) | descriptive |
| C_name(k), C_def(k) | the same, plus scale + thresholds fitted on k = 5 / 25 / 200 labelled tiles of the **new** legend. The tiles are Stage B's calibration subsets of draw 0 (`prompt_stageb.cal_subset`). Every labelled pixel at the grid stride is used; the recipe is the record's (fair_eval defaults) | — |

- **Gap** = A_def − A_name, with a paired scene bootstrap (1000, as in Stage B).
- **Gap at equal labels** = C_def(k) − C_name(k).
- **Price (descriptive)** = the smallest k with C_name(k) ≥ A_def. It is confounded: the levers also fix other
  classes. The end-to-end check showed this, which is why the price is not a prediction.

**Why levers and not fine-tuning for the k-tile arms:**
- they are the recorded cheap use of labels, with exact gates;
- fine-tuning on a new legend is about 1-2 GPU-hours per cell and would be stage 2.
- Not taken: FT now. It is untested whether FT closes the gap; that is the stage-2 question.

**Why merges and not splits or re-assignments:** a merge needs no new ground truth and is a convention real legends
use (ISPRS "impervious surfaces"; "vegetation" in CORINE-like level-1 legends). Splits would need annotation.

## 3. Closed results that bear on it (the rule requires the list)

- **Joint query ⛔ (13 Nov):** a comma or "or" list of names is not read as "any of these". This predicts that SAM 3
  does not compose meanings inside one query. That supports S1; it does not predict failure.
- **VOCAB_CALIBRATION (26 Sep):** label-chosen synonyms add +0.25 on top of the levers. Synonyms are not definitions,
  so this is neutral.
- **Potsdam "low vegetation" (recorded vocabulary run):** the ISPRS name scored 55.12 against 57.83 for "grass". A
  name can lose points; consistent with the thesis.
- **None predicts S1's failure.** What could make it fail: SAM 3 was trained on millions of noun phrases, and
  "vegetation" and "built-up area" may already mean the union. Then the thesis is wrong for merges, and the
  refutation line below says so.

## 4. Gates (hard stops; root cause first)

- **G-leg:** on every cached tile (EV300 and calibration), the legend channels of the new cache composed by max
  equal the recorded class scores: max |Δ| ≤ 0.02, argmax agreement ≥ 0.999, ground truth identical.
- **G-def:** A_def's confusion equals the original published confusion with the two classes merged, exactly (an
  identity of the argmax; a failure is a code fault).
- **Budget:** smoke projection. Above 3 GPU-hours, or less than 3 GB free, the runner stops with ASK_USER.

## 5. Predictions

| | prediction | bar |
|---|---|---|
| **S1** ⭐ | a one-line definition beats the name, with no labels: A_def − A_name | ≥ +3.0 land-cover, scene interval > 0, on ≥ 4 of 6 cells |
| **S2** ⭐ | labels through the levers do not replace the definition: C_def(200) − C_name(200) | > 0 with interval > 0 on ≥ 4 of 6 cells |
| refutation line | A_def − A_name ≤ +1.0 on ≥ 4 of 6 | if triggered: SAM 3 reads these conventions from names; the thesis is wrong for merges |

My forecast (not a bar): S1 passes for "built-up area" on all three datasets, because SAM 3's "area" answers are
coarse blocks. It is uncertain for "vegetation" on LoveDA, where agricultural fields are often bare or flooded. So S1
is about 4 of 6.

**Branch:**
- **S1 and S2 pass:** stage 2 may be pre-registered:
  - the datasets' published class definitions, read from their papers and guidelines, as definitions on the original
    legends;
  - FT on the new legend, to ask whether fine-tuning learns the convention from k tiles;
  - UAVid and DLRSD.
- **Refuted:** the specification thesis is withdrawn for merges, and `docs/DIRECTION_SPECIFICATION.md` is updated.
  No other merge, name or phrasing is tried on these tiles.
- **Mixed:** per-cell report only; no thesis claim beyond the passing cells.

Reported whatever happens: full mIoU; the merged class's IoU per arm; A_alt and A_both; C at 5 and 25 tiles; the
descriptive price.

## 6. Cost

- **GPU:** 4 new names plus the legend words (10-15 queries), on 500 tiles × 3 datasets (Vaihingen in two splits).
  Expected about 1-1.5 s per tile, so about 30-40 min; budget stop 3 h.
- **Disk:** under 0.5 GB.
- **CPU:** about 7 min per dataset.

## 7. Limits stated now

- One draw (draw 0) and one subset per budget.
- One pipeline (SegEarth-OV3).
- Merges only.
- The levers are the only label use.
- The definitions are unions of the dataset's own class words, so the definition arm gets the members' tuned
  vocabulary, for example LoveDA's "forest, tree". This is deliberate: a definition written in the legend's own terms
  is what an annotation guideline gives.

## 8. Decisions (row L-swap in `docs/DECISIONS.md`)

| decision | why | not taken, and why | status |
|---|---|---|---|
| merges on recorded legends | same pixels, no new annotation; separates convention from vision | splits or new legends: need annotation | argued |
| definition = max over members | exact composition (G-def), costs nothing | an LLM-written definition: a second variable (wording) | argued |
| S2 at equal labels | the end-to-end check showed C_name(k) vs A_def is confounded by the levers' other-class gains | price as the prediction: confounded | measured (fake check) |
| levers as the label use | exact, recorded recipe, CPU | FT: stage 2 | argued |
