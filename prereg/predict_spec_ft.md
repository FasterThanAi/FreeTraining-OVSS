# Pre-registration: does the specification still matter once SAM 3 is fine-tuned?

**Written 1 Dec 2026, before `scripts/spec_ft.py run` has touched a GPU.** The commit hash is the timestamp. User's
request 1 Dec: "does the specification still matter once you fine-tune? do this properly and don't miss out
anything". No expected outcome is written here; the bars decide, and both outcomes are reported.

## 1. Why

Two measured facts pull in opposite directions:
- **Specification matters with zero labels.** UAVid's published class definitions as SAM 3 queries: D − P_A +4.92
  [+2.82, +5.83] land-cover (`results/definition_queries/SCORECARD.md`); a one-line definition beats a merged class's
  name by +2.27 to +22.63 and still adds after scale and thresholds fitted on 200 tiles on 5 of 6 cells
  (`results/legend_swap/SCORECARD.md`, S1 ✅ S2 ✅).
- **Fine-tuning SAM 3 on 25 tiles is the best measured use of labels** (F1 ⛔ for the fused model, F3 ✅), and on
  Potsdam, UAVid and DLRSD most of its new correct pixels were a wrong class before (pixels X1 ✅): class-boundary
  errors, which is what a definition fixes.
Across two runs, UAVid's definitions alone (66.47) reach about four fifths of the 25-frame fine-tune's gain (68.69,
P_A 57.13): a cross-run figure, measured properly here on the same frames. The question: once SAM 3 is fine-tuned on
the same tiles, does telling it the specification still add, or does fine-tuning learn the legend by itself?
Recent training-free methods write SAM 3's phrases from class lists and definitions (PhraseSAM, arXiv 2611.36989;
ConceptBank, arXiv 2602.06333; both read 1 Dec); none fine-tunes. The answer positions them against a few labelled
tiles.

| choice | why | alternative not taken, and its status |
|---|---|---|
| only the query words differ between arms; tiles, draws, calibration subsets, seeds, steps, recipe, tau refit and scoring are the recorded fine-tune's (`sam3_finetune.train_ft`, `sb.cal_subset`, `sf.sb_seed`) | isolates the specification | a separate tuning of each arm: would mix in optimisation (rejected) |
| UAVid: P = published words, D = published words + the definition's included nouns (`configs/definition_terms.json`), composed by SegEarth-OV3's max over a class's words | exactly the zero-label arms P_A and D of the definition-query run | NOT vetoes: failed with zero labels (M5 ⛔), not carried over |
| legend swap: NAME = the merged class's new name, DEF = its members' published words; the six merges fixed 27 Nov (`legend_swap.MERGES`) | exactly the zero-label arms A_name and A_def of the legend-swap run; the only legends with a fixed definition on three more datasets | LLM- or VLM-written definitions: no VLM on the workstation (9 GB disk); a later step |
| budgets: UAVid 5 and 25 frames; legend swap 25 tiles | 25 is the recorded headline budget; 5 shows whether specification matters more when labels are scarcer | legend swap at 5 tiles: ~4.5 GPU-hours more, would pass a day with the rest (argued) |
| UAVid never-labelled unit (200 frames, road and vegetation never labelled), both vocabularies | F6: fine-tuning costs never-labelled classes; a definition might protect them without labels | the same unit on the legend-swap cells: the merged class would be the never-labelled one only by chance (rejected) |

## 2. Closed results that could predict the outcome

1. "A fitted vocabulary substitutes for the scale" (Part I): when labels fit the vocabulary and the scale, their
   gains overlap; this predicts that fine-tuning absorbs the specification.
2. Fine-tuning beats learned prompts (F4 ✅) and the student beats learned prompts at 25 tiles (Stage C C1 ⛔): what
   is learned in the words is small next to what is learned in the weights.
Both predict the gap shrinks after fine-tuning. **What is different, and why it is run anyway:** this is a
measurement whose two outcomes are both reported (the branch below has no "closed" side); F4 predicts the gap's
direction after fine-tuning; it is the size and sign that is unmeasured.

## 3. Design

Cells: UAVid (P vs D) and six legend-swap cells (LoveDA, Potsdam, Vaihingen × vegetation, built-up area; NAME vs DEF).
Each vocabulary runs as its own derived config (`_base_` = the dataset's config, `classname_path` replaced; on Potsdam
and Vaihingen the catch-all's index remapped after a merge). Per draw (0, 1, 2): the zero-label arm at the published
tau on the recorded EV300 tiles (UAVid 70 frames); then for each budget, SAM 3 fine-tuned with that vocabulary on
the recorded calibration subset (250 steps; 1000 for the never-labelled unit, whose classes are ignored in training
and keep the published tau), tau refitted on the same tiles, scored on EV300. Merged legends: ground truth through the
legend swap's merge map. Metric: land-cover mIoU on the cell's legend; never-labelled unit: mIoU on never-labelled and
on labelled classes. Intervals: 95% scene bootstrap, draw-paired (Stage B's resamples).

## 4. Gates

| gate | check |
|---|---|
| G-cpu | `spec_ft.py selftest` passes; mutation check 1 Dec: six injected bugs (definition dropping a member, merge map shifted, ground-truth encoding off by one, definition nouns not added, F1 reading the zero-label gap, the bootstrap's identity row entering the interval) each make it fail |
| G-vocab | the model's query words equal the vocabulary file |
| G-cls | classes, catch-all index and tau of the derived config match the cell's legend |
| G-zero | draw 0: each zero-label arm reproduces its record within 0.05 land-cover at the record's stride (UAVid P_A 57.13 and D 62.05 at stride 8; legend swap A_name / A_def at stride 4 or 8); UAVid P every draw: the zero-label confusions equal the recorded P_A confusions exactly |
| G-loss | the training loss falls |
| G-restore | the published weights come back bit for bit, and reproduce the vocabulary's own zero-label logits on 5 tiles (max abs diff ≤ 1e-3) |
| G-rep | UAVid P at 5 and 25 frames reproduces the recorded fine-tune within 1.0 land-cover per draw |

## 5. Predictions (fixed now)

| id | prediction | bar |
|---|---|---|
| F1 ⭐ | the specification still adds after fine-tuning, legend swap, 25 tiles: FT_def − FT_name | > 0 with interval above 0 on ≥ 4 of 6 cells |
| F2 ⭐ | the same with UAVid's published definitions, 25 frames: FT_D − FT_P | > 0 with interval above 0 |
| F3 | UAVid, 5 frames: FT_D − FT_P | > 0 with interval above 0 |
| F4 | fine-tuning absorbs part of the specification: gap after fine-tuning (25) < gap with zero labels | on ≥ 5 of 7 cells |
| F5 | definitions help never-labelled classes after fine-tuning (UAVid unit): FT_D − FT_P on never-labelled mIoU | > 0 with interval above 0 |
| F6 | safety: in that unit, FT_D − FT_P on labelled classes | ≥ −1.0 |

Descriptive: the share of the fine-tune's gain a definition buys with zero labels ((spec_zero − name_zero) /
(FT_name − name_zero)), measured on the same tiles; the share of the zero-label gap retained after fine-tuning;
seconds per step and per tile for each vocabulary.

## 6. Branches (fixed now)

- **F1 ✅ and F2 ✅:** the specification still adds once SAM 3 is fine-tuned: "write the definition, then fine-tune"
  enters the equal-label paper; any method claim ("specification-aware fine-tuning") first needs the prior art on
  prompt choice during fine-tuning (e.g. FLYP) read.
- **Exactly one of F1, F2:** reported per cell; no general claim.
- **F1 ⛔ and F2 ⛔:** fine-tuning learns the legend by itself; the zero-label share is reported, and training-free
  prompt-writing methods (PhraseSAM, ConceptBank) are positioned as substitutes for a few labelled tiles.

## 7. Budget and run

From recorded timings (s/step 1.34–2.24, s/tile 0.67–1.2) and the vocabulary sizes (UAVid D has 22 words against 7,
so its steps and tiles cost about three times more): UAVid 5/25 ≈ 3.5 h, legend swap ≈ 9 h, the never-labelled unit
≈ 6.5 h; **≈ 19–20 GPU-hours, stop with ASK_USER at 24 h**, run in that order so a stop loses the descriptive unit
first. Results `results/spec_ft/`, log `~/logs/spec_ft.log`, outputs `~/fable_outputs/spec_ft/`.

    nohup bash scripts/run_spec_ft.sh > ~/logs/spec_ft.log 2>&1 &
