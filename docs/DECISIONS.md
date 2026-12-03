# Design decisions of the equal-label paper: why this, and why not the other way

One row per choice a reviewer can question. **Status** says how the "why not" is backed:
- **measured**: the alternative was run and lost (or the choice was checked);
- **argued**: a reason, no run;
- **untested**: neither; it is a limitation or an open run.

Numbers are copied from the result files named, not retyped from memory. Written 24 Nov 2026; extend it with every new
pre-registration. Each new `prereg/predict_*.md` must have a "Why" section and a "Why not the other way" line.

## A. What is compared

| # | decision | why | alternative not taken, and why not | status | evidence |
|---|---|---|---|---|---|
| A1 | Base model: SegEarth-OV3 (SAM 3), frozen in arms 1-6 | Strongest label-free remote-sensing pipeline we measured; the paper asks how to spend labels around it | CLIP pipelines as the base: SAM 3's lead over them is worth > 200 labelled tiles everywhere. The 25-tile order of fused vs tuned was repeated on CLIP | measured | audit price list; `results/fusion_ext/SCORECARD.md` (part K) |
| A2 | Arms: thresholds, scale + thresholds, learned prompts, textual inversion, student, fused, fine-tuned, fused fine-tuned | Each is a published or obvious way to spend n labels on this model; the question is the order at equal labels | Fewer arms leave "why not X" open. More arms: the visual-support few-shot methods (Tsai et al., Bai and Ni) were not run | untested (visual support) | `paper_equal` Sec. II, limitations |
| A3 | Fine-tuned SAM 3 added (23 Nov) | The obvious competitor of the recommendation; SAM 3 ships a few-shot fine-tuning recipe | Leaving it out: the recommendation would be untested against it. Prior art shows fine-tuning helps (2512.15564), so the arm is a baseline, not a claim | measured | `results/sam3ft/` |
| A4 | Count labels in densely labelled tiles | The unit every benchmark ships; the same unit for all arms | Points or clicks: 1000 points reach 50-92% of the dense gain and 90% needs 3000-10,000 points spread over many tiles. Annotation time is not measured. A LoveDA tile is 1.05 M pixels, a DLRSD tile 0.07 M | measured (points); untested (time) | `results/pointbudget/SCORECARD.md`; `results/revision_cpu/` R4 |
| A5 | Budgets 5 / 25 / 200 with three draws; 10, 15, 50, 100 added | 5 = a few-shot user; 25 = where fusion first wins; 200 = the lever fit's recorded size | One budget hides the curve (review rule 1); ten draws were run for G1 | measured | `results/label_curve/SCORECARD.md` (G1, ten draws) |
| A7 | Fused fine-tune (FTS) measured at 25 and 200 tiles (24 Nov, user approved ~35-40 GPU-hours) | A recommendation tested at one budget breaks review rule 1; FT's lead over FS shrinks with budget (LoveDA +2.57 at 5, −1.38 at 200) | 25 only: the recommendation's range would be unknown. 5 tiles: halves of 2-3 tiles, Stage C's halves already fragile there; 50/100: cost | measured (200 pending) | `prereg/predict_sam3ft_fuse200.md` |
| A6 | Random tiles, not selected tiles | No label-free rule picks good tiles | Selected tiles: the best of 200 random sets is worth about what 200 tiles buy over 25, but scene spread, class balance and representativeness do not find it on 3 of 5 | measured | `results/tile_select/SCORECARD.md` |
| A8 | Never-labelled classes after fine-tuning (F6): known remedies at equal labels first, then the anchor's ceiling (phase 0, 25 Nov, user's go-ahead) | Scope is prior art (DitHub's class-routed modules; FC-CLIP's α 0, β 1 ensemble), so the only possible method is the anchor, worth building only if a perfect anchor beats the best label-free remedy by ≥ 2.0 on H | Build the anchor first: forbidden by the ceiling rule (8-10 GPU-hours on unknown room). Claim scope as new: the full texts show it is not | pending (queued after the pixel run) | `prereg/predict_sam3ft_scope.md`; `docs/PRIOR_ART_SCOPE.md` |

| C-bank | Concept-bank decoding, stage 1 ceiling (27 Nov, user's go-ahead "start with preregistration"): can SAM 3's maps of 133 non-legend concepts, linearly combined, beat the levers? | The only method candidate left after three novelty rounds; it would adapt the legend, not the weights, so it cannot pay fine-tuning's never-labelled-class price | Stage 2 directly: two closed results (Stage 0 C1, VOCAB_CALIBRATION) predict small room; label-weighted concept prompts on frozen SAM 3 are prior art (ConceptBank, arXiv 2602.06333), so only non-legend concepts on score maps at few labels could be ours | pending (queued after the negatives run) | `prereg/predict_concept_bank.md` |

| L-swap | Legend-swap test (27 Nov, user's "do 1"): merge two classes in the ground truth (same pixels), then tell frozen SAM 3 the new convention by the merged name, by a one-line definition (max over members), or by k labelled tiles (levers) | Separates specification from recognition, the thesis of `docs/DIRECTION_SPECIFICATION.md`; S1 def − name ≥ +3.0 on ≥ 4 of 6, S2 the gap survives 200 tiles | Splits or new legends (need annotation); FT as the label use (stage 2); price as the prediction (confounded by the levers' other-class gains, shown by the fake check) | pending (queued after the concept-bank run) | `prereg/predict_legend_swap.md` |

| D-query | Definition queries (28 Nov, user's "do this"): the benchmark's own written class definition as SAM 3 queries (included nouns OR by max, excluded nouns as a veto), zero labels, on top of SegEarth-OV3 | The method the specification thesis predicts; testable only if the legend swap's S1 passes | Five datasets: only UAVid of five publishes class definitions (LoveDA none, sources read 28 Nov; ISPRS pages 404; DLRSD unread). LLM-written definitions: not blind (the author has seen the results). NOT in the primary arm: four closed veto results predict loss | draft, not queued (conditional on S1 and the user's approval) | `prereg/predict_definition_queries.md`; `configs/definition_terms.json` |

## B. How it is measured

| # | decision | why | alternative not taken, and why not | status | evidence |
|---|---|---|---|---|---|
| B1 | Scene-level bootstrap intervals, draw-paired | Tiles of one scene are correlated: design effect 3.23-8.24 | Tile-level intervals: 7 of 26 tile-significant steps lose significance at the scene unit | measured | audit (DEFF) |
| B2 | Two-level interval (draws x scenes) for the headline | Draw-to-draw variation is real at 25 tiles | One-level only: it ignores which tiles were labelled | measured | `results/revision_cpu/` R3 |
| B3 | Land-cover mIoU primary, full mIoU always reported | The catch-all is not a concept SAM 3 is asked for; abstaining on it changes full mIoU | Full only: abstention would mix with recognition (the catch-all sentence was wrong, review 14 Nov) | measured | `results/revision_cpu/` R2 |
| B4 | 300 evaluation tiles per draw (EV300) | Cost of scoring every arm on every draw | All tiles: same signs on Stage D's check | measured | `prereg/predict_heo_audit.md` A1 |
| B5 | LoveDA random split kept; clean-tile check | It is the benchmark's split | Ignoring leakage: 36% of evaluation tiles touch a labelled tile. Fused − tuned holds on clean tiles (+5.22 vs +5.53); FS − FT too (−2.12 vs −1.96) | measured | `results/revision_cpu/` R1; `results/sam3ft/diag_clean.json` |
| B6 | Labels from the evaluated distribution | Prices only hold there | Labels from one region: nothing beats zero labels (fused −3.41) | measured (frozen arms only; FT pending) | `results/label_curve/` G3; `prereg/predict_sam3ft_region.md` |
| B7 | Training randomness not in the intervals | Each arm is trained once per draw | Seed repeats: measured for prompts (about ±0.5 at 200 tiles), not for the student or the fine-tune. DLRSD fine-tuned halves vary 37.7-52.7 across draws | untested (FT, student) | Stage B; `results/sam3ft/FUSE_READING.md` |

## C. How each arm is built

| # | decision | why | alternative not taken, and why not | status | evidence |
|---|---|---|---|---|---|
| C1 | Per-class threshold τ | The IoU-optimal τ satisfies local precision = IoU/(1+IoU) (Lipton et al. IoU form) | One global τ: the published τ differs by dataset and its selection is not reported | measured | threshold law |
| C2 | Per-class scale before the argmax | Additive log-score bias, the form of logit adjustment | Menon logit adjustment with fitted t: C − LAt +0.21 to +6.65 | measured | audit finish, `tab:la` |
| C3 | Learned prompts: output-side residual | Trains ~8k numbers through the frozen model | Input tokens (textual inversion): run with released code; better on Potsdam and Vaihingen | measured | `results/heo/SCORECARD.md` |
| C4 | Student: SegFormer-B2, recorded recipe | Strong small segmenter that fits the card | ResNet-18: loses badly at 25 tiles (LoveDA −21.28); B2 gives 53.28 | measured | Stage C |
| C5 | One student recipe, 2000 iterations | Fixed before the run | Other recipes: a fail bounds this recipe only | untested | `prereg/predict_prompt_stagec.md` §8 |
| C6 | Fusion: argmax log s + log w + α log p, α from a grid containing 0 | α = 0 falls back to the tuned model exactly; nothing new is learned | A learned combiner trained on other datasets makes SAM 3 worse on 5 of 5 | measured (cross-dataset combiner) | `results/combiner/SCORECARD.md` |
| C7 | Students cross-fitted (two halves) | α, w, τ are never fitted on pixels a student saw. In-sample student scores are overconfident and would inflate α | One student on all n tiles inside the fusion: an α fitted on its own training pixels is biased. Cost of halving: each half sees n/2 tiles | argued (cost measured for FT: A1-3) | `scripts/student_distill.py` header; `prereg/predict_prompt_stagec.md` §8 |
| C8 | α refitted per draw | The recorded protocol | Fixed α: at small budgets α is fragile (LoveDA 25: 49.6-53.0 over α 0.25-1) | measured | `results/label_curve/ALPHA0_NOTE.md`, G1 |
| C9 | Fine-tune everything after the two encoders (40.5M of 840.5M) | Full AdamW fine-tuning needs ~14 GB for weights, gradients and optimiser state alone; the card has 16 GB | Full fine-tuning: does not fit. Top-8 ViT blocks as well: arm FTE (phase P4). Text encoder (as 2512.15564): not run | measured (FTE pending) | `prereg/predict_sam3_finetune.md` |
| C10 | SAM 3's released few-shot recipe, as shipped | Not tuned by us on the evaluated tiles | Tuning lr/steps on the test tiles would be peeking. The hindsight arms (lr ×0.25, ×4, 1000 steps; draw 0) bound what tuning could buy | measured (P5 pending) | `prereg/predict_sam3_finetune.md` |
| C11 | Fine-tuning objective: Stage B's per-query BCE of the fused score | The segmentor decides from that score; FT and learned prompts then differ only in what is trained | SAM 3's DETR matching losses: they train outputs the segmentor does not use | argued | `prereg/predict_sam3_finetune.md` |
| C12 | FT's τ refitted on its own training tiles | Same protocol as the prompts (Stage B) | Cross-fitted τ: not run for FT alone. It may be why two half-trained copies beat one full copy on UAVid (FTh − FT +1.92) | untested | `results/sam3ft/FUSE_READING.md` |
| C13 | Fused fine-tune cross-fitted on both sides | Same reason as C7, for the fine-tuned scores too | Full-data FT fused with cross-fitted students: its scores on the calibration pixels are in-sample. Cost of halving: 2.3-2.8 on LoveDA and Potsdam | measured (cost) | `results/sam3ft/SCORECARD_fuse.md` A1-3 |
| C14 | Unlabelled classes: neutral prompt plus a gated rule | Keeps classes nobody labelled | Ungated: the partner class collapses on UAVid (tree −35.72). The gate was chosen after that failure and tested at 25 tiles only | measured, one budget | `results/unseen25/SCORECARD.md` |
| C15 | Known remedies for never-labelled classes at their authors' settings: WiSE-FT α = 0.5, FC-CLIP α 0.4 / β 0.8 | WiSE-FT recommends α = 0.5 "when no domain knowledge is available"; FC-CLIP's defaults. One setting each, fixed before the run | Sweeping α / β on the evaluation tiles: peeking (a bound at best). Phase 0 keeps the fine-tuned weights (bf16) so a sweep can be added later as a bound | argued | `prereg/predict_sam3ft_scope.md` §1 |
| C16 | Calibrated stacking's γ label-free: match the published model's share of never-labelled pixels on the evaluation images | Chao et al. suggest a prior of seen vs unseen; the fine-tuned scores on the calibration tiles are in-sample | γ from labels: reported beside it as a peeking bound (CSp). Closed results (threshold law, Idea 1) predict that a label-free statistic picks a weak γ | argued | `prereg/predict_sam3ft_scope.md` §3 |
| C17 | Never-labelled pixels (P3, from Stage B): neither positives nor negatives for any word | Stage B's pre-registration, so unseen classes stay untouched | As negatives for the labelled words (the user knows they are none of those classes): the arm `prereg/predict_sam3ft_neg.md` (N1-N5), queued after phase 0 | untested until that run | `docs/NOVELTY_ROUND2.md` §2 |
| C18 | The anchor (phase 1): on never-labelled training pixels the labelled words are trained towards the published model's score (soft BCE, weight 1, same pixels as N), with scope at inference | A − N then differs only in the target; with scope it is the trainable form of phase 0's ceiling O | Target 0 = arm N (recorded); one-sided penalty; ZiRa itself (dual branch, λ in feature units): its output form is run as the control Ev; a weight sweep is peeking | argued | `prereg/predict_sam3ft_anchor.md` §1 |

| C19 | Map-scale label propagation through SAM 3's frozen tracker (phase 0: room, controls J and D) | Uses a SAM 3 component never used before (the memory); labels act only near where they were made (G3 showed the useful part of a label is local); weights frozen, so the open vocabulary is untouched | Support image in memory without overlap: prior art (SANSA, FSSAM, MESAM, ViTA-SAM need training; Tsai et al. report the frozen form fails), run as control D; adapters: training, not phase 0 | measured: phase 0 Q1 ✅ (local, 1 tile), Q4 ⛔ (decays); phase 1 M1 ⛔ (the fine-tune on the same tiles is better on the neighbours; closed) | `prereg/predict_memory_prop.md`; `docs/PRIOR_ART_MEMORY.md` |
## D. Substitutes for labels (why the paper needs target labels)

| # | route | result | evidence |
|---|---|---|---|
| D1 | label-free thresholds (hand-made, learned) | curve error 0.11-0.22 against 0.05 needed | threshold law; `results/amortcal/` |
| D2 | self-training on unlabelled tiles | +0.8 to +1.0, far below 200 tiles | `results/zero_label/` |
| D3 | combiner trained on other datasets | worse on 5 of 5 | `results/combiner/` |
| D4 | released specialists | lose on 5 of 5 as a panel | `results/specialist_panel/` |
| D5 | joint query of all names | finds no gaps | `results/joint_query/` |

## Open "why not" questions (no run yet)

1. Is FTS's gain over FT the network, the averaging of two fine-tuned copies, or the cross-fitted calibration
   (C12, C13)? Pre-registered 24 Nov (`prereg/predict_sam3ft_ensemble.md`, E1-E6) and queued after the
   fine-tuning phases: two full-tile fine-tunes averaged, τ only vs scale + τ. It also asks whether FT lost to FS
   (P1) only for lack of the scale (E6), and measures FT's seed spread (E5).
2. Training-seed spread of FT and the student (B7).
3. Fine-tuning with labels from one region (B6 for FT). Pre-registered 24 Nov (`prereg/predict_sam3ft_region.md`,
   R1-R4; G3's regions, subsets and evaluation tiles), queued after the 200-tile fused fine-tune. FTS in regions is
   not run (its network is what lost in G3).
6. Does the fused fine-tune stay the best use of the tiles at 200 (A7)? Pre-registered 24 Nov
   (`prereg/predict_sam3ft_fuse200.md`, B1-B5), queued after the ensemble control.
7. What fine-tuning changes per pixel (recovered abstentions vs corrected classes; B3). Pre-registered 24 Nov
   (`prereg/predict_sam3ft_pixels.md`, X1-X3, user's request), queued after the region run: transition counts
   published × fine-tuned per pixel, n = 25 (saved weights) and 5 (same-seed retrain, which also gives FT's
   same-seed rerun spread for B7). Why not the confusion totals: net counts mix opposite moves.
4. Visual-support few-shot methods at equal labels (A2).
5. Annotation time instead of tiles (A4).
8. Can a training-time anchor keep never-labelled classes better than the known remedies (A8)? Phase 0 scored Z1 ✅ (29 Nov); phase 1 is pre-registered (`prereg/predict_sam3ft_anchor.md`, A1-A5, ~17 GPU-hours) and approved by the user 30 Nov. Scored 30 Nov: A1 ✅ (beats the best post-hoc remedy on 3 of 4), A2 ⛔ (beats the free negatives on 2 of 4; LoveDA lost to scope, Vaihingen a tie; `results/sam3ft/ANCHOR_A2_CAUSE.md`), A5 ✅ (only-where-unlabelled beats everywhere on 4 of 4). Answer: yes against post-hoc remedies, not against negatives; no method claim.
9. Routing the target on never-labelled pixels per labelled word (step 1, `prereg/predict_route_s1.md`, CPU, 2 Dec): R1 ⛔ R2 ⛔ R3 ⛔ (rho +0.045). Why tried: A and N fail on different classes. Why a statistic of the labelled tiles and not a hand-written legend relation: 1 of 5 benchmarks has written definitions, and per-class A/N tables had been seen. Root cause (`results/route/R1_CAUSE.md`): no code fault; the published decisions rarely put never-labelled pixels on labelled classes (o ≤ 0.06 on 24 of 25). Candidate 1 stopped as a method.
10. Anchor + scope at 25 labelled tiles (phase 2, `prereg/predict_sam3ft_anchor25.md`, Q1-Q5, G-room hard stop, ~12-16 GPU-hours, written 2 Dec, launch after the specification run with the user's go-ahead). Why although phase 1's branch did not license it (A2 ⛔): the paper needs safety against FT and P at the headline budget (SA above both on 5 of 5 at 200, descriptive), not a win over N. Why SA fixed on every dataset rather than A-or-SA: no label-free rule picks between them. Why not Ev: A5 ✅ already at 200.
11. Does the specification still matter once SAM 3 is fine-tuned (`prereg/predict_spec_ft.md`, scored 3 Dec, `ccc37b2`): F1 ⛔ F2 ⛔ F3 ⛔ F4 ✅ F5 ⛔ F6 ⛔. Why only the query words differ: to isolate the specification. Result: fine-tuning on 25 tiles absorbs it (gap −0.41 to +0.38 vs +2.43 to +22.13 with zero labels). Definitions for never-labelled classes hurt after fine-tuning (−10.07 never-labelled, −3.79 labelled): their extra untrained words drift (`results/spec_ft/FAIL_CAUSE.md`, no code fault). Consequence: anchor25 (row 10) keeps the published words; no definition amendment.
12. Anchor25 amendment A1 (3 Dec, before launch). Why G-rep was replaced: the recorded 200-tile units show that ignoring a third of the classes changes the labelled classes for real (labelled mIoU −15.04 on DLRSD, −3.76 on Vaihingen), so "within 3.0 of FT(25)" would stop on an effect, not a wiring fault. What replaces it: G-unit (CPU: tiles, seed and recipe equal FT(25)'s) and G-rep′ (GPU: nothing ignored reproduces FT(25) within 1.0, draw 0). Why not a single per-dataset tolerance: no tolerance separates an effect of unknown size from a fault. Why P uses tau fitted on the 25 tiles: it is P_U's definition at 200 tiles and the rule every trained arm uses; published-tau PA is reported.
