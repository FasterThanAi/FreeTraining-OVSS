# Pre-registration: adapting SAM 3 with 5 tiles, seven further draws

**Written 1 Jan 2027, before any run.** User's request ("yes and do properly"). The GPU part starts only after the user has seen its cost.

## Why
The paper's 5-tile results rest on three draws of five tiles. For the frozen memory, three draws gave +4.14 [2.67, 5.62] on LoveDA and seven further draws gave -2.80 (`results/frozen_memory/SCORECARD.md`).
A reviewer can ask whether the fine-tune and LoRA would do the same. The earlier interval resampled scenes only, so it could not show how much depends on **which** five tiles are labelled.

**Closed results that predict failure.** Frozen memory at 5 tiles (M1 failed). The tuned rule with 5 tiles falls below the zero-label model on LoveDA and DLRSD. On draws 1-3 the fine-tune did not help on LoveDA
(-0.62 [-1.57, +0.44]). What is different: an adapted model is trained, not voted, and its gains on Potsdam, Vaihingen and UAVid were 4.5 to 8.7 points, well above the size of the memory's gain.

## Design
| choice | why | alternative not taken |
|---|---|---|
| draws 4-10 (code 3-9) of the recorded ten-draw rule, `label_curve.sel_extra`; five tiles = `sb.cal_subset(S, 5)`; 300 recorded evaluation tiles (UAVid 70 frames) | never used for an adapted model; the same draws the frozen memory was confirmed on | new random draws: no recorded comparators (argued) |
| fine-tune (unit n5) and LoRA (unit L5) exactly as recorded: 250 steps, seed rule `sb_seed(d, 'n5')`, thresholds fitted on the five tiles | one change only: the draw | tuning anything at 5 tiles (would need labels); deeper or fused arms: never run at 5 tiles |
| learned words (Stage B, n = 5) on the same draws | the closest use that does not adapt SAM 3 on UAVid and DLRSD at 5 tiles | textual inversion, closest on Potsdam and Vaihingen: about 20-35 min per run in its own code, left out for cost; ConceptBank, network, fusion: behind or costly (stated as a limit) |
| tuned rule at 5 tiles, zero-label model, frozen memory: recorded or CPU | free | - |
| **primary interval: two levels**, draws and scenes both resampled (10,000 resamples of seven draws; scene weights as everywhere) | the question is the draw | scenes only: reported beside it, for comparison with the paper's tables |
| one training seed per draw | the draw-to-draw spread then contains the seed spread | more seeds: cost |

The adapted arm compared with learned words is fixed here from draws 1-3, not chosen on the new draws: LoveDA fine-tune, Potsdam LoRA, Vaihingen LoRA, UAVid fine-tune, DLRSD LoRA.

## Predictions (new draws only; land-cover mIoU)
| id | | prediction |
|---|---|---|
| V1 | * | the fine-tune beats the zero-label model, two-level interval above 0, on at least 3 of 5 (expected: Potsdam, Vaihingen, UAVid) |
| V2 | * | LoRA does the same on at least 3 of 5 |
| V3 | | LoveDA: the fine-tune does no large harm, mean fine-tune - zero-label >= -1.5 |
| V4 | * | the fixed adapted arm beats learned words, two-level interval above 0, on at least 3 of the 4 datasets other than LoveDA |
| V5 | | the fine-tune beats the tuned rule, two-level interval above 0, on at least 4 of 5 |
| V6 | | three draws did not mislead: the fine-tune's mean gain on the new draws is within 2.0 of its gain on draws 1-3 on at least 4 of 5 |
| V7 | | LoRA is no worse than the fine-tune: mean LoRA - fine-tune >= -0.5 on at least 3 of 5 |

## Gates (a failed gate stops the run; its cause is found before anything is scored)
- **G-sub**: tiles equal those that `frozen_memory.draws` derives on its own from the records; no labelled tile is an evaluation tile.
- **G-init, G-restore, G-hook, G-loss**: as in the recorded runs.
- **G-rep**: before the new draws, the wrapper repeats Potsdam draw 1 (code 0) for the three arms; each must be within 1.5 of its record (same-seed training noise measured so far: up to 1.19).
- **G-zero**: the zero-label counts of the scorer equal the recorded ones on every new draw.

## Consequences, fixed now
- V1 and V2 hold: the 5-tile advice stays; the limitation "not repeated on further draws" is replaced by the result; a table of the ten draws goes to the supplement.
- V1 or V2 fails: the advice at 5 tiles names only the datasets where it holds. If the fine-tune's interval is below 0 anywhere, the text says that adaptation can hurt with 5 tiles.
- V3 fails: "does no measurable harm on LoveDA" is removed.
- V4 fails: "clearly ahead in 13" is restated without the 5-tile cells that do not hold; the text says that learned words are level at 5 tiles.
- Table III and the 14-of-15 count keep draws 1-3, as every other budget does; the text gives the new draws beside them, whatever they show.
- No other recipe, budget or draw is tried after seeing the results. If the time limit stops the learned words, V4 is reported as not tested.

## Cost (from the recorded seconds per step and per tile)
Fine-tune 7.2 h, LoRA 9.4 h, learned words 5.5 h, G-rep about 0.5 h, loading and gates about 1 h: **about 23-24 GPU-hours** in all, or about 18 h without learned words. Stop at 28 h. Order: G-rep, fine-tune, LoRA, learned
words, dataset by dataset; a stopped run continues where it ended. Disk: under 50 MB, no weights kept.

Files: `scripts/five_draws.py`, `scripts/run_five_draws.sh`; outputs `~/fable_outputs/five_draws/`; results `results/five_draws/`.

## Amendment A1 (1 Jan, after G-rep stopped the run; no new draw trained)
G-rep: fine-tune +0.44 and LoRA +0.29 pass; learned words -1.80 (67.56 against 69.36) fails its limit of 1.5. Checked so far: same five tiles, same seed, zero start, code unchanged since the record except two switches that are off; the training loss already differs in the first 50 steps. The limit came from the noise of the fine-tune; the noise of learned words at 5 tiles was never measured.

Test, read by this rule, written before it runs (Potsdam draw 1, about 1 h): the November weights scored today (probe); the original code of commit 656b4da, unchanged, three times; the wrapper three times more.
- **Scoring fault**: the probe is more than 0.05 from the record. Stop, find it.
- **Wrapper fault**: the mean of the original code's three reruns differs from the mean of the wrapper's four runs by more than 1.0. Stop, find it.
- **Training noise (limit too tight)**: neither, and the original code's own reruns also spread: the range over its runs, the record included, is at least 1.5. Then learned words pass G-rep, the noise is stated wherever the paper uses this arm at 5 tiles, and the run continues with all predictions, seeds and consequences unchanged.
- **Anything else** (for example both codes agree with each other and not with the record): unexplained; the learned-words arm waits and the user is told. Fine-tune and LoRA passed their gate and may run.
