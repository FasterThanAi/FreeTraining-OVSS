# Pre-registration: does deferral remove the 5-tile loss on DLRSD?

**Written 2 Jan 2027, before any run.** User's go-ahead for about 5 GPU-hours on DLRSD ("do this").

## Why
On draws 4-10, adapting SAM 3 with 5 tiles lost about five points on DLRSD (`results/five_draws/SCORECARD.md`). Five tiles contain no pixel of 7 to 11 of the 17 classes, and read afterwards, those classes carry the whole loss (`cause.json`).
The paper already has a rule for classes without labels (Eq. 4, deferral): where the original model decides an unlabelled class, keep it; decide the rest from mixed scores. It was tested at 25 and 200 tiles, with classes we hid. Here the classes are missing by themselves, which is what a user with five tiles meets.

**What can be known before the run.** If every missing class went back exactly to its zero-label IoU and nothing else changed, the change against the zero-label model would be +0.45 (fine-tune) and +1.50 (LoRA) instead of -5.04 and -4.86. That is arithmetic, not a bound: kept pixels can cost the labelled classes or clean them.
**Keeping the missing classes is nearly built in**: every pixel the original model gives to a missing class stays there. So D2 to D4 are the real test: is anything gained once the loss is gone?

**Closed results that predict failure.** Deferral cost the fine-tune's labelled classes 1.9 points on UAVid at 200 tiles, and LoRA's on DLRSD at 25 tiles 3.2 points against the mixed scores alone (53.06 to 49.91, `results/sam3ft/SCORECARD_lora.md`). The gain left to win is small.

**Not independent.** The loss and its cause were found on these same seven draws. No deferral output at 5 tiles has been computed on any dataset. The text must say that the question came from these draws.

## Design
| choice | why | alternative not taken |
|---|---|---|
| DLRSD only | the only dataset of the five with classes missing from the five tiles (0 on all ten draws of the others); with no missing class the rule changes nothing | LoveDA: its loss comes from a rare class, not a missing one; a "rare" rule would need a cut-off chosen on these tiles |
| U = land-cover classes without a single labelled pixel in the five tiles | the annotator knows it, no threshold, no peeking | U by low share: needs a cut-off (untested) |
| draws 4-10 (code 3-9), the recorded 5-tile recipe unchanged, same tiles and seeds | the loss to be repaired is the one measured there | leaving the missing words out of training: a second change |
| the plain adapted model and every rule scored from the **same** trained weights | same-seed retraining differs by up to 1.2 points; within one run the comparison is exact | comparing with the recorded runs |
| thresholds: missing classes published, labelled ones fitted on the five tiles for the scores in use | Eq. 4 as written in the paper | - |
| two-level interval (draws and scenes) as in `predict_five_draws.md` | the same question | - |
| weights kept (about 0.7 GB) | the last run did not keep them and this run is the price | - |

Arms: A zero-label model (published thresholds); X adapted model as recorded; **D deferral**; S the mixed scores alone (descriptive); P zero-label model with labelled thresholds fitted (descriptive). For fine-tune (FT) and LoRA (LR).

## Predictions (land-cover mIoU, mean of the seven draws)
| id | | prediction |
|---|---|---|
| D1 | * | deferral repairs: D - X above 0, two-level interval above 0, for both FT and LR |
| D2 | * | the loss is gone: D - A >= -0.5 for both |
| D3 | * | adaptation then pays: LR's D - A above 0, two-level interval above 0 (LoRA is the arm fixed for DLRSD in advance; borderline by the arithmetic above) |
| D4 | | labelled classes: mean IoU of D - X on them >= -1.0 for both |
| D5 | | missing classes: mean IoU of D - A on them >= -1.0 for both (nearly built in) |
| D6 | | LR's D is above FT's D (mean) |

## Gates
- **G-sub**: tiles equal the recorded ones; the number of missing classes equals `cause.json`.
- **G-init, G-restore, G-loss, G-hook** as in the recorded runs. **G-pub**: zero-label counts equal the recorded ones on every tile. **G-px**: per-pixel decisions give the same counts as the histogram route. **G-scope**: the missing rows are exact copies. **G-nest**: D never removes a pixel that A gives to a missing class.
- **G-rep**: X against the recorded run of the same draw. Each draw within 3.0, and the mean of the seven within 1.0. Why not 1.5 per draw: 14 comparisons with noise up to 1.2 would stop a sound run by chance.

## Consequences, fixed now
- D1 and D2 hold: the 5-tile advice gains one sentence: if a class is missing from the tiles, let the original model decide it; on DLRSD this removed the loss. If D3 also holds: and left a gain.
- D2 holds, D3 fails: deferral makes five tiles harmless there, not useful; the text says so.
- D1 or D2 fails: the advice stays as it is (label more, or leave the model alone), and the failure is reported.
- LoveDA's loss stays without a remedy, whatever happens here. The main tables do not change. No other rule, cut-off or draw is tried on these tiles.

Cost: about 20 min (FT) and 25 min (LR) per draw, **about 5.3 GPU-hours**; stop at 7 h. Files: `scripts/five_defer.py`, `scripts/run_five_defer.sh`; outputs `~/fable_outputs/five_defer/`; results `results/five_defer/`.
