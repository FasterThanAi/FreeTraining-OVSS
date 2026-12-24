# Pre-registration: fine-tuned SAM 3 with never-labelled pixels as negatives for the labelled words

Written 25 Nov 2026, before any run and before any score of this arm exists. User's go-ahead 25 Nov ("start with 1",
after `docs/NOVELTY_ROUND2.md` §2 proposed it). Follows phase P3 of `prereg/predict_sam3_finetune.md` (F6) and runs
after phase 0 (`prereg/predict_sam3ft_scope.md`). Script `scripts/sam3ft_neg.py` (CPU self-test
`python scripts/sam3ft_neg.py selftest`); runner `scripts/run_sam3ft_neg.sh` (log `~/logs/sam3ft_neg.log`); results
`results/sam3ft/SCORECARD_neg.md`, `results/sam3ft/sam3ft_neg.json`.

## 1. Why

P3 measured that SAM 3 fine-tuned on 200 tiles, with a fixed third of the classes never labelled, loses those
classes (F6 ✅). FT − P on never-labelled classes, land-cover IoU, mean of 3 draws (`results/sam3ft/SCORECARD.md`):
LoveDA −10.48 [−12.29, −8.64], Potsdam +0.65 [−0.85, +2.26], Vaihingen −18.41 [−21.27, −15.46], UAVid −4.89
[−7.60, −2.59], DLRSD −4.81 [−6.70, −3.01].

P3 inherited Stage B's rule (`prereg/predict_prompt_stageb.md`, line 56): never-labelled pixels are unlabelled, "so
they are neither positives nor negatives for any query". In `scripts/sam3_finetune.py`, `train_ft` sets them to 0 and
the loss mask is `g_ > 0`. That rule throws away information the user has: whoever draws every labelled class on a
tile knows that the rest of the tile is none of those classes. Without that negative nothing in training stops a
labelled word, including the catch-all words of LoveDA and UAVid (`background` is labelled there), from spreading
into never-labelled regions.

This is where the lost pixels went (`results/sam3ft/unseen_flow.json`, never-labelled pixels, published → FT):
given to a labelled class, Potsdam 5.7 → 16.3%, Vaihingen 3.6 → 22.9%, DLRSD 19.0 → 33.1%; discarded, LoveDA
34.1 → 54.2%, UAVid 10.3 → 18.3%. On LoveDA and UAVid the discard column is the catch-all, which is a labelled word
there; on DLRSD it is the sink (no word), reached only through thresholds.

So F6 may measure the protocol rather than fine-tuning. If this arm removes most of the loss, the paper's
recommendation changes from "fine-tuning costs the open vocabulary" to "fine-tune with the negatives the labels
already give". If it does not, F6 stands with its strongest objection answered.

**Peeking ceiling (CLAUDE.md rule).** The most this arm can recover on never-labelled classes is FT's loss itself:
10.48 / 18.41 / 4.89 / 4.81 on the four losing datasets (Potsdam has no loss). The room is large on LoveDA and
Vaihingen, small on UAVid and DLRSD (about the size of a scene interval).

## 2. Design (one change from P3)

Held fixed, as P3: the 15 U units (5 datasets × 3 draws), 200 calibration tiles, the never-labelled classes
(`prompt_stageb.unseen_classes`), the tile order and seed (`sb_seed(d, 'U')`), SAM 3's released few-shot recipe,
1000 steps, the never-labelled words skipped in training, τ refitted for labelled classes with the never-labelled
rows zeroed and published τ for the others, scoring on Stage B's 300 evaluation tiles per draw by the published
segmentor end to end, G-init / G-loss / G-restore.

The change: in training, pixels of never-labelled classes are relabelled to NEG = 250 instead of 0. They enter the
loss mask, with target 0 for every labelled word. Implementation: a wrapper around `train_ft` (no line of
`sam3_finetune.py` is edited; the runner checks it is the committed version).

Why and why not (also `docs/DECISIONS.md` C17):

| decision | why | not taken, and why | status |
|---|---|---|---|
| negatives for labelled words only; never-labelled words stay skipped | the user knows "not a labelled class", not "this is road"; training the never-labelled words would use their labels | negatives for the never-labelled words on labelled pixels: also free information, but it trains words P3 kept out, so the arm would no longer isolate one change | argued |
| τ rule unchanged (never-labelled rows zeroed in the τ fit) | isolates the training change | using never-labelled pixels as negatives in the τ fit too: the same information, a second change; can be added later (needs GPU score maps) | untested |
| compare with P3's record, with phase 0's same-seed retrain as the noise | P3's files are the claim under test; GPU training is not bit-reproducible (T10), and phase 0 retrains P3 exactly | a second plain retrain here: +8 GPU-hours for what phase 0 already measures | argued |
| 200 tiles, P3's unit | F6 was measured there | 25 tiles (the headline budget): only if this arm passes | – |
| scope (published weights for never-labelled words) not combined here | one change at a time; phase 0 measures scope on the P3 rule | N + scope: a CPU-free follow-up needs N's weights; not kept (disk 17 GB) | untested |

## 3. Closed results that bear on it

- Stage B B3: changes of unseen classes under learned prompts were argmax competition. Supports.
- `unseen_flow.json`: LoveDA's loss is mostly discard. Discard into a labelled catch-all is addressed by the
  negatives; discard below the threshold is not. Which of the two it is is not in the records. A risk for LoveDA.
- Partial-label and background-shift work (MiB, PLOP; marginal and exclusion losses) predicts that unlabelled
  regions treated as background mislead training; not read yet. To be read before any claim about this arm.
- Fewer than two closed results predict failure.

## 4. Gates (hard stops)

- **G-self**: `selftest` passes (relabelling, loss mask and targets, wrapper arguments, G-skip, predictions).
- **G-card** (checked on CPU before this file was committed): with P3's files standing in for N, the scorer
  reproduces F6 exactly (−10.48 / +0.65 / −18.41 / −4.89 / −4.81) and every N − FT difference is 0.00.
- **G-skip**: a never-labelled word reaching training stops the run.
- **G-same**: per draw, N's calibration tiles, never-labelled classes, recipe and evaluation tiles equal P3's, and N
  records that the negatives rule ran.
- **G-init / G-loss / G-restore**: as P3.
- Budget: 12 GPU-hours, then ASK_USER (expected ~8.5 h).

## 5. Predictions

Losing datasets (F6 < −0.5, fixed from P3's record): LoveDA, Vaihingen, UAVid, DLRSD. Noise ν_U per dataset:
|mean over draws of (phase 0 retrain − P3)| on never-labelled mIoU, from `results/sam3ft/sam3ft_scope.json`
(if phase 0 has not run, ν is not applied and the scorecard says so).

| id | prediction | why |
|---|---|---|
| N1 ⭐ | **the loss is mostly the protocol**: N − FT on never-labelled ≥ ½ (P − FT), with interval above 0 and above ν_U, on ≥ 3 of the 4 losing datasets | the competition and catch-all routes are exactly what the negatives penalise; risk: LoveDA threshold discard, and UAVid/DLRSD's small room |
| N2 | labelled classes keep the gain: N − FT on labelled ≥ −1.0 on ≥ 4 of 5 | the negatives are true labels for the labelled words; they should not hurt them |
| N3 | the competition route closes: never-labelled pixels given to labelled classes fall at least half way from FT back to P, on ≥ 2 of Potsdam, Vaihingen, DLRSD | the mechanism of N1 |
| N4 | no cost at all: N − P on never-labelled ≥ −0.5 on ≥ 4 of 5 | a guess, stricter than N1: the never-labelled words' own scores can still drift through the shared weights (phase 0's scope arm measures that part) |
| N5 | land-cover over all real classes N − FT, interval above 0, on ≥ 3 of 5 | follows from N1 and N2 |

## 6. Branches

- **N1 ✅**: F6 is mostly the protocol. The paper reports P3 and N side by side, and recommends fine-tuning with
  negatives. A 25-tile check and N + scope go to a new pre-registration.
- **N1 ⛔, N3 ✅**: the competition route closes but never-labelled classes still lose: the loss is in their own
  scores (phase 0's scope arm is then the remedy to test).
- **N1 ⛔, N3 ⛔**: F6 stands as measured; the paper says the negatives were tried.
- A failed gate: no verdict; root cause first (CLAUDE.md), written to `results/sam3ft/`.

## 7. Cost and limits

- ~8.5 GPU-hours (P3's 15 units took 8.2 h, `~/logs/sam3ft.log`), peak ~5.9 GB; after phase 0 in the queue.
- One fine-tune per unit; one budget; one choice of never-labelled classes per dataset; weights not kept.
