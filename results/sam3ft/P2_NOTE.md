# Phase P2 (n = 5 and 200): why F2 failed, checked before reading it (24 Nov 2026)

F2 predicted that the fused published model beats fine-tuned SAM 3 at 200 tiles on at least 3 of 5 datasets. It does on
LoveDA only (`SCORECARD.md`: FS − FT +1.37 [+0.44, +2.19]); DLRSD +2.07 [−0.24, +3.94] touches 0; Potsdam −0.53,
Vaihingen −0.34 (both n.s.); UAVid −2.23 [−2.82, −1.55]. F5 passes (4 of 5; LoveDA −0.62 [−1.57, +0.44] at 5 tiles).

## Fault in our code or logic? Checked

1. **The model the fine-tune starts from is published SAM 3, and it is restored after each unit.** All G-init and
   G-restore lines in `log_*.txt` (5 datasets, n = 5 and 200, every draw) read agreement 1.00000, max |delta| 0.0000;
   no gate line is anything but ✅, and no ⛔ or `!!` line appears in the logs.
2. **Same tiles, same arms.** FS, SS, P_C, L_B are the recorded Stage C / Stage B values on the same EV300 tiles (the
   card pairs by draw and scene). The 25-tile row of the same card reproduces P1 (`8b968e2`).
3. **Steps.** n = 200 used 1000 steps, n = 5 used 250, as pre-registered (`prereg/predict_sam3_finetune.md` §2).

No fault was found. The failure is a measured result: at 200 tiles fine-tuned SAM 3 is level with the fused published
model on Potsdam and Vaihingen, ahead on UAVid, behind on LoveDA.

## Two design asymmetries that are known, not faults (both already open questions)

- FT's τ is refitted on its own training tiles; FS's α, w, τ are fitted on cross-fitted pixels, and each of its
  students sees n/2 tiles (`docs/DECISIONS.md` C7, C12). This favours FT; the ensemble control (E1-E6, queued) and the
  fused fine-tune at 200 (B1-B5, queued) measure it.
- One fine-tune seed per draw (B7). DLRSD's 200-tile FT varies 60.76 / 67.32 / 73.86 across draws, so its interval is
  wide.

## Why F2 was predicted, and where the reasoning went wrong

The pre-registration (`def6c50`, 23 Nov 07:03, before any fine-tune had run) gives one line for F2: no closed result
predicts its failure, because "the student grows strongest at 200" (Stage C C4: SS − L_B up to +18.29). Two flaws:
- **Wrong comparison.** The student's growth was measured against learned prompts (about 8k numbers through a frozen
  SAM 3), not against 40.5M trained weights, which also grow with labels.
- **No evidence read as support.** "No closed result predicts failure" was true only because SAM 3 had never been
  fine-tuned here.

F1 failed at 25 tiles (23 Nov) before P2 ran, so F2 was already likely to fail; it was not changed (pre-registration
rule). What the table shows: the student's argument holds where the student alone is close to or above FT at 200
(DLRSD SS − FT +4.89, LoveDA +0.70; FS − FT +2.07, +1.37) and fails where SAM 3 is already strong (Potsdam, Vaihingen,
UAVid: SS − FT −1.91 to −4.82; FS − FT −0.34 to −2.23). Under the 24 Nov rule (why and why not), this one-line reason
would not pass.

## Read from the table (descriptive)

- At 200 tiles the student alone beats fine-tuned SAM 3 on DLRSD (FT − SS −4.89 [−6.84, −2.51]) and is level on LoveDA
  (−0.70 [−1.49, +0.10]); it is behind on Potsdam, Vaihingen, UAVid (+1.91 to +4.82). The 200-tile fused fine-tune
  (B1-B5) is the run that asks whether the two together beat both.
- FT's lead over FS shrinks from 5 to 200 tiles on 4 of 5 (plain means, FT − FS): LoveDA +2.57 → −1.37, Potsdam +1.94
  → +0.53, Vaihingen +1.66 → +0.34, DLRSD +6.97 → −2.07; UAVid +2.47 → +2.23 stays.
