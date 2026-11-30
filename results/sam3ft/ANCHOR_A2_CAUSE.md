# Anchor phase 1: why A2 failed (root-cause check, 30 Nov 2026)

Scorecard: `SCORECARD_anchor.md` (`afafd43`). A1 ✅ A2 ⛔ A3 ✅ A4 ✅ A5 ✅. Pre-registered branch: the anchor beats the
post-hoc remedies but not the free negatives; both are reported as training-time remedies; no method claim.
Every number below is copied from `SCORECARD_anchor.md`, `~/logs/sam3ft_anchor.log` or `~/logs/sam3ft_scope.log`.

## 1. Is it our code? Checks, all passed

- Self-test (`scripts/sam3ft_anchor.py selftest`): with the anchor off the training loop equals `train_ft` bit for
  bit; with a zero teacher it equals `train_ft_neg` (arm N's loop) bit for bit. So A and N differ only in the target.
- Run gates on all 30 dataset-arm-draws: G-sub (same tiles, same never-labelled classes, P and N evaluation equal to
  the records), G-pubτ, G-scope (the never-labelled rows of SA equal the published scores on every tile), G-restore
  (agreement 1.00000, max |Δ| 0.0000), G-teacher recompute (max |Δ| 0.0000, limit 0.02). No gate fired.
- SA uses phase 0's own functions (`sam3ft_scope.mix_rows`, `decide_grid`), not a copy.
- Training loss falls on every draw (e.g. LoveDA A 0.2434 → 0.1350); the teacher is in [0, 1].
- B and N are read from the recorded files; the card on records alone reproduced phase 0 before the run
  (LoveDA N − B on H +1.10 [+0.35, +1.91], same as the phase-0 record).

No fault in our code or logic was found.

## 2. Where A2 fails

A2 needs SA − N > 0 with the interval above 0 on 3 of the 4 losing datasets. It holds on UAVid (+11.40) and DLRSD
(+10.09) and fails on two:

- **LoveDA, SA − N −1.40 [−2.28, −0.52].** The anchor itself beats N here (A − N on H +1.04 [+0.44, +1.72]); scope
  at inference takes it away: U falls from A 46.53 to SA 43.07 (forest 36.47 → 30.99, road 56.60 → 55.15).
  Scope lowering LoveDA's never-labelled mIoU is not new: in phase 0, scope on the plain fine-tuned model (S) was
  below FT on U in all three draws (29.05 / 24.97 / 27.10 vs 30.76 / 31.86 / 35.64, `~/logs/sam3ft_scope.log`),
  which is why phase 0's best LoveDA remedy was CSf, not S. The cause is the scope rule on LoveDA, a recorded
  property; it is not the anchor's training.
- **Vaihingen, SA − N −0.20 [−0.42, +0.07]:** a tie. Unscoped, the anchor is slightly below N (A − N on H −0.28
  [−0.43, −0.11]; on Lab −0.47 [−0.67, −0.27]).

## 3. Descriptive only (not a verdict, not re-scored)

The pre-registration fixed SA (anchor plus scope) as the method. Read from the tables after the fact, the unscoped
anchor A against N on H: LoveDA +1.04 [+0.44, +1.72], Potsdam +0.17 [−0.07, +0.40], Vaihingen −0.28 [−0.43, −0.11],
UAVid +2.35 [+1.84, +2.64], DLRSD +7.56 [+5.54, +9.75]. Scope helps a lot on UAVid (A 60.60 → SA 69.65) and DLRSD
(38.84 → 41.37) and hurts on LoveDA (54.08 → 51.63). Choosing per dataset between A and SA would be a rule chosen
on these tiles; it needs its own pre-registration (with a label-free or calibration-tile rule for the choice)
before it can be claimed.
