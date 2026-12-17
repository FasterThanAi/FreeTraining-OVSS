# Pre-registration: never-labelled classes across class partitions and executions (WP HELD of docs/TGRS_PLAN.md)

**Written 17 Dec 2026, before any new partition or execution is run; the user's instruction 17 Dec.** Final review
priority 4: "distinguish a repeatable adaptation failure from a property of a few selected semantic neighbours."

## Design (fixed now)
- **Partitions:** the never-labelled third of the real classes is real-list positions *p* mod 3. The recorded
  partition is p = 1; p = 0 and p = 2 are added (`SB_UNSEEN_PART`). With all three, every real class is never labelled
  exactly once (checked: LoveDA [[1,4],[2,5],[3,6]], Potsdam/Vaihingen [[0,3],[1,4],[2]], DLRSD 6/6/5 classes).
- **Arms on each trained model:** P (published, the unit's thresholds), X (the adapted model), DX (deferral: where the
  zero-label model predicts a never-labelled class it keeps it; elsewhere scope), SX (scope) — all computed on the
  same model, no separate training (`sam3ft_anchor25`, arm FT; LoRA through `sam3ft_lora run-u25`).
- **Adaptations:** FT and LR. **Executions:** seed offsets 0, 1000, 2000 (`SAM3FT_SEED_OFFSET`; the tiles are the
  recorded draw-0 25 tiles in every case). Partition 1, offset 0 = the recorded runs (`Y_FT_<ds>_d0.npz` in
  `sam3ft_anchor25` and `sam3ft_lora`); everything else is new.
- **Draw 0 only, five datasets:** 2 adaptations × (3 × 3 − 1) = 16 new units per dataset, 80 in all (~30-35 h).

| choice | why | alternative not taken |
|---|---|---|
| rotation of the same rule | partitions fixed without outcomes; every class withheld once | random partitions (not every class covered) |
| draw 0 only | cost; the review asks for partitions × executions | three draws (3×) |
| three executions | the review: same-seed retrains move never-labelled IoU widely | one execution (not decisive) |

**Closed results that bear on it:** FT loses never-labelled classes on 4 of 5 at 25 tiles (G-room); LoRA loses more
(L2 ⛔); deferral brings them back (anchor25, LoRA card); same-seed retrains moved Potsdam car 53.6 → 77.9.

## Statistics
Per dataset and partition: means over the three executions; intervals over evaluation scenes (draw 0's Stage B
resamples, shared by all arms and executions) with the executions resampled. U = never-labelled mIoU, Lab = labelled,
H = their harmonic mean (as every never-labelled card). Per-class losses and the spread over executions are tabulated.

## Predictions
| id | | prediction |
|---|---|---|
| Q1 | ⭐ | the failure repeats: FT − P on U < 0 with interval < 0 on ≥ 3 of 5 datasets in each of the 3 partitions |
| Q2 | | LoRA loses more: LR − FT on U < 0 on ≥ 3 of 5 datasets in ≥ 2 of 3 partitions |
| Q3 | | deferral repairs it: DX − P on U ≥ −1.0 for FT on ≥ 4 of 5 datasets in each partition |
| Q4 | | deferral beats the adapted model on H: DFT − FT on H > 0 with interval > 0 on ≥ 4 of 5 in each partition |

**Consequence.** Q1 holds: the never-labelled cost is stated as repeatable across class partitions; fails: it is
stated as partition-specific, with the partitions where it holds. Q3/Q4 decide whether deferral stays the general
recommendation. Card `scripts/held_card.py`, runner `scripts/run_held.sh` (worktree `~/fable-geo` during the code
freeze), results `results/held/`.
