# Pre-registration: pair-isolated deferral on LoRA (never-labelled classes, 25 tiles)

**Written 17 Dec 2026, before any PI number exists; the user's go-ahead 17 Dec ("do 1 and 2 both, properly").**
Origin: external feedback (17 Dec) proposed "competition-isolated adaptation" (learned class-pair corrections). Its
mechanism on a frozen model is prior art (PhraseSAM, arXiv 2611.36989, method read 17 Dec: directed pair a→b, acts
only where a ranks first and b second, each pixel changes once, thresholds from unlabelled images) and our closed
results predict a frozen version fails (Stage 0 C1: a peeking probe on frozen scores adds ≤ +1.92; every frozen use
is below adaptation at 25 tiles; MapCtx and combiner). What survives, with no training, is the isolation itself
applied to the adapted model. This is a refined deferral rule, not a method claim.

## The rule (fixed now)
Per pixel, with the saved U25 LoRA adapters of the ceiling run (`~/fable_outputs/lora_mix/W_U25_*`):
- a* = LoRA's decision among the labelled classes (never-labelled score columns set to 0; the scope arm's
  thresholds, fitted on the 25 calibration tiles as every arm);
- u* = the zero-label model's best never-labelled class (first index on ties);
- the pixel goes to u* iff u* passes its zero-label threshold AND the zero-label model ranks u* above a* (higher
  score; ties to the lower index); otherwise a*.
Labelled-vs-labelled comparisons are LoRA's; every comparison involving a never-labelled class is the zero-label
model's. Deferral (DLR) keeps u only where the zero-label model ranks u first over all classes; PI asks only whether
u beats the class LoRA chose. Code: `scripts/lora_mix.py` `decide_pi` / `conf_pi`, `--pi` mode (no training).

| choice | why | alternative not taken |
|---|---|---|
| a* from LoRA with never-labelled columns removed | the comparison among labelled classes is what LoRA learned | scope's a* (lets zero-label never-labelled scores compete with LoRA's labelled scores: the mixed-model comparison rule K and scope already showed fails) |
| u* vs a* decided by the zero-label scores | the isolation: no comparison mixes the two models | a learned pair residual (feedback's proposal; frozen version predicted to fail, see above) |
| zero-label thresholds for u*, scope thresholds for a* | as deferral, so PI − DLR isolates the pair rule | refitted thresholds (one more variable) |
| unit U25 only, five datasets, three draws, same saved adapters | PI equals LoRA when no class is unlabelled | L25 (identical by construction) |

**Closed results that bear on it:** deferral is already strong (UAVid U: LoRA 17.81, DLR 58.84); rule K and scope
(mixed-model comparisons) failed; the best searched per-class mixture is only +0.88 to +5.17 H above DLR, which bounds
the room for rules of the mixing family (PI is not in that family: it is per pixel and per pair). Expected: a small
effect either way; the trade is more never-labelled recall (u wins against one class, not all) against precision.

## Gates (hard stops)
G-init / G-lambda0 / G-restore exact; G-W (saved adapters load); G-px; **G-rep:** the recomputed arms P, LR, G, SLR,
DLR equal the ceiling run's MX files exactly on every unit-draw (same weights, deterministic scoring); **G-sup:** every
pixel the zero-label model gives a never-labelled class is given that class by PI (by construction; checked per tile).

## Predictions (U25; H = harmonic mean of never-labelled and labelled mIoU; mean of three draws, scene intervals)
| id | | prediction |
|---|---|---|
| Q1 | ⭐ | PI − DLR on H > 0 with interval > 0 on ≥ 3 of 5 |
| Q2 | | labelled classes: PI − DLR on Lab ≥ −0.3 on ≥ 4 of 5 |
| Q3 | | PI recovers ≥ half of the searched mixture's lead over DLR (PI − DLR ≥ 0.5 (PC* − DLR), H) on ≥ 3 of 5 |

**Consequence.** Q1 holds: PI is reported as the recommended repair for never-labelled classes under LoRA (a rule,
no claim of method novelty; PhraseSAM and deferral cited). Q1 fails: deferral stays the recommendation and the
competition-isolation idea is closed for this project; no second variant is tried on these units.
Runner `scripts/run_pair_iso.sh`, log `~/logs/pair_iso.log`, budget 6 h GPU; card `scripts/pair_iso.py`, results
`results/pair_iso/`.

## Clarification C1 (17 Dec 2026, 19:40; before any DLRSD PI number existed)
The run stopped on DLRSD with an IndexError (`results/pair_iso/DLRSD_STOP_CAUSE.md`): DLRSD has no catch-all class,
so a rejected pixel goes to a sink index outside the score columns, and the rule read a score there. Our code fault.
The rule above compares u* with a* "including the catch-all"; for a sink a rejection has no score, so u* beats it iff
u* passes its own zero-label threshold. Implemented with self-tests (sink datasets, sink a*); the four completed
datasets do not reach this branch (they have a catch-all column) and their G-rep passed exactly. DLRSD is rerun alone;
nothing else changes.
