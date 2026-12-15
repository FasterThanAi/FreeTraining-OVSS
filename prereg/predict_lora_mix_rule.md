# Pre-registration: a deployable per-class mixing rule for LoRA (rule K)

**Written 15 Dec 2026, before any rule result; approved by the user 15 Dec ("start 4 also").** The pre-registered branch of
`predict_lora_mix.md` (M1 ✅): with the per-class ceiling above the best repair on 3 of 5, a rule that a user can apply is
tested, with PC* as its ceiling. M3 ✅ (ρ +0.30): classes with fewer labelled pixels preferred a lower λ.

| choice | why | alternative not taken |
|---|---|---|
| rule K, fixed now: λ_c = 0 (published weights) for a class with no labelled pixel in the 25 tiles; λ_c = 0.5 for a class with under 1 % of the labelled pixels; λ_c = 1 (LoRA) otherwise; thresholds per class refitted on the 25 tiles as every arm | uses only what a user has (the labels drawn); follows M3's direction; one threshold, set before any result | λ fitted per class on the calibration tiles: in-sample (LoRA trained on them), so biased to 1; cross-fitting would retrain LoRA per fold (cost) |
| same retrained adapters as the ceiling run (`~/fable_outputs/lora_mix/W_*`), no training; every arm rescored on the same weights | K − bars is then exact; PC* reproduces the ceiling run | – |
| units U25 (never-labelled) and L25 (all labelled), five datasets, three draws | as the ceiling | – |

**Closed results that bear on it:** WiSE-FT (an interior λ) kept little of the labelled gain; scope (λ = 0 for unlabelled
words) was far below deferral on LoRA. Rule K differs from scope only for rare labelled classes, so a small effect is
expected; the ceiling (PC*) bounds it.

**Gates:** self-test; G-init / G-λ0 / G-restore exact; G-W (saved adapters load, names and shapes match); G-px; the
ceiling arm PC* reproduces the recorded ceiling run per unit within 0.01 (same weights, deterministic scoring).

| id | | prediction |
|---|---|---|
| K1 | ⭐ | never-labelled unit: K − max(LR, SLR, DLR, G) on H > 0 with interval > 0 on ≥ 3 of 5 |
| K2 | | all labelled: K does no harm to LoRA: K − LR on land-cover ≥ −0.3 on ≥ 4 of 5 |
| K3 | | K recovers at least half of the ceiling's gain over the best bar (U25, H) on ≥ 3 of 5 |

**Consequence.** K1 holds: rule K is reported as a method candidate with its limits (one rule, one threshold). K1 fails:
per-class mixing stays a measured ceiling; no rule is claimed. Files: `scripts/lora_mix.py` (`--load`), card
`scripts/task4.py`, runner `scripts/run_task4.sh`, outputs `~/fable_outputs/lora_mix/MXK_*`.

## Amendment A1 (15 Dec 2026, 20:10; before any rule result was read)
Budget only. Scoring takes about 18 min per unit-draw (the ceiling run's pace: every λ configuration is scored on all
evaluation tiles), so 30 unit-draws need about 9 h, not the 6 h the runner allowed (my estimate, not a run fault).
The runner was stopped after four completed unit-draws (kept, skipped on restart; no MXK file or rule score was
opened) and relaunched with a rule budget of 11 h. Predictions, gates, rule and threshold unchanged.

## Amendment A2 (16 Dec 2026, 02:05; after the faulty U25 numbers were seen)
Code fault, not a rule change (`results/task4/RULEK_CAUSE.md`): the first run counted ignored classes' pixels from the
full ground truth, so U25 never applied the pre-registered rule. U25 is rescored with the rule as written above,
on the same saved adapters, with the same gates (G-ceil exact). Because the faulty U25 numbers were seen before the
fix, this is reported; the rule, its 1 % threshold, K1-K3 and the bars are unchanged, and no other variant is tried.
