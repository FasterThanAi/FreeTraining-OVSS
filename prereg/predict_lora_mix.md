# Pre-registration: per-class mixing of the zero-label and LoRA weights (peeking ceiling)

**Written 11 Dec 2026, before any code or run; approved by the user 12 Dec 2026 (GPU, about 12-15 hours).** The commit
hash is the timestamp. Source: the survey of 11 Dec (`docs/LIT_REVIEW_GAPS_2026-12.md`, gap B), papers read in full in
`docs/PRIOR_ART_SURVEY_READ.md`. Stage 0 of a possible method; nothing beyond this ceiling runs without a new
pre-registration.

## 1. Why

LoRA on 25 tiles is the paper's recommended arm, and it loses the classes nobody labelled more than the plain
fine-tune (`results/sam3ft/SCORECARD_lora.md`, L2 ⛔). SAM 3 answers one class word per forward pass, so the adapted and
the published weights can be mixed **differently for each class**: for class c, the adapter update is scaled by
λ_c ∈ [0, 1] (λ_c = 0: the published model; λ_c = 1: LoRA). The repairs measured so far are points of this family or
pixel rules on top of it: *scope* is λ = 0 for never-labelled words and 1 for labelled ones; *deferral* is scope plus
"where the published model predicts a never-labelled class, keep it"; a global λ is the WiSE-FT form in adapter space.
No study we read mixes per class (ConOVS mixes per image by dataset likelihood; WiSE-FT one global coefficient). The
project rule asks for the peeking ceiling first: λ_c chosen with hindsight on the evaluation tiles.

| choice | why | alternative not taken, and its status |
|---|---|---|
| retrain LoRA exactly as the recorded units (`sam3ft_lora.py`: L25 = all classes labelled, U25 = the never-labelled unit of anchor25; same tiles, order, seeds, recipe) and **save the adapter weights** (they were not kept) | the mixing needs the weights; the recorded runs are the bars | reuse records: impossible, no weights |
| λ ∈ {0, 0.5, 1}; λ scales every adapter's output (B A x) in the pass for that class; λ = 0 is the published cache, so one extra pass per tile (λ = 0.5) beside λ = 1 | the coarsest grid that contains an interior point; cost | finer grid (0.25, 0.75): doubles the passes; only if the ceiling passes |
| thresholds: for each λ, per-class thresholds fitted on the 25 calibration tiles at that λ (never-labelled classes keep the published threshold, `fit_u` as in anchor25); a mixed arm takes class c's threshold from its λ_c | the rule every other arm uses | thresholds also chosen with hindsight: a looser ceiling, not needed |
| ceiling arm PC*: λ_c per class by coordinate ascent (two sweeps over classes, start from LoRA) on the evaluation tiles, maximising H (U25) or land-cover mIoU (L25), per dataset and draw | the hindsight bound of any per-class rule | per-tile λ: the closed adaptive-fusion row (per-tile rules failed) |
| bars: LR (λ = 1), SLR (scope), DLR (deferral, the recorded definition), G (λ = 0.5 for every class) on the same retrained weights | the special cases the new family contains, so the gap is what per-class choice adds | – |

## 2. Closed results that could predict failure

1. **Scope on LoRA is far below deferral** (LoRA card: LoveDA H 35.86 vs 50.13): giving never-labelled words the
   published weights is not enough, because the *labelled* LoRA words take their pixels. A per-class λ helps only if
   lowering λ for the stealing labelled classes costs them less than it returns.
2. **Averaging published and fine-tuned weights keeps little of the labelled gain** (WiSE-FT, DLRSD): an interior λ for
   labelled classes may lose what it is meant to keep.
3. **Extra untrained words drift after fine-tuning** (`results/spec_ft`): mixed weights may move words in ways neither
   endpoint shows.

Three closed results lean against. **What is different:** no test chose the mixing per class; the per-class choice can
lower λ only for the labelled classes that steal (UAVid `tree`, DLRSD `water`) while the others keep λ = 1. The
ceiling is the cheapest test that can close this, so it is run only as a ceiling.

## 3. Gates (hard stops)

- **G-self:** CPU self-test (λ scaling of a hook equals W + λ(α/r)BA explicitly; λ = 0 is the base output bit for bit;
  the coordinate ascent returns the grid optimum on a toy; arms LR, SLR, DLR reproduce their definitions on synthetic
  tiles).
- **G-init / G-restore / G-hook:** as in the LoRA run (published outputs exact with adapters at B = 0; every adapter
  trained).
- **G-λ0:** the λ = 0 pass equals the published cache on 5 tiles per dataset exactly.
- **G-rep:** the retrained LoRA (λ = 1) is within 1.5 land-cover mIoU of the recorded LR / LU per dataset (mean of three
  draws); outside, the run stops for a root cause (training noise between same-seed retrains reached 1.19 before).
- **G-sub / G-px:** tiles and per-pixel route as in the recorded units.
- **Budget:** stop at 20 GPU-hours; disk check ≥ 3 GB (30 adapter files, about 1.3 GB).

## 4. Predictions (mean of three draws, 95 % scene interval, draw-paired)

| id | | prediction |
|---|---|---|
| M1 | ⭐ | never-labelled unit: PC* − max(LR, SLR, DLR, G) on H ≥ +1.0 with interval > 0 on ≥ 3 of 5 |
| M2 | | all classes labelled: PC* − max(LR, G) on land-cover mIoU ≥ +1.0 with interval > 0 on ≥ 3 of 5 |
| M3 | | a deployable rule is plausible: in the never-labelled unit, the chosen λ_c of labelled classes is lower for classes with fewer labelled pixels (Spearman ρ > 0 between λ_c and labelled-pixel count, pooled over datasets and draws) |

**Branch, fixed now.** M1 fails: per-class mixing is closed for the never-labelled classes; one sentence in the
paper's repairs paragraph. M1 holds: a deployable rule (λ_c from labelled-pixel counts, fitted by cross-validation on
the 25 tiles) is pre-registered separately, with PC* as its ceiling. M2 is reported either way.

Not run, recorded: **fusion without halving the tiles** (survey gap C: fit α out of fold, retrain on all 25). Our own
record predicts little: the network added at most +0.84 on top of LoRA's halves (`LRS_FAIL_CAUSE.md`); untested
(argued).

## 5. Files

`scripts/lora_mix.py` (self-test, run, card), runner `scripts/run_lora_mix.sh` (one GPU job; waits for any compute
process), log `~/logs/lora_mix.log`, outputs `~/fable_outputs/lora_mix/`, results `results/lora_mix/`.

## Amendment A1 (12 Dec 2026, after the run stopped at G-rep on Vaihingen U25; written before any scorecard)

G-rep on the never-labelled unit (U25) compares the retrained LoRA's **labelled-class mIoU (Lab)** with the recorded
LU's, within 1.5 (mean of three draws); its land-cover is reported, not gated. Why: the stop's cause
(`results/lora_mix/GREP_VAIH_CAUSE.md`) is that never-labelled classes swing by up to 24 IoU between same-seed retrains
(Potsdam draw 0 `car` 53.6 vs 77.9; Vaihingen draw 0 `building` 40.0 vs 18.2), while labelled classes and the
all-labelled unit reproduce within about 1. A land-cover gate on U25 therefore measures training noise, not our code.
L25's gate is unchanged. No prediction, bar or arm changes; every arm is computed on the same retrained weights.

## Amendment A2 (13 Dec 2026, after all units finished; written before the scorecard was generated)

G-rep (A1) missed on DLRSD U25 by 0.33 beyond the 1.5 limit (labelled-class mIoU −1.83); the cause is training noise on
rare labelled classes of a 17-class, 25-tile unit (`results/lora_mix/GREP_DLRSD_CAUSE.md`), with no code fault indicated
(DLRSD's all-labelled unit on the same code reproduced). The scorecard is generated with the miss flagged beside DLRSD;
predictions, bars and arms are unchanged.

