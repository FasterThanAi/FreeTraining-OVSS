# Pre-registration: keeping never-labelled classes at 25 labelled tiles (anchor + scope, phase 2)

**Written 2 Dec 2026, before any code for this unit exists and before any 25-tile never-labelled score exists.** The
commit hash is the timestamp. User's request 2 Dec ("yes", to writing this pre-registration; launch after the
specification run `prereg/predict_spec_ft.md` has finished and with the user's go-ahead). Script and runner are owed:
they extend `scripts/sam3ft_anchor.py` / `sam3ft_neg.py` with one new unit and are written only after the
specification run releases the GPU and its imports (`sam3_finetune.py` is imported by the running job).

## 1. Why, and why this is run although its own branch did not license it

`prereg/predict_sam3ft_anchor.md` said: "25 tiles (headline budget): phase 2, only if A1 and A2 pass". A1 passed, **A2
failed** (SA − N on H: LoveDA −1.40, Vaihingen −0.20; UAVid +11.40, DLRSD +10.09), so that branch does not license
this run. It is re-opened here under its own pre-registration, for these named reasons:
1. **What A2 measured is not what the paper needs.** A2 asked whether SA beats the free negatives N. The paper's
   question is whether one fixed recipe is safe: on the 200-tile unit SA is above both plain fine-tuning (FT) and the
   published model (P) on H on 5 of 5 (SA − FT: +8.31 / +1.59 / +13.66 / +9.92 / +8.36; SA − P: +5.18 / +12.96 /
   +7.17 / +11.14 / +6.85; `results/sam3ft/sam3ft_anchor.json`, descriptive, not a pre-registered prediction there),
   while N is below FT on UAVid (−1.48) and DLRSD (−1.73).
2. **Every anchor measurement is at 200 tiles; the paper's headline budget is 25** (FT(25) is the best measured use
   of 25 tiles, F1/F3; `results/sam3ft/SCORECARD.md`). Whether 25 tiles damage never-labelled classes at all is
   unmeasured for FT (part V measured the fused student at 25, `results/unseen25/SCORECARD.md`: UAVid −8.21).
3. A2's cause is known and is not a code fault (`results/sam3ft/ANCHOR_A2_CAUSE.md`): scope costs LoveDA.

U = never-labelled mIoU, Lab = labelled land-cover mIoU, H = their harmonic mean (as in the 200-tile scorecards).

| choice | why | alternative not taken, and its status |
|---|---|---|
| unit U25: the recorded FT(25) tiles of each draw (`sb.cal_subset(S, 25)`, Stage B's `n25` order and seed `sb_seed(d, 'n25')`), 250 steps, the same fixed third of the real classes never labelled (`sb.unseen_classes`) | FT_U25 then differs from the recorded FT(25) only in the ignored classes | a new tile draw: mixes tile choice into the comparison (rejected) |
| arms trained: FT_U25 (never-labelled pixels ignored), N_U25 (negatives), A_U25 (anchor); each scored as X and SX (scope) | SA is the recipe; N and FT are the training-side bars; A unscoped is reported (it was best on LoveDA and Potsdam at 200) | Ev (anchor everywhere): A5 ✅ at 200 on 4 of 4 already; ~4 GPU-hours more (argued, not run); deferral DX: descriptive only |
| method fixed in advance = SA, on every dataset | no label-free rule picks A vs SA per dataset; choosing after the run would be peeking | per-dataset A-or-SA: needs its own rule and pre-registration (`ANCHOR_A2_CAUSE.md`) |
| B = the 200-tile record's best label-free arm per dataset (LoveDA CSf, Potsdam D, Vaihingen CSf, UAVid E, DLRSD E), applied to FT_U25's scores with the 200-tile record's settings | fixed from the record; no re-choice | re-choosing B at 25 with hindsight: makes B stronger but peeks (rejected) |
| anchor target, weight 1, teacher = published model once per unit, scope = published rows for never-labelled words | unchanged from phase 1 | any change: would mix a second variable into "25 vs 200" (rejected) |
| three draws, EV300 tiles (UAVid 70 frames), 95% scene bootstrap draw-paired | as every equal-label scorecard | – |
| vocabulary: published words (P) | the specification run's never-labelled unit (F5) answers whether definitions help there; if F5 ✅, an amendment may add the definition vocabulary to SA, written before this runs | adding it now: would pre-judge F5 |

## 2. Closed results that could predict failure

1. **A2 ⛔ (200 tiles):** SA does not beat N on LoveDA and Vaihingen. This predicts Q2 fails on those two. Named
   difference: Q2 here is against max(N, B) only on the datasets where FT loses, and the primary claim (Q1, Q4) is
   safety against FT and P, which A2 did not test.
2. **Part V (25 tiles, fused student):** a fixed keep rule lost UAVid's labelled classes (−12.26). Named difference:
   that was the student's argmax over all words with no anchor; here the labelled words are trained towards the
   published score on never-labelled pixels.
3. **Possible null room:** with 25 tiles and 250 steps FT may barely move never-labelled classes, so there may be
   nothing to protect. This is checked first (G-room) and stops the run cheaply.

## 3. Gates

| gate | check |
|---|---|
| G-cpu | self-test: with the ignore set empty, the U25 unit's training call equals `train_ft` for the recorded n25 unit bit for bit; with anchor off, A equals FT_U25; with a zero teacher, A equals N (as phase 1); mutation check with ≥ 5 injected bugs |
| G-rep | FT_U25's labelled-class land-cover is within 3.0 of the recorded FT(25) on the same classes per dataset (they differ only by the ignored classes; a larger gap means the unit is wired wrong) |
| G-zero | P on EV300 equals the recorded P_A exactly (confusions) on 5 of 5 |
| G-restore | published weights restored bit for bit after each arm; teacher within 0.02 of a live published pass on 5 tiles (bf16) |
| **G-room (hard stop, ceiling first)** | after FT_U25 on all five datasets (before N and A): FT_U25 − P on U < −0.5 on ≥ 2 datasets ("losing"), AND the peeking bound O (true never-labelled pixels decided as P, `sam3ft_scope`'s O) − FT_U25 on H ≥ +2.0 on ≥ 2 of the losing ones. Otherwise the run stops: at 25 tiles there is nothing worth protecting, and that is the result |
| G-loss | each training loss falls |

## 4. Predictions (fixed now)

L = the datasets where FT_U25 − P on U < −0.5 (fixed by G-room, before N and A are trained). |L| ≥ 2 by G-room.

| id | prediction | bar |
|---|---|---|
| Q1 ⭐ | anchor + scope repairs the damage: SA − FT_U25 on H | ≥ +1.0 with interval above 0 on ≥ ⌈¾·|L|⌉ of L |
| Q2 ⭐ | and beats the known remedies: SA − max(N_U25, B) on H | > 0 with interval above 0 on ≥ ⌈¾·|L|⌉ of L |
| Q3 | it keeps the labelled gain: kept(SA) = (Lab_SA − Lab_P) / (Lab_FT − Lab_P) | ≥ 0.9 on ≥ 4 of 5 |
| Q4 | it never hurts: SA − FT_U25 on H ≥ −0.5 and SA − P on H ≥ 0 | on 5 of 5 |
| Q5 | 25 behaves like 200: sign of SA − N on H equals the 200-tile record's sign | on ≥ 4 of 5 |

Descriptive: unscoped A; DX; per-class tables; never-labelled pixel flow (kept / to labelled / discarded); s/step,
s/tile, peak memory; the share of FT(25)'s labelled gain that the ignored classes cost (FT_U25 vs FT(25)).

## 5. Branches (fixed now)

- **G-room stops:** the paper states that at 25 tiles fine-tuning does not damage never-labelled classes enough to
  need a remedy (with the numbers), and the anchor stays a 200-tile result.
- **Q1 ✅ Q4 ✅:** "fine-tune on the labelled words, anchor the rest, scope at inference" is the paper's recipe at 25
  tiles, with Q2's outcome stated either way; a method sentence still names ZiRa / DitHub / MiB / TEST as the parts
  it combines and claims only "anchor restricted to never-labelled pixels + scope, measured at 25 and 200 tiles".
- **Q1 ✅ Q4 ⛔:** reported per dataset; no general recipe.
- **Q1 ⛔:** the anchor does not carry to 25 tiles; both budgets reported.

## 6. Budget and run

From the 200-tile records (phase 0: 29-57 min per draw; phase 1 ≈ 8-9 GPU-hours per arm for five datasets × three
draws, dominated at 1000 steps by training) and 250 steps here: ≈ 15-25 min per dataset-draw-arm including EV300
scoring, three arms → **≈ 12-16 GPU-hours; stop with ASK_USER at 20 h.** FT_U25 runs first on all five datasets
(≈ 4-5 h), then G-room, then N, then A. Weights not kept. Launch only after the specification run has finished, with
the user's go-ahead. Results `results/sam3ft/SCORECARD_anchor25.md`, log `~/logs/sam3ft_anchor25.log`, outputs
`~/fable_outputs/sam3ft_anchor25/`.
