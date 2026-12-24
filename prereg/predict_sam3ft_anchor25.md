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

## Amendment A1 (3 Dec 2026, before any code for this unit has run on a GPU and before any 25-tile never-labelled score exists)

Written with the script (`scripts/sam3ft_anchor25.py`), after `results/spec_ft/FAIL_CAUSE.md` and before the launch.

1. **G-rep is replaced. This is a gate-design fault, found in the records before running.**
   - The gate said FT_U25's labelled land-cover must lie within 3.0 of the recorded FT(25), and that a larger gap means
     the unit is wired wrong. The recorded 200-tile units refute that premise. Labelled mIoU, never-labelled unit minus
     all-labelled FT(200), mean of three draws, from the recorded `F_*_U.npz` and `F_*_n200.npz`:

     | LoveDA | Potsdam | Vaihingen | UAVid | DLRSD |
     |---|---|---|---|---|
     | +0.48 | −1.46 | −3.76 | −2.41 | −15.04 |

   - Ignoring a third of the classes changes the labelled classes for real, so the old gate would stop on an effect,
     not on a wiring fault.
   - It is replaced by two checks:
     - **G-unit (CPU, every draw):** the unit's tiles (in order), seed, steps, learning rate and trained blocks equal
       the recorded FT(25)'s metadata. The EV300 tiles equal FT(25)'s and Stage B's. `filecheck` passes on 15 of 15
       draws.
     - **G-rep′ (GPU, draw 0 of each dataset, ≈ 1.25 GPU-hours):** this script's training and scoring path, with the
       ignore set empty, reproduces the recorded FT(25) land-cover within 1.0 (the specification run's tolerance).
   - FT_U25 − FT(25) on labelled classes stays descriptive, as §4 already says.
2. **P is the published weights, with tau set by the unit's rule on the unit's 25 tiles.**
   - The rule: labelled tau refitted with never-labelled rows zeroed; never-labelled tau published.
   - This is how P_U is defined at 200 tiles (`sam3ft_scope.fit_u`), and it is the same rule every trained arm uses.
   - PA (published tau) is reported, and G-zero checks it exactly against the recorded P_A.
3. **O (G-room) is the bound computed on FT_U25.** True never-labelled pixels are decided as P, and every other pixel as
   scope on FT_U25. This is phase 0's O.
4. **Q2's max(N_U25, B) is picked per dataset by mean H over the three draws.** The interval is SA minus that arm.
   - B is computed on FT_U25 with phase 0's rules: E with FC-CLIP's defaults; deferral; CSf with γ label-free.
5. **Unchanged from phase 1:**
   - kept(SA) counts as not kept when FT's labelled gain over P is ≤ 0.
   - G-teacher recomputes the teacher on 5 tiles, limit 0.02.
6. **The specification run scored F5 ⛔** (definitions cost never-labelled classes −10.07 after fine-tuning). By the §1
   branch, no definition vocabulary is added. The run uses the published words.
7. **G-cpu as run:**
   - `sam3ft_anchor25.py selftest` passes, covering:
     - with the ignore set empty, the U25 call equals `train_ft` of the n25 unit bit for bit;
     - with the anchor off, A's loop equals FT_U25;
     - with a zero teacher, A equals N;
     - the scorecard logic on fake units.
   - `sam3ft_anchor25_mutate.py`: 10 injected bugs, 10 caught. A first version had a mutation ("N with an empty ignore
     set") that turned out to be equivalent: skipped words plus non-ignored pixels already make them negatives, bit for
     bit. It was replaced. It also showed that the Q4 test world did not test SA − P alone, so that test was added.
8. **Budget:** ≈ 13-17 GPU-hours with G-rep′. The stop with ASK_USER at 20 h is unchanged.
   - Order: G-rep′ on five datasets, then FT_U25 on five, then G-room, then N, then A.

## Amendment A2 (3 Dec 2026, after the G-rep′ stop on DLRSD, before any FT_U25, N or A score exists)

Cause: `results/sam3ft/ANCHOR25_GREP_CAUSE.md`.

1. **What stopped.** G-rep′ on DLRSD: 42.16 against the recorded 43.19 (−1.03, limit 1.0). The other four passed (−0.32, +0.09, −0.46, −0.05).
2. **Root cause: training noise above the gate's tolerance (a gate-design fault), not our code.**
   - The recorded weights through this script's unchanged scoring path give 43.20 (+0.01; reading fixed in advance: within 0.30 means the scoring path is right).
   - A second same-seed retrain with the unchanged script gives 43.35. Two runs of the same code and seed differ by 1.19, and the record lies between them. GPU training is not deterministic.
   - The tolerance 1.0 was below DLRSD's measured same-seed spread. That spread was already in the records before launch (`sam3ft_pixels`, n = 5: up to 1.22), and A1 did not use it.
3. **G-rep′ on DLRSD is decided by the W-probe.** The recorded FT(25) weights through this script's scoring path, within 0.30 (passed, +0.01). The training call's equality to `train_ft` is already checked bit for bit on the CPU and by G-unit.
   - Its output file (`diag_w/R_dlrsd_d0.npz`, land 43.20) is copied to `R_dlrsd_d0.npz`, so the runner's step 2 passes over DLRSD.
   - The passing retrain (43.35) is not used for the gate: picking a rerun because it passed is not a test.
   - G-rep′ on the other four datasets stands as run.
4. **Noise statement for the reading (descriptive; no prediction, bar or gate changes).** Training noise is not inside the scene-bootstrap intervals. A single same-seed run on DLRSD at 25 tiles moves land-cover by up to 1.19. Differences between arms on DLRSD smaller than that are reported as within training noise, next to the generated verdicts.
5. **Budget.** The stopped launch and the diagnostic used ≈ 1.9 GPU-hours. The re-launch's budget stop is set to 18 h, so the total stays ≤ 20 h.
6. **Re-launch.** The same runner and script (`73ffab5` code, unchanged). The four saved G-rep′ files are kept ("done before"), the self-tests and smoke run again, then FT_U25, G-room, N and A as in A1.

## Amendment A3 (3 Dec 2026, after the G-grad stop on DLRSD draw 1 of FT_U25, before G-room, N or A)

Cause: `results/sam3ft/ANCHOR25_GGRAD_CAUSE.md`.

1. **What stopped.** FT_U25 on DLRSD draw 1 stopped at G-grad before its first optimiser step: no gradient reached any trained block. 13 of 15 FT_U25 units were done (DLRSD draw 0 included).
2. **Root cause: a fault in our gate logic (`sam3_finetune.train_ft`), not in training.**
   - DLRSD ignores 6 of 17 classes. On draws 1 and 2, 2 of the 25 tiles have no labelled pixel left, and the first tile of the training order is one of them (CPU count over all 15 draws: no other dataset has such a tile; DLRSD draw 0 has 1, not first).
   - FT_U25 defines a step on such a tile as having no loss (a no-op), as at 200 tiles. G-grad checked only step 0, so it assumed step 0 has a labelled pixel.
   - N and A are not affected: never-labelled pixels are negatives (N) or anchored (A), so every tile has a loss.
3. **Fix.** G-grad checks the first step that has a labelled pixel. If no step has one, the run stops at the end of training. The number of empty steps is recorded (`empty_steps`). Training arithmetic is unchanged.
   - Old vs new `train_ft` on the toy SAM: bit for bit equal weights for ignore sets {}, {2}, {1, 3} and 4 or 9 steps.
   - New self-tests: an empty first tile is a no-op step that leaves the weights unchanged; a run with no labelled pixel in any step stops at G-grad.
   - All self-tests pass; the injected-bug check still catches 10 of 10.
4. **Kept units.** The 13 finished FT_U25 units had a labelled first step, so the old and new code run the same path. They are kept, along with the G-rep′ files.
5. **Budget.** ≈ 4.8 GPU-hours used so far (two launches, one diagnostic). The re-launch stops at 15 h, so the total stays ≤ 20 h.
