# For main: vocabulary calibration (26 Sep) — paste-ready

Source files, all on `claude/sam3-eccv2026`:

- `VOCAB_CALIBRATION_RESULTS.md`, `ERROR_CEILINGS_RESULTS.md`
- `results/vocab/`
- `prereg/predict_vocabulary_calibration.md` (`07508de`, plus amendment 1 in `3fba4ea`)

Merge the branch first (it touches only `scripts/`, `prereg/`, `results/`, `configs/` and the two
results files). Then paste the three blocks below. **Nothing here edits `paper/` or `CLAUDE.md` on
this branch.**

---

## 1. `CLAUDE.md` — insert above the "SCENE-ADAPTIVE CALIBRATION IS CLOSED" block

```markdown
### ⛔⭐ FITTING THE VOCABULARY = FITTING THE SCALE. @VOCAB_CALIBRATION_RESULTS.md, 26 Sep.

Direction A: choose each class's words from a closed pool of 36 on the same labelled tiles as
the levers. The per-word cache (`cache_word_scores.py`) stores every word's score map, so any
vocabulary is the max over its channels. ✅ **The instrument is exact**: one cache reproduces three
eval.py runs (published 47.38, k1 40.90, k3 45.13) to 0.02, so on LoveDA **a word question is now
CPU work**.

⛔ **Closure fired (pre-registered, `07508de`).** 5-fold V − B **+1.00 ± 0.79, 4/5 folds**
(mean−2sd −0.58); on top of both levers VC − C **+0.25**. Peeking ceiling only **+2.26**: the
hand-tuned LoveDA vocabulary left little. ⚠️ Under the same stride-4 / 10k-px setup, lever 2 fails
its gate too (+1.25 ± 0.70 vs the recorded +1.16 ± 0.19). The words are not weaker than the
scale; the protocol is noisier.

⭐ **The words are real, not arity.** V beats the matched-arity control R+ in 4/5 folds, and R+
caught pure-noise words 0/5 in the synthetic test. The choices are stable: `barren`→`barren, soil`
5/5; `agricultural`→`farmland` 5/5; `road`→`highway` 4/5; and ⭐ **`background` drops its own name
5/5** (median presence 0.022; the model cannot see the word).

⭐⭐ **VERIFIED END TO END (P2, 200 cal / 1469 held out): words 49.02, scale 49.03, both 49.05.**
Every rung is within 0.05 of prediction; this is the ninth verified chain. **Fourth substitution
in the project** (TTA, UAVid's word, DLRSD `court`). ⛔ DLRSD's add-up remains the
counter-example. ⭐ **Deploy the scale, not the words**: same mIoU, better aAcc (63.69 vs 63.60),
and free, where the fitted vocabulary costs +28% inference time (16 prompts against 11).

### ⭐ WHAT IS LEFT AFTER BOTH LEVERS, priced. @ERROR_CEILINGS_RESULTS.md, 26 Sep.

At rung C, **wrong-class error dominates everywhere except LoveDA**:

- Potsdam 12.8% wrong-class vs 4.2% discarded;
- Vaihingen 12.2% vs 3.2%;
- DLRSD 23.6% vs 10.6%;
- LoveDA 11.3% vs 22.6%.

⭐ **Potsdam and Vaihingen: ONE pair.** Fixing `grass↔tree` alone is worth **+7.96 / +6.59**
(peeking), about half their wrong-class headroom.

⛔ **DLRSD is diffuse.** All wrong-class error is worth +40.08, but its worst pair only +1.08, so
no pairwise method reaches it.

⛔⭐ **A pairwise rule on SAM 3's scores is closed.** On `grass/tree`, lever 2's fitted ratio is
within **0.006** of the best possible ratio rule, and the scores separate the pair at AUC only
**0.83**. Any further gain on that pair needs **new evidence** (a second feature source), not a
new decision rule.
```

---

## 2. `paper/numbers.tex` — append

```latex
% ---- VOCAB_CALIBRATION_RESULTS.md: a FITTED vocabulary (26 Sep) ----------
\newcommand{\vcalPool}{36}             % candidate words, closed before any run
\newcommand{\vcalCV}{+1.00}            % 5-fold V - B, full mIoU
\newcommand{\vcalCVsd}{0.79}           % ...sd; 4/5 folds, fails the gate at -0.58
\newcommand{\vcalCVreal}{+1.53}        % 5-fold V - B, catch-all-excluded (= C - B's +1.53)
\newcommand{\vcalOnTop}{+0.25}         % 5-fold VC - C
\newcommand{\vcalCeil}{+2.26}          % peeking ceiling O - B
\newcommand{\vcalEvalV}{49.02}         % eval.py, 1469 held-out: fitted words + tau
\newcommand{\vcalEvalC}{49.03}         % eval.py: published words + tau + scale
\newcommand{\vcalEvalVC}{49.05}        % eval.py: both
\newcommand{\vcalSlow}{28\%}           % inference cost of the fitted vocabulary (16 vs 11 prompts)
% ---- ERROR_CEILINGS_RESULTS.md: what is left after both levers --------------
\newcommand{\ceilPairPots}{+7.96}      % Potsdam, fix grass<->tree only (peeking)
\newcommand{\ceilPairVaih}{+6.59}      % Vaihingen, same pair
\newcommand{\ceilDlrConf}{+40.08}      % DLRSD, fix ALL wrong-class pixels
\newcommand{\ceilDlrPair}{+1.08}       % DLRSD, fix its worst pair only
\newcommand{\pairAUC}{0.83}            % SAM 3 score-ratio AUC, grass vs tree
\newcommand{\pairGap}{0.006}           % lever 2 vs the best possible ratio rule
```

---

## 3. `paper/main.tex`, `sec:vocab` — insert before `\paragraph{What we take from this.}`

```latex
\paragraph{\best{A vocabulary fitted on the calibration tiles reaches the scale, and
stops there.}} The obvious response to an unreported lever worth several points is to
fit it, on the same labelled tiles as the thresholds. We cached a score map for each
of \vcalPool{} candidate words on every LoveDA tile, closed the pool before any run,
and chose each class's word set by exhaustive search with the thresholds refitted in
every trial. A class prompted with a word set is the maximum over its words' channels
--- the segmentor's own synonym rule --- so one cache reproduces three independently
evaluated vocabularies to within 0.02 mIoU. Across five folds the fitted vocabulary
gains \vcalCV{}~$\pm$~\vcalCVsd{} over the published one, which fails our gate, and
\vcalOnTop{} on top of both levers. It is not an artefact of prompt count: it beats a
control that makes the same number of word changes at random in four folds of five,
and it drops the word \texttt{background} itself in every fold. Verified end to end,
\best{the fitted words reach \vcalEvalV{}, the class scale \vcalEvalC{}, and both
together \vcalEvalVC{}}: the two repair the same errors. The scale is free at
inference; the fitted vocabulary costs \vcalSlow{} more.
```

In the following paragraph, replace

> We do not offer a method for choosing prompts --- our three arms give a gain, a loss
> and a mixed result under one rule, which is the point.

with

> Fitting the prompts on labelled tiles does not beat fitting the scale, and on LoveDA it
> substitutes for it; hand-chosen prompts give a gain, a loss and a mixed result under one
> rule. We therefore offer no method for choosing them.

**Limitations, one sentence (optional, `sec:limits`):**

```latex
After both levers the dominant remaining error is a wrong class rather than a
discard on four of five datasets; on Potsdam and Vaihingen a single pair
(\texttt{grass}/\texttt{tree}) carries \ceilPairPots{} and \ceilPairVaih{} of
peeking headroom, and SAM 3's own scores separate that pair at an AUC of only
\pairAUC{}, so reaching it needs evidence the model does not provide.
```
