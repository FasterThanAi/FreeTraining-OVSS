# The lever-2 "opportunity" rule — ⛔ does not extend past the two points it was read off

**25 Sep 2026.** `scripts/opportunity_rule.py`, pre-registered in
`prereg/predict_opportunity_rule.md` (`2ba00a9`) **before the script existed**. CPU only, from the
explainer exports (`results/explainer/*.npz`), whose SELF-CHECKs reproduced every recorded
deployment. Predictor on the calibration tiles; outcome (lever-2 gain C − B) on the disjoint
evaluation tiles.

## The question

`VAIHINGEN_RESULTS.md` §11 read a candidate rule off Potsdam and Vaihingen: lever 2 pays in
proportion to *how much of the starved class one competitor holds × how often that competitor is
wrong*. Two points, and the starved class picked by hand. Does it order lever 2 on six cells, with
every choice fixed in advance?

## The result

| cell | outcome C−B | starved class (P, R, gap) | top competitor | share % | its error % | **O** | O_sum | O_W |
|---|---|---|---|---|---|---|---|---|
| LoveDA | +1.36 | `water` (89.0, 48.1, +40.9) | `background` | 20.7 | 76.8 | **15.88** | 20.18 | 8.99 |
| Potsdam | +4.89 | `tree` (95.2, 38.0, +57.2) | `grass` | 48.5 | 32.5 | **15.76** | 17.35 | 3.52 |
| DLRSD | +5.36 | `ship` (89.0, 27.0, +62.0) | `tanks` | 31.1 | 55.3 | **17.19** | 27.46 | 16.18 |
| UAVid | +5.64 | `human` (68.5, 22.0, +46.4) | `road` | 10.2 | 18.1 | **1.85** | 4.59 | 7.39 |
| UAVid-lowveg | +2.03 | `human` (68.4, 22.0, +46.4) | `road` | 10.2 | 18.1 | **1.85** | 3.02 | 2.65 |
| Vaihingen | +0.28 | `grass` (85.5, 56.0, +29.5) | `tree` | 19.7 | 18.7 | **3.68** | 4.60 | 1.63 |

| statistic | Spearman ρ with the outcome | exact p (720 orderings) | its ordering |
|---|---|---|---|
| **O** (primary, top-1) | ⛔ **−0.143** | 0.803 | DLRSD > LoveDA > Potsdam > Vaihingen > UAVid-lowveg > UAVid |
| O_sum (summed) | ⛔ +0.029 | 1.000 | DLRSD > LoveDA > Potsdam > Vaihingen > UAVid > UAVid-lowveg |
| O_W (class-free) | ⛔ +0.543 | 0.297 | DLRSD > LoveDA > UAVid > Potsdam > UAVid-lowveg > Vaihingen |
| *the outcome* | | | *UAVid > DLRSD > Potsdam > UAVid-lowveg > LoveDA > Vaihingen* |

✅ **The two source points reproduce under the mechanical definitions**: Potsdam **15.76** (hand
value 16.9 — share 48.5% vs 47.4%, error 32.5% vs 35.6%, the small difference being that
threshold-discarded pixels are excluded here, as the prereg fixed) and Vaihingen **3.68** (hand
3.7). So the failure below is not a definitional drift.

## Predictions, scored

| | prediction | measured | |
|---|---|---|---|
| **O1** | primary ranks the cells, ρ ≥ 0.80 | **−0.143** | ⛔ **FAILS** |
| **O2** | O1 fails, and on UAVid (P−R picks `human`) | UAVid starved = `human`; primary rank **6/6** against outcome rank **1/6** | ✅ holds |
| **O3** | class-free W ranks the cells, ρ ≥ 0.80 | **+0.543** | ⛔ **FAILS** |
| **O4** ⭐ | LoveDA in the bottom half under every variant | **rank 2/6 under all three** | ⛔ **FAILS** |
| **O5** | UAVid-lowveg below UAVid under W | 2.65 < 7.39 | ✅ holds |

⛔ **The closure branch fires: O1 and O3 both fail. The opportunity rule is not a result.** It is
recorded as a two-point observation that did not extend, and per the pre-registration **no third
variant is tried**.

## Why it fails — read off the table, not fitted

⭐ **LoveDA is the first case it had to survive, and it fails there exactly as warned.** LoveDA's
starved class is `water`, and its largest competitor is the **catch-all** `background`, holding
20.7% of `water` at 76.8% error — a large "opportunity" (15.88, level with Potsdam's 15.76). Yet
lever 2 gains only +1.36 on LoveDA against Potsdam's +4.89. A competitor being *wrong* is not the
same as a scale being able to *take the pixel back*: the scale must also not hand the competitor's
own correct pixels away, and against a catch-all that owns 36% of the scene that trade is poor.
⚠️ That is a description of one row, not a new rule.

⭐ **UAVid fails the way O2 said it would.** The largest precision−recall gap is `human` (0.19% of
pixels), whose competitors hold little; UAVid's lever-2 gain is 96% `tree`/`vegetation`. A rule
keyed on one class cannot see a gain carried by a different pair. The class-free variant (W) does
see more of it (UAVid rises to 3rd) but still ranks LoveDA 2nd.

## What survives

- ✅ The two-dataset contrast in `VAIHINGEN_RESULTS §11` stands **as a description of Potsdam and
  Vaihingen** — same prompts, the green classes swap, and the donor's precision differs. It does
  not generalise to a cross-dataset predictor.
- ✅ O5: the class-free statistic does register the one-word UAVid fix (7.39 → 2.65), in the right
  direction.
- ⛔ **"Why does lever 2 vary twentyfold?" stays open.** Fourth post-hoc cross-dataset reading in
  this project to fail its first extension, after the argmax-lost mechanism, the substitution
  reading and the linear classifier-error rule. The pre-registration is why this one was caught
  before it reached the paper.

⚠️ Scope: six SAM 3 cells, one backbone. ConInfer-LoveDA and ConInfer-Potsdam are **not** included
(their histograms are not in the exports), as the pre-registration stated in advance.
