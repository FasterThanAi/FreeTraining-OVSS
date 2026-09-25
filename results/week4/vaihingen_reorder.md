# Per-class scaling before the argmax

- cache: `/home/priyanshu/outputs/vaihingen_full/cache`  |  tiles: **398**  |  classes: **6**, catch-all `clutter`
- published τ: **0.1**  |  5-fold  |  objective **`real`**  |  subsample **40000** px/tile

Rule: `pred = argmax_c (w_c · s_c)`, then keep `pred` if `s_pred ≥ τ_pred`. The threshold reads the **raw** score, so `w` is confined to the argmax — a scale applied afterwards is monotone and would merely reparameterise τ.

| rung | thresholds | scale | what it is |
|---|---|---|---|
| **A** | published 0.1 | 1 | the baseline |
| **B** | fitted | 1 | **our current method** |
| **C** | fitted | fitted | this experiment |

⭐ **The result is C − B.** C − A proves nothing: B already delivers that.

## Gate: does the pixel subsample reproduce the exact answer?

Rung B computed two ways — exactly over every pixel from per-tile histograms, and from the subsample the `w` search uses. The `w` result is only readable if these agree.

| fold | B−A exact | B−A subsample | difference |
|---|---|---|---|
| 1 | +2.82 | +2.79 | +0.03 |
| 2 | +1.90 | +1.93 | -0.03 |
| 3 | +2.00 | +2.06 | -0.06 |
| 4 | +2.76 | +2.71 | +0.05 |
| 5 | +0.63 | +0.63 | -0.01 |

⭐ **All three rungs below are evaluated EXACTLY, over every pixel.** The subsample is used only to search for `w`, so this gate is now a diagnostic of the search, not a condition on the result.


Largest disagreement **0.058** mIoU against a bar of 0.15. ✅ The search subsample tracks the exact answer.

## Result

⚠️ **Rung A averages 60.78 mIoU.** That is the published baseline on these tiles — check it against the dataset's known value before reading anything below. A cache holding the wrong tiles produces a complete and plausible table.

| fold | A published τ | B per-class τ | C + scaling | **C − B** |
|---|---|---|---|---|
| 1 | 56.89 | 59.72 | 60.47 | **+0.75** |
| 2 | 60.68 | 62.57 | 63.13 | **+0.56** |
| 3 | 63.38 | 65.38 | 65.36 | **-0.02** |
| 4 | 62.44 | 65.20 | 65.79 | **+0.59** |
| 5 | 60.49 | 61.12 | 62.25 | **+1.13** |

- **B − A = +2.02 ± 0.89** — the existing method, reproduced here as a sanity check.
- **C − B = +0.60 ± 0.42** — what the argmax reordering adds, 4/5 folds positive, range -0.02 to +1.13.

## Fitted scales, per fold

| fold | road | building | grass | tree | car | clutter |
|---|---|---|---|---|---|---|
| 1 | 0.58 | 0.70 | 1.86 | 1.29 | 0.40 | 2.53 |
| 2 | 0.97 | 0.98 | 1.40 | 0.95 | 0.33 | 2.42 |
| 3 | 0.77 | 1.10 | 1.41 | 0.92 | 0.37 | 2.49 |
| 4 | 0.77 | 0.92 | 1.18 | 1.33 | 0.37 | 2.45 |
| 5 | 0.96 | 1.08 | 1.38 | 0.98 | 0.30 | 2.39 |
| **mean** | **0.81** | **0.96** | **1.44** | **1.10** | **0.35** | **2.45** |
| **sd** | 0.16 | 0.16 | 0.25 | 0.20 | 0.04 | 0.06 |

Values are renormalised to geometric mean 1, since only ratios affect an argmax. A class above 1 wins more argmaxes than before; below 1, fewer.

## Search boundary — grid 0.40 to 2.50, 11 points

| class | folds at the CEILING | folds at the FLOOR |
|---|---|---|
| `car` | 0/5 | 5/5 |
| `clutter` | 5/5 | 0/5 |

⚠️ **2 class(es) finished on a boundary in at least one fold**, so the search range is binding there and C − B may be an UNDERESTIMATE. A wider run at the same step would be `--w-min 0.1 --w-max 10.0 --w-steps 27`. ⚠️ Wider is NOT automatically better: on LoveDA 0.10-10 gave +0.97 ± 0.75 against 0.40-2.50's +1.16 ± 0.19, with the fitted scales spreading 145%. Check the stability line below before re-running.

Largest relative spread across the **real** classes: **19.7%** (`road`); the catch-all `clutter` spreads 2.2%. ⚠️ **The fitted scales move substantially between folds**, which is what overfitting looks like. Treat the gain as unproven regardless of its sign.

## Mean per-class Δ IoU, C over B

| class | Δ |
|---|---|
| road | **+0.33** |
| building | **+0.07** |
| grass | **+1.28** |
| tree | **-0.84** |
| car | **+0.74** |
| clutter *(catch-all)* | **+2.04** |

## Verdict

⛔ **Not readable: the fitted scales move 20% between folds.** The measured increment is +0.60 ± 0.42, and its sign is not evidence either way while the parameters are this unstable — each fold is fitting a different rule.

Two causes to separate, in order. **(1) A partial or mixed cache** produces exactly this signature — compare rung A above against the dataset's published baseline first. **(2) A search subsample too thin to fit against**: `w` is searched on the subsample even though it is scored exactly, so a failed gate above and unstable scales here are the same problem, and `--subsample` is the lever.


⭐ Every rung above is evaluated **exactly, over all pixels**; the subsample drove only the search for `w`.

