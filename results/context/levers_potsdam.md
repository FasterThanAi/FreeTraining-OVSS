# Per-class scaling before the argmax

- cache: `/home/priyanshu/outputs/potsdam_ctx_full/cache`  |  tiles: **2016**  |  classes: **6**, catch-all `clutter`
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
| 1 | -0.89 | -0.81 | -0.08 |
| 2 | -0.27 | -0.31 | +0.04 |
| 3 | +0.20 | +0.24 | -0.03 |
| 4 | +0.24 | +0.27 | -0.03 |
| 5 | +0.03 | +0.22 | -0.20 |

⭐ **All three rungs below are evaluated EXACTLY, over every pixel.** The subsample is used only to search for `w`, so this gate is now a diagnostic of the search, not a condition on the result.


Largest disagreement **0.197** mIoU against a bar of 0.15. ⚠️ **The search subsample does not track the exact answer.** The results below are unaffected — they are exact — but `w` was SEARCHED on this subsample, so the fit saw a noisier objective than the one it is scored against. If the fitted scales are also unstable, raising `--subsample` is the first thing to try.

## Result

⚠️ **Rung A averages 62.03 mIoU.** That is the published baseline on these tiles — check it against the dataset's known value before reading anything below. A cache holding the wrong tiles produces a complete and plausible table.

| fold | A published τ | B per-class τ | C + scaling | **C − B** |
|---|---|---|---|---|
| 1 | 62.79 | 61.91 | 65.78 | **+3.87** |
| 2 | 62.14 | 61.87 | 66.49 | **+4.62** |
| 3 | 62.66 | 62.87 | 66.93 | **+4.06** |
| 4 | 61.16 | 61.40 | 65.22 | **+3.82** |
| 5 | 61.41 | 61.43 | 65.76 | **+4.33** |

- **B − A = -0.14 ± 0.47** — the existing method, reproduced here as a sanity check.
- **C − B = +4.14 ± 0.33** — what the argmax reordering adds, 5/5 folds positive, range +3.82 to +4.62.

## Fitted scales, per fold

| fold | road | building | grass | tree | car | clutter |
|---|---|---|---|---|---|---|
| 1 | 0.64 | 0.64 | 0.45 | 3.71 | 0.45 | 3.28 |
| 2 | 0.63 | 0.66 | 0.53 | 3.78 | 0.44 | 2.74 |
| 3 | 0.63 | 0.74 | 0.43 | 3.61 | 0.43 | 3.19 |
| 4 | 0.72 | 0.76 | 0.44 | 3.52 | 0.44 | 2.73 |
| 5 | 0.66 | 1.38 | 0.42 | 3.14 | 0.38 | 2.18 |
| **mean** | **0.66** | **0.84** | **0.45** | **3.55** | **0.43** | **2.82** |
| **sd** | 0.04 | 0.31 | 0.04 | 0.25 | 0.03 | 0.44 |

Values are renormalised to geometric mean 1, since only ratios affect an argmax. A class above 1 wins more argmaxes than before; below 1, fewer.

## Search boundary — grid 0.40 to 2.50, 11 points

| class | folds at the CEILING | folds at the FLOOR |
|---|---|---|
| `tree` | 5/5 | 0/5 |
| `car` | 0/5 | 5/5 |
| `clutter` | 4/5 | 0/5 |
| `grass` | 0/5 | 3/5 |

⚠️ **4 class(es) finished on a boundary in at least one fold**, so the search range is binding there and C − B may be an UNDERESTIMATE. A wider run at the same step would be `--w-min 0.1 --w-max 10.0 --w-steps 27`. ⚠️ Wider is NOT automatically better: on LoveDA 0.10-10 gave +0.97 ± 0.75 against 0.40-2.50's +1.16 ± 0.19, with the fitted scales spreading 145%. Check the stability line below before re-running.

Largest relative spread across the **real** classes: **36.8%** (`building`); the catch-all `clutter` spreads 15.6%. ⚠️ **The fitted scales move substantially between folds**, which is what overfitting looks like. Treat the gain as unproven regardless of its sign.

## Mean per-class Δ IoU, C over B

| class | Δ |
|---|---|
| road | **+0.78** |
| building | **+0.38** |
| grass | **+4.41** |
| tree | **+17.55** |
| car | **+1.30** |
| clutter *(catch-all)* | **+0.41** |

## Verdict

⭐ **Scaling before the argmax adds +4.14 ± 0.33 mIoU over per-class thresholds alone**, every fold positive (range +3.82 to +4.62), and mean − 2·sd = +3.47.

That is the family the completeness argument explicitly does *not* cover, so it extends the method rather than restating it. Before it is written up: (1) verify end-to-end in the segmentor, as §9c did for per-class τ — a cached-histogram result is a prediction until the pipeline reproduces it; (2) read the per-class table, since a gain carried by one class in an unweighted mean is not the same claim as a broad one.

⚠️ The fitted scales for the real classes spread up to 37% across folds while the increment holds to ±0.33. That is **non-uniqueness, not overfitting** — different scale vectors reaching equivalent optima on a coupled objective. Report the gain; do not present any single fitted vector as *the* answer.


⭐ Every rung above is evaluated **exactly, over all pixels**; the subsample drove only the search for `w`.

