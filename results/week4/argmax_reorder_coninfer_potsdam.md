# Per-class scaling before the argmax

- cache: `/home/priyanshu/outputs/coninfer_potsdam_full/cache`  |  tiles: **2016**  |  classes: **6**, catch-all `clutter`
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
| 1 | +2.14 | +2.13 | +0.01 |
| 2 | +1.76 | +1.74 | +0.01 |
| 3 | +1.90 | +1.88 | +0.02 |
| 4 | +2.15 | +2.14 | +0.01 |
| 5 | +2.02 | +2.01 | +0.01 |

⭐ **All three rungs below are evaluated EXACTLY, over every pixel.** The subsample is used only to search for `w`, so this gate is now a diagnostic of the search, not a condition on the result.


Largest disagreement **0.016** mIoU against a bar of 0.15. ✅ The search subsample tracks the exact answer.

## Result

⚠️ **Rung A averages 47.31 mIoU.** That is the published baseline on these tiles — check it against the dataset's known value before reading anything below. A cache holding the wrong tiles produces a complete and plausible table.

| fold | A published τ | B per-class τ | C + scaling | **C − B** |
|---|---|---|---|---|
| 1 | 47.30 | 49.44 | 51.21 | **+1.77** |
| 2 | 48.72 | 50.47 | 52.16 | **+1.68** |
| 3 | 47.00 | 48.90 | 50.51 | **+1.61** |
| 4 | 47.68 | 49.83 | 51.72 | **+1.89** |
| 5 | 45.86 | 47.88 | 49.76 | **+1.88** |

- **B − A = +1.99 ± 0.17** — the existing method, reproduced here as a sanity check.
- **C − B = +1.77 ± 0.12** — what the argmax reordering adds, 5/5 folds positive, range +1.61 to +1.89.

## Fitted scales, per fold

| fold | impervious_surface | building | low_vegetation | tree | car | clutter |
|---|---|---|---|---|---|---|
| 1 | 0.71 | 4.20 | 0.43 | 4.20 | 0.43 | 0.43 |
| 2 | 0.73 | 4.14 | 0.43 | 4.14 | 0.43 | 0.43 |
| 3 | 0.73 | 4.14 | 0.43 | 4.14 | 0.43 | 0.43 |
| 4 | 0.73 | 4.14 | 0.43 | 4.14 | 0.43 | 0.43 |
| 5 | 0.75 | 4.08 | 0.43 | 4.08 | 0.43 | 0.43 |
| **mean** | **0.73** | **4.14** | **0.43** | **4.14** | **0.43** | **0.43** |
| **sd** | 0.01 | 0.04 | 0.00 | 0.04 | 0.00 | 0.00 |

Values are renormalised to geometric mean 1, since only ratios affect an argmax. A class above 1 wins more argmaxes than before; below 1, fewer.

## Search boundary — grid 0.40 to 2.50, 11 points

| class | folds at the CEILING | folds at the FLOOR |
|---|---|---|
| `building` | 5/5 | 0/5 |
| `low_vegetation` | 0/5 | 5/5 |
| `tree` | 5/5 | 0/5 |
| `car` | 0/5 | 5/5 |
| `clutter` | 0/5 | 5/5 |

⚠️ **5 class(es) finished on a boundary in at least one fold**, so the search range is binding there and C − B may be an UNDERESTIMATE. A wider run at the same step would be `--w-min 0.1 --w-max 10.0 --w-steps 27`. ⚠️ Wider is NOT automatically better: on LoveDA 0.10-10 gave +0.97 ± 0.75 against 0.40-2.50's +1.16 ± 0.19, with the fitted scales spreading 145%. Check the stability line below before re-running.

Largest relative spread across the **real** classes: **1.7%** (`impervious_surface`); the catch-all `clutter` spreads 0.2%. ⭐ **The fitted scales are stable**, so any scatter in the gains is evaluation noise from small folds rather than an unstable fit — which points at a larger cache, not at abandoning the rule.

## Mean per-class Δ IoU, C over B

| class | Δ |
|---|---|
| impervious_surface | **+0.58** |
| building | **+4.83** |
| low_vegetation | **-0.01** |
| tree | **+3.88** |
| car | **+0.00** |
| clutter *(catch-all)* | **+1.30** |

## Verdict

⭐ **Scaling before the argmax adds +1.77 ± 0.12 mIoU over per-class thresholds alone**, every fold positive (range +1.61 to +1.89), and mean − 2·sd = +1.52.

That is the family the completeness argument explicitly does *not* cover, so it extends the method rather than restating it. Before it is written up: (1) verify end-to-end in the segmentor, as §9c did for per-class τ — a cached-histogram result is a prediction until the pipeline reproduces it; (2) read the per-class table, since a gain carried by one class in an unweighted mean is not the same claim as a broad one.


⭐ Every rung above is evaluated **exactly, over all pixels**; the subsample drove only the search for `w`.

