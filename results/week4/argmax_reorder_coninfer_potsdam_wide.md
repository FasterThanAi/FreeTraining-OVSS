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
| 1 | 47.30 | 49.44 | 52.17 | **+2.73** |
| 2 | 48.72 | 50.47 | 52.95 | **+2.47** |
| 3 | 47.00 | 48.90 | 51.36 | **+2.46** |
| 4 | 47.68 | 49.83 | 52.60 | **+2.77** |
| 5 | 45.86 | 47.88 | 50.84 | **+2.95** |

- **B − A = +1.99 ± 0.17** — the existing method, reproduced here as a sanity check.
- **C − B = +2.68 ± 0.21** — what the argmax reordering adds, 5/5 folds positive, range +2.46 to +2.95.

## Fitted scales, per fold

| fold | impervious_surface | building | low_vegetation | tree | car | clutter |
|---|---|---|---|---|---|---|
| 1 | 1.44 | 6.81 | 1.20 | 7.23 | 0.14 | 0.08 |
| 2 | 1.42 | 6.97 | 0.97 | 8.16 | 0.16 | 0.08 |
| 3 | 1.40 | 6.88 | 1.17 | 7.30 | 0.14 | 0.09 |
| 4 | 1.61 | 6.66 | 1.21 | 7.13 | 0.14 | 0.08 |
| 5 | 1.47 | 6.81 | 1.16 | 7.22 | 0.14 | 0.09 |
| **mean** | **1.47** | **6.82** | **1.14** | **7.41** | **0.14** | **0.08** |
| **sd** | 0.09 | 0.11 | 0.10 | 0.42 | 0.01 | 0.00 |

Values are renormalised to geometric mean 1, since only ratios affect an argmax. A class above 1 wins more argmaxes than before; below 1, fewer.

## Search boundary — grid 0.10 to 10.00, 27 points

| class | folds at the CEILING | folds at the FLOOR |
|---|---|---|
| `clutter` | 0/5 | 5/5 |

⚠️ **1 class(es) finished on a boundary in at least one fold**, so the search range is binding there and C − B may be an UNDERESTIMATE. A wider run at the same step would be `--w-min 0.025 --w-max 40.0 --w-steps 43`. ⚠️ Wider is NOT automatically better: on LoveDA 0.10-10 gave +0.97 ± 0.75 against 0.40-2.50's +1.16 ± 0.19, with the fitted scales spreading 145%. Check the stability line below before re-running.

Largest relative spread across the **real** classes: **8.6%** (`low_vegetation`); the catch-all `clutter` spreads 4.0%. ⭐ **The fitted scales are stable**, so any scatter in the gains is evaluation noise from small folds rather than an unstable fit — which points at a larger cache, not at abandoning the rule.

## Mean per-class Δ IoU, C over B

| class | Δ |
|---|---|
| impervious_surface | **+1.16** |
| building | **+7.66** |
| low_vegetation | **+0.51** |
| tree | **+3.33** |
| car | **+0.44** |
| clutter *(catch-all)* | **+2.97** |

## Verdict

⭐ **Scaling before the argmax adds +2.68 ± 0.21 mIoU over per-class thresholds alone**, every fold positive (range +2.46 to +2.95), and mean − 2·sd = +2.26.

That is the family the completeness argument explicitly does *not* cover, so it extends the method rather than restating it. Before it is written up: (1) verify end-to-end in the segmentor, as §9c did for per-class τ — a cached-histogram result is a prediction until the pipeline reproduces it; (2) read the per-class table, since a gain carried by one class in an unweighted mean is not the same claim as a broad one.


⭐ Every rung above is evaluated **exactly, over all pixels**; the subsample drove only the search for `w`.

