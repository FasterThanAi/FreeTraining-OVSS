# Why G-rep stopped on learned words (1 Jan)

Amendment A1's test, Potsdam draw 1, 5 tiles, same seed. Land-cover mIoU (`scripts/five_draws_words_diag.py report`).

| run | mIoU | - record | `tree` IoU |
|---|---|---|---|
| record (November) | 69.36 | | 49.9 |
| November weights scored today | 69.36 | +0.00 | 49.9 |
| gate run (wrapper) | 67.56 | -1.80 | 43.1 |
| original code, three reruns | 69.74, 69.17, 69.46 | +0.39, -0.19, +0.10 | 50.2, 49.1, 50.3 |
| wrapper, three further reruns | 69.46, 69.79, 69.73 | +0.11, +0.43, +0.37 | 50.1, 50.3, 50.2 |

**By the rule written before the test:** no scoring fault (probe exact); no wrapper fault (means 69.46 and 69.14, 0.32 apart, limit 1.0); the noise branch is **not** met (the original code's runs span 0.57, 1.5 needed). So: *anything else*. Learned words wait; fine-tune and LoRA, which passed G-rep, run.

**What is known about the gate run (descriptive).** It is one outlier among eight same-seed trainings; the other seven lie within 0.62. Its loss is already higher in the first 50 steps (0.1793 against 0.1735-0.1737). Its learned vector for one word, `tree`, has norm 1.45 (2.50-3.02 in the other seven) and the shared vector 1.08 (1.29-1.64); the other five words are normal. One wrapper rerun shows the same for `clutter` (1.70 against 2.38-2.45), which does not enter land-cover mIoU.

**Hypothesis, not tested:** one very large gradient for one word (the recipe has no gradient clipping), after which Adam's second-moment average keeps that word's steps small for the rest of the 250 steps. It would belong to the recorded recipe, not to the wrapper. Test needed before learned words run: log each word's gradient norm per step over repeated trainings.

**Changed in the code:** `rep --arms` and the runner check only the arms of a launch. Training code, seeds, tiles and predictions are untouched. V4 is "not tested" until learned words run.
