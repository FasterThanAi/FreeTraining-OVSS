# Part T10 (textual inversion, ten support tiles) — stopped at gate G-off

Pre-registration: `prereg/predict_revision_gpu2.md` §3. Gate: with `--offload` and five support tiles (draw 0, 25 tiles) the land-cover mIoU of textual inversion must be within 0.5 of the record on each of the three datasets. A failed gate stops the part; T3, T4, T5 are not scored.

Lines copied from `results/label_curve/run_log.txt` (written by `scripts/label_curve.py tigate`):

```
#### G-off: five support tiles with offloading, draw 0  Sun Nov 15 06:33:49 PM IST 2026
  loveda: textual inversion, five support tiles: recorded 46.81, offloaded 47.14
  potsdam: textual inversion, five support tiles: recorded 74.48, offloaded 75.19
  vaihingen: textual inversion, five support tiles: recorded 76.82, offloaded 76.95
⛔ G-off: offloading changes the result on ['potsdam']
!! part T10 stopped (see above)  Sun Nov 15 08:11:36 PM IST 2026
```

| gate | measured | |
|---|---|---|
| G-off | LoveDA 46.81 → 47.14 (+0.33); Potsdam 74.48 → 75.19 (+0.71); Vaihingen 76.82 → 76.95 (+0.13) | ⛔ |

Not known: whether a rerun without offloading also moves Potsdam by more than 0.5 (no rerun noise for textual inversion was measured; Stage D used one trainer seed per cell).
