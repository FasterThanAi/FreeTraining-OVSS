# Oracle bound on threshold tuning

- cache: `/home/priyanshu/outputs/vaihingen_full/cache`  |  tiles: **398**  |  classes: **6**  |  bins: 200
- published τ: **0.1**

## Cross-check

The published-τ row is computed here from the confidence histogram, by a different code path than `measure_discard_rate.py` and `selective_recovery_miou.py`. It must agree with them: **60.75** against 47.37 on the full LoveDA cache, 44.16 on OpenEarthMap. If it does not, the histogram or the label convention is wrong and every row below is void.

⚠️ **The two swept rows are ORACLE BOUNDS.** They choose thresholds using the evaluation labels, so they bound what threshold tuning could ever achieve. They are not methods and must not be quoted as results.

| rung | free parameters | **mIoU** | Δ vs published |
|---|---|---|---|
| published τ = 0.1 | 0 | **60.75** | — |
| best global τ = 0.005 | 1 | **64.25** | +3.50 |
| best per-class τ | 5 | **64.68** | **+3.93** |

## Chosen per-class thresholds

| class | τ | IoU before | after | Δ |
|---|---|---|---|---|
| road | 0.005 | 75.99 | 78.22 | **+2.23** |
| building | 0.005 | 87.21 | 83.63 | **-3.58** |
| grass | 0.000 | 52.09 | 56.12 | **+4.03** |
| tree | 0.005 | 74.16 | 73.19 | **-0.97** |
| car | 0.545 | 68.67 | 73.66 | **+4.99** |
| clutter | —  *(no effect)* | 6.37 | 23.27 | **+16.90** |

`background` **+16.90**, the 5 real classes **+6.71** in aggregate.

## Verdict

⛔ **Threshold tuning is worth +3.93 mIoU at the oracle bound** — more than the recovery machinery achieves. That reframes the problem: a substantial share of the residual is a CALIBRATION failure, a single global τ being wrong for individual classes in opposite directions, rather than a recovery failure. Before anything else, find out how much of this bound a label-free rule can reach — per-class τ set from the presence score, or from each class's own confidence distribution, needs no ground truth and is worth testing immediately.