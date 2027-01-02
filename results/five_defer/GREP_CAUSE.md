# Why G-rep stopped on LoRA, DLRSD draw 3 (amendment A1, 2 Jan)

Exact test: 16 training inputs, the thresholds and the counts of 300 tiles compared; all identical ✅

| run | land-cover mIoU | labelled classes | missing classes | `dock` IoU |
|---|---|---|---|---|
| recorded run | 27.26 | 53.06 | 4.32 | 15.7 |
| recorded code, rerun 1 | 27.81 | 54.87 | 3.75 | 14.5 |
| recorded code, rerun 2 | 28.34 | 54.76 | 4.85 | 17.7 |
| recorded code, rerun 3 | 26.43 | 51.90 | 3.78 | 12.4 |
| gate run (new path) | 30.43 | 54.67 | 8.89 | 53.1 |

IoU range over the five runs, per class: dock (missing) 40.7, trees 17.8, cars 7.3, tanks (missing) 5.0, sea 4.9, court (missing) 4.7, pavement 4.5, sand 4.3, grass 3.9, buildings 2.0, airplane 0.5, ship (missing) 0.3, bare soil (missing) 0.0, chaparral (missing) 0.0, field (missing) 0.0, mobile home (missing) 0.0, water (missing) 0.0

**Reading by the rule: TRAINING NOISE** (the recorded code alone spans 1.91 over 4 same-seed runs (limit 1.5)).

CAUSE TRAINING NOISE
