# Both metrics: full mIoU and catch-all-excluded mIoU

- cache: `/home/priyanshu/outputs/vaihingen_full/cache` | tiles: **398** | published τ = **0.1** | 5-fold | fit objective **`real`**
- catch-all class: **`clutter`**, 6 classes total

⚠️ **Full mIoU stays the headline** — it is what the literature reports and what makes this comparable to the baseline. The second column is reported *beside* it, never instead of it.

⭐ **The leverage, stated plainly.** mIoU is an unweighted mean over 6 classes, so the catch-all owns exactly **16.7%** of the metric however meaningful that class is. A 10-point move in `clutter` alone is **1.67 mIoU** before anything real has changed.

| | full mIoU | catch-all-excluded mIoU | `clutter` IoU |
|---|---|---|---|
| published τ | 60.75 | 71.62 | 6.37 |
| per-class τ (fitted) | **62.77** | **74.05** | 6.38 |
| **Δ** | **+2.02** | **+2.43** | +0.00 |

## Per class

| class | published τ | fitted | Δ |
|---|---|---|---|
| road | 75.99 | 78.21 | **+2.22** |
| building | 87.21 | 88.44 | **+1.23** |
| grass | 52.09 | 56.10 | **+4.02** |
| tree | 74.16 | 74.42 | **+0.27** |
| car | 68.67 | 73.06 | **+4.39** |
| clutter *(catch-all)* | 6.37 | 6.38 | **+0.00** |

## Reading

✅ **Both metrics agree**: full +2.02, land cover +2.43, catch-all +0.00. The gain is land cover and is not an artefact of the catch-all being repaired.

Baseline gap between the two metrics: **+10.87** — the catch-all sits at 6.37 IoU against a real-class mean of 71.62, so it **depresses** the published headline by that much before any method is applied.