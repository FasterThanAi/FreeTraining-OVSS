# Week 2 — Discard-Rate Diagnostic

- Images: **398**  |  τ: **0.1**
- Presence gating: **on (baseline)**
- mIoU recomputed from confusion matrix: **60.75** (no published reference for this config — record it as the new baseline)

## Headline

- Labelled (non-no-data) pixels: **94,897,010**
- Pixels with a real class (excl. background): **94,041,975** (99.1%)
- **Of those, discarded to background: 7,249,928 (7.71%)**

- Per-image discard rate: mean **7.68%**, median 4.93%, max 79.43%

## Loss by class

| Class | GT pixels | Lost to background | % lost |
|---|---|---|---|
| grass | 20,646,139 | 3,243,274 | **15.71%** |
| road | 26,303,554 | 2,932,928 | **11.15%** |
| car | 891,182 | 64,120 | **7.19%** |
| tree | 21,244,127 | 599,942 | **2.82%** |
| building | 24,956,973 | 409,664 | **1.64%** |

## Presence-head collapse — catastrophic vs healthy tiles

`spres_max` = highest presence score over the six real classes (max across sliding-window crops).

| Tile set | n | mean spres_max | median | p90 |
|---|---|---|---|---|
| catastrophic (>=99% discard) | 0 | - | - | - |
| healthy (<1% discard) | 34 | 0.9494 | 0.9922 | 1.0000 |

- Correlation(spres_max, discard%) = **-0.242** over 398 tiles.

**How to read it.** If the catastrophic set clusters low (~<0.2) while the healthy set sits high, presence collapse is a systematic failure mode and WEEK1_RESULTS 9.2 generalises from n=1 — a figure, and a claim SegEarth-OV3 does not make. If the two distributions overlap, tile 3487 was an anecdote and must be dropped from the writeup.


## Read this

- **> 15% of real-class pixels lost** → premise confirmed, proceed with the co-occurrence prior.
- **5–15%** → real but modest; the gain ceiling is limited, say so explicitly.
- **< 5%** → premise weak. Pivot to the medium-resolution domain gap (GID: SegEarth-OV3 42.2 vs SegEarth-OV 46.3).

Compare against the τ-sweep before concluding: if τ=0.1 recovers these pixels without hurting precision, the trivial fix suffices and the method needs a sharper justification.
