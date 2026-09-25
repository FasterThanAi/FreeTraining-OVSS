# Week 2 — Discard-Rate Diagnostic

- Images: **344**  |  τ: **0.1**
- Presence gating: **on (baseline)**
- mIoU recomputed from confusion matrix: **60.91** (no published reference for this config — record it as the new baseline)

## Headline

- Labelled (non-no-data) pixels: **81,646,264**
- Pixels with a real class (excl. background): **81,079,220** (99.3%)
- **Of those, discarded to background: 6,506,130 (8.02%)**

- Per-image discard rate: mean **7.97%**, median 5.50%, max 100.00%

## Loss by class

| Class | GT pixels | Lost to background | % lost |
|---|---|---|---|
| grass | 16,544,415 | 2,689,795 | **16.26%** |
| road | 22,717,353 | 2,894,832 | **12.74%** |
| car | 751,572 | 28,724 | **3.82%** |
| tree | 19,049,686 | 681,420 | **3.58%** |
| building | 22,016,194 | 211,359 | **0.96%** |

## Presence-head collapse — catastrophic vs healthy tiles

`spres_max` = highest presence score over the six real classes (max across sliding-window crops).

| Tile set | n | mean spres_max | median | p90 |
|---|---|---|---|---|
| catastrophic (>=99% discard) | 2 | 0.0626 | 0.0626 | 0.0680 |
| healthy (<1% discard) | 25 | 0.9658 | 0.9922 | 1.0000 |

- Correlation(spres_max, discard%) = **-0.598** over 344 tiles.

**How to read it.** If the catastrophic set clusters low (~<0.2) while the healthy set sits high, presence collapse is a systematic failure mode and WEEK1_RESULTS 9.2 generalises from n=1 — a figure, and a claim SegEarth-OV3 does not make. If the two distributions overlap, tile 3487 was an anecdote and must be dropped from the writeup.


## Read this

- **> 15% of real-class pixels lost** → premise confirmed, proceed with the co-occurrence prior.
- **5–15%** → real but modest; the gain ceiling is limited, say so explicitly.
- **< 5%** → premise weak. Pivot to the medium-resolution domain gap (GID: SegEarth-OV3 42.2 vs SegEarth-OV 46.3).

Compare against the τ-sweep before concluding: if τ=0.1 recovers these pixels without hurting precision, the trivial fix suffices and the method needs a sharper justification.
