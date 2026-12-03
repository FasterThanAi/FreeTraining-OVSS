# Anchor + scope at 25 tiles: causes of Q2 ⛔, Q4 ⛔, Q5 ⛔ (3 Dec 2026)

Scorecard: `SCORECARD_anchor25.md` (`310ffa5`). Q1 ✅ Q2 ⛔ Q3 ✅ Q4 ⛔ Q5 ⛔. Branch (pre-registered §5): **Q1 ✅ Q4 ⛔: reported per dataset; no general recipe.**

## Our code first

- All per-tile gates held during evaluation:
  - G-zero: the published decisions equal the recorded P_A exactly on every tile;
  - G-scope: never-labelled rows equal the published scores;
  - G-px: per-pixel decisions equal the histogram route.
- The card's own checks passed:
  - G-same: N and A use FT_U25's tiles and classes;
  - G-pub: P is identical across arms.
- The card logic is mutation-tested (10 of 10).
- Every verdict was read against its table by hand (Q1 4 of 4; Q2 1 of 4; Q3 4 of 5 with DLRSD undefined; Q4 fails on DLRSD only; Q5 3 of 5), and the max(N, B) picks were checked against the mean-H rows.
- The deciding Q4 number, recomputed from the saved confusions by independent code: SA − P on H on DLRSD = −0.09 (33.92 vs 34.01), as on the card. A first recompute of mine had dropped DLRSD's unscored-sink column before the IoU and disagreed; that was my error in the check, not the card's.
- **No fault found in our code.**

## Q4 ⛔: it fails on DLRSD only, by −0.09 [−2.09, +2.06]

- Size: well inside the interval, and smaller than the measured same-seed training noise on DLRSD (1.19, amendment A2). The verdict stands as generated; the reading is "SA ties the published model on DLRSD".
- Mechanism: scope costs the never-labelled classes on DLRSD.
  - SA U 25.04 vs A (no scope) 27.97.
  - Pooled never-labelled pixels sent to a labelled word: SA 24.6%, A 18.1%, P 17.3%.
  - Per class, A → SA: water 42.65 → 35.00, ship 24.63 → 7.91.
  - The fine-tuned labelled rows are more confident than the published never-labelled rows they compete with. This is the same mechanism that made scope cost LoveDA at 200 tiles (`ANCHOR_A2_CAUSE.md`); at 25 tiles it shows on DLRSD instead.
- Descriptive, not a prediction: the unscoped anchor is above P on DLRSD (A − P on H +1.56, no interval computed). SA was fixed in advance, and no label-free rule picks between A and SA.
- Also on DLRSD, kept(SA) is undefined: with 6 of 17 classes ignored, FT_U25 does not raise the labelled classes over P (Lab 42.62 vs 43.11; FT − F25 on Lab −8.11).

## Q2 ⛔: SA beats the best known remedy clearly on UAVid only (1 of 4)

| dataset | best other | SA − it, H |
|---|---|---|
| LoveDA | CSf | +0.40 [−0.09, +0.87] |
| Vaihingen | N | +0.40 [−0.15, +0.96] |
| UAVid | E | +5.21 [+3.62, +6.42] |
| DLRSD | E | −0.46 [−2.48, +1.65] |

Three ties, no loss with an interval below 0.

## Q5 ⛔ (3 of 5 signs match 200 tiles)

- The mismatches:
  - LoveDA, SA − N +0.60 [−0.43, +1.62] (200 tiles: −1.40);
  - Vaihingen, +0.40 [−0.15, +0.96] (200 tiles: −0.20, itself a tie).
- Both are signs of differences whose intervals contain 0.

## Descriptive, read from the tables after the fact (no claim; a rule chosen here would need its own pre-registration)

- Scope + negatives (SN, no teacher) against SA on H: LoveDA 49.10 vs 49.26, Potsdam 77.38 vs 76.89, Vaihingen 79.03 vs 78.34, UAVid 67.05 vs 68.28, DLRSD 36.90 vs 33.92. SN ≥ SA on 3 of 5.
- SN − FT on H is above 0 with interval above 0 on 5 of 5 (+3.56 / +0.64 / +5.83 / +12.55 / +9.22). SN − P on H is positive on 5 of 5 (+3.17 / +11.64 / +5.68 / +8.55 / +2.89; no intervals computed).
- SN combines two known remedies: negatives (MiB-style background handling) and scope (DitHub / FC-CLIP). It is not a new method.
