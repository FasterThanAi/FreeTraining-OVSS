# Why the legend-only probe L is below the published model on LoveDA (descriptive, 29 Nov 2026)

L (softmax regression on the 11 legend word channels, fitted with peeking) scores 45.62 land-cover against P_A
49.55 on LoveDA, although it sees the same channels and its own evaluation labels. Per-class IoU (`loveda.json`):

| class | P_A | L | Cs |
|---|---|---|---|
| background (catch-all) | 46.3 | 23.3 | 45.3 |
| building | 64.7 | 61.2 | 65.1 |
| road | 52.8 | 44.3 | 53.1 |
| water | 61.2 | 58.2 | 74.2 |
| barren | 37.1 | 29.2 | 48.7 |
| forest | 31.5 | 38.1 | 45.4 |
| agricultural | 50.0 | 42.8 | 68.6 |

Reading (not a test): the catch-all falls by half. The probe's loss is class-balanced (`fit_softmax`: weight
1/count per class), so the large catch-all class is down-weighted and the fitted rule gives its pixels to real
classes, lowering their precision; the published rule instead abstains below τ. A class-balanced cross-entropy
optimises balanced accuracy, not IoU, and a linear rule on log scores is not the max-over-synonyms composition.
On Potsdam (no large catch-all share among labelled pixels) L is above P_A (71.17 vs 64.80). Cs uses the same loss
and is well above both, so K1/K2 are not explained by this; but the same loss choice also enters the split-half
rows. No code fault was found: the gates reproduce P_A exactly (max|Δ| 0.0000) and the self-test checks the fit.
This number is not used in the paper.
