# Map-context phase 0 — scorecard (`prereg/predict_mapctx_phase0.md`)

Gates: K0 ✅ (Potsdam a 57.87, c 62.07, identical to the recorded presence-swap run), K1 ✅ (0 px), K2 ✅.
Vaihingen: 364 of 398 tiles (34 edge tiles at odd offsets skipped, as pre-registered).

| | prediction | Potsdam | Vaihingen | |
|---|---|---|---|---|
| ⭐ P1 | per-pixel view oracle − c ≥ +3.0 land | **+4.58** | +4.92 | ✅ |
| P2 | label-free fusion G − c < +0.5 | **−1.59** | −0.13 | ✅ (cheap fusions are worse than c) |
| ⭐ P3 | c's error rate disagree ÷ agree ≥ 3.0 **and** ≥ 40% of c's errors inside the disagreement | 3.19× ✅, **34.5%** ⛔ | 4.90× ✅, 42.9% ✅ | ⛔ on Potsdam (primary) |
| P4 | per-tile oracle − c ≤ +1.0 | **+1.82** | +0.95 | ⛔ on Potsdam |
| P5 | P1 and P3 hold on Vaihingen | | | ✅ |

**Branch fired (as written): P1 ✅ P3 ⛔ → room exists, but view disagreement alone is not a sufficient label-free training
signal; phase 1's training signal is re-planned before any code.** P4 ⛔ → a per-tile switch is recorded as a further
baseline.

Reading, not a new claim:
1. All of the room (+4.58 / +4.92) lies inside the disagreement set by construction: 14.2% / 13.3% of pixels, where c is
   wrong about half the time (48.9% / 53.3%). Choosing the right view there is worth +4.6 to +4.9 land-cover mIoU.
2. Every label-free rule tried (geometric mean, max, higher confidence) is **below** c. The decision cannot be read off
   the scores by a fixed rule; it has to be learned.
3. 65% (Potsdam) / 57% (Vaihingen) of c's errors are shared by both views. No arbiter between these two views can
   reach them; they need new evidence.
4. Per class, the better view is partly consistent across the two datasets (road prefers max/tile on both; building and
   tree prefer context on both; grass flips). That is what phase 0b tests: whether the arbitration rule learned on one
   dataset holds on the other.
