# ConceptBank at equal labels: cause of B2 ⛔ (20 Dec)

B2 predicted CB − P_A > 0 with interval > 0 on ≥ 2 of 3 at 25 tiles. It holds on Vaihingen only (+1.52 [+0.90, +2.19]);
LoveDA +0.84 [−0.04, +1.80]; Potsdam −1.10 [−2.10, −0.12].

**Code checks (no fault found).** G-repro: the released v0.2 bank through our wrapper scores 49.38 on the full LoveDA
validation set against the authors' 49.4. G-budget (support folder = exactly the budget's tiles) and G-ev (evaluation
tiles = the records') are enforced in code and the runner did not stop on them. The one wrapper fault (model not moved
to the GPU) stopped the first launch before any output and was fixed under amendment A1 (`SMOKE_STOP_CAUSE.md`).

**Descriptive check: the released bank on our evaluation tiles** (LoveDA only, where the pilot's maps cover every
evaluation tile; `released_bank_on_ev300.txt`, same scoring as the card):

| LoveDA, land-cover, mean of three draws | value |
|---|---|
| P_A (published) | 47.72 |
| CB, bank from the 25 budget tiles | 48.57 |
| CB, bank from the 200 budget tiles | 47.06 |
| CB, released bank (built from the whole training split) | 49.78; − P_A +2.06 [+1.18, +2.96] |
| FT at 25 tiles − CB released bank | +4.63 [+3.40, +5.82] |
| FT at 200 tiles − CB released bank | +10.16 [+9.03, +11.34] |

**Cause: a wrong expectation about the label budget.** ConceptBank's gain over the published setting appears with a
bank built from the whole training split (+2.06 on our tiles) and mostly disappears when the bank may only use the
budget's tiles (+0.84 at 25, −0.66 at 200 on LoveDA). Why the 200-tile bank is below the 25-tile one is untested (crop
selection and the dice-fitted background thresholds both change with the pool). On Potsdam the 25-tile bank is below
the published setting.

**Reading.** B1, B3, B4 ✅: fine-tuned SAM 3 beats ConceptBank at equal labels on 3 of 3 datasets at 5, 25 and 200
tiles. Descriptive: on LoveDA, fine-tuned SAM 3 with 25 labelled tiles is also above ConceptBank's released bank,
which used the whole training split's labels. One dataset for that comparison (the pilot covers only LoveDA).
