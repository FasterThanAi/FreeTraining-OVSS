# Seed study: cause of E3 ⛔ (descriptive check, 20 Dec)

E3 predicted that the leader among LR, FTS, FTES would NOT be resolved from the runner-up on ≥ 3 of 5. It is
resolved on 4 of 5 (Potsdam LR − FTES +1.36 [+0.48, +2.35], Vaihingen LR − FTES +0.65 [+0.02, +1.30], UAVid FTES − FTS
+0.51 [+0.28, +0.75], DLRSD LR − FTES +7.30 [+4.82, +9.70]); LoveDA unresolved (FTES − FTS +0.49 [−1.11, +2.44]).

**Code check (no fault found).** `scripts/seeds_card.py` uses the pre-registered arm set (`LEADERS = LR, FTS, FTES`),
three seeds per draw, one scene-bootstrap weight matrix per draw shared by all arms and seeds, seeds resampled with
replacement per bootstrap row (row 0 = every seed once), draws averaged; the card's leader − runner-up values equal
the differences of the tabled means. G-ev checks that every seed was scored on the same evaluation tiles.

**Robustness to the two statistical caveats** (leader chosen by its mean before its interval; resampling 3 seeds
understates seed variance by about (n−1)/n = 2/3): leader − runner-up per seed, mean of three draws (from
`seeds3.json`):

| dataset | pair | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| LoveDA | FTES − FTS | −1.00 | +2.26 | +0.21 |
| Potsdam | LR − FTES | +0.88 | +2.05 | +1.15 |
| Vaihingen | LR − FTES | +0.82 | +0.70 | +0.42 |
| UAVid | FTES − FTS | +0.54 | +0.62 | +0.38 |
| DLRSD | LR − FTES | +6.54 | +5.19 | +10.17 |

On the four resolved datasets the leader wins for every seed; Vaihingen is the narrowest (interval lower end +0.02).

**Cause.** The prediction was set from Group B's S1 ⛔ (13 Dec: the draw-0 winner changed with the seed on Potsdam and
DLRSD). That was one draw. Single draw-seed cells still flip (Potsdam d0 s1 −0.53, Vaihingen d1 s3 −0.12), but the
mean over three draws is positive for every seed. Averaging three draws removed most of the noise the prediction
expected. This is a wrong expectation, not a code fault.

**Reading.** Paper wording: LR leads on Potsdam, Vaihingen and DLRSD, FTES on UAVid, unresolved on LoveDA. Vaihingen
is called "narrowly resolved". No arm is the general winner.
