# Stage 0b: reading (21 Dec)

S0b ⛔ (0 of 16) and S0b-est ⛔ (0 of 16), as predicted; S0b-pi ✅ (16 of 16; 8 of 8 in each precision draw).

**Code checks.** G-sim: the construction's single repetition is unbiased for every union (max 0.79 and 1.72 SE over
20,000 repetitions) and its mean cost equals C_k (200,000 cost-only repetitions: z −0.44 and −0.15). Self-tests:
conditional quantiles against the direct cdf, census through both stratified estimators gives the true Δ exactly, the
no-conditioning mutation is biased, budget calibration fits each budget. One fault found and fixed **before** the run
(budget calibration capped the number of repetitions too early; the fix and its test are in the script). One fault
in the pre-registration (8 cells, not 16) handled by amendment A1 before the extra cells were run.

**Cause of S0b (expected).** The construction spends about C_k labels per repetition (13-56 here) on one draw of
±r_S per union, with variance r_S² − Δ_S²; at 1,000 labels it averages 16-80 such draws. Plug-in estimators use every
label for every union. Median regret ratio, construction over the best comparator: 2.8× at 100 labels, 8.4× at 500,
16× at 1,000. Its exact unbiasedness and range bound for every truth are what cost it; they are the theorem's
constraints, not a code fault.

**What is positive (S0b-pi, and descriptive beyond it).** The theorem's per-site requirements used as stratified
allocation weights with a ratio plug-in (STR-π) have the lowest regret on 11 of 16 cells at 100 labels and 15 of 16
at 500 and 1,000, ahead of model-assisted Neyman allocation with calibrated scores. A likely reason (untested): Neyman
allocation targets stratum totals, while the requirements weight strata by how much one label moves the IoU
difference. That is the classical idea of allocating for a linearised estimand (survey sampling); the fair comparator,
Neyman allocation for the linearised IoU difference, was not run here and is owed before any claim.

**Consequence (pre-registered branch: S0a and S0b fail).** Paper 2 is a theory paper (exact minimax cost, the overlap
characterisation, the multiclass question) that states plainly that a single unbiased bounded estimate is not the
fixed-budget optimum, and that the note's real-data family has no room (S0a). A practical section on
requirement-weighted allocation needs its own pre-registration: a real nested family with measured room, and the
linearised-Neyman comparator.
