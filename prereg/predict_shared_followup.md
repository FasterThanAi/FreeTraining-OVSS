# Pre-registration: shared-label theory follow-up (certificates, overlap counterexample search, missing comparator)

**Written 21 Dec 2026, before any of these computations; the user's "go ahead with 1-3" (21 Dec).** From the
plain-language guide (20 Dec, p. 10) and `docs/PAPER2_STATUS.md`. Theory only; nothing here touches the equal-label
paper.

## 1. Exact LP certificates (`scripts/shared_certify.py`)
For representative small cases, build the minimax LP (adaptive algorithms, knowledge states, shared query flow, vector
outputs; as `shared_sample_verify.lp_min_cost`) with exact rational data, solve it numerically (HiGHS), rationalise the
primal and dual solutions, and verify in exact arithmetic: primal feasibility, dual feasibility, and equal objectives.
A verified pair is a proof of the optimum for that instance.
Cases: single edit (N=3, a=1, d=1); equal groups (N=4, a=1, d=1, k=2 and k=3; N=5, a=2, d=1, k=2); unequal groups
(N=5, a=1, sizes 1,2); the overlap triangle (N=5, a=2).

| id | | prediction |
|---|---|---|
| C1 | ⭐ | every case gets a verified exact certificate, and its value equals the formula (C_k, or the anchor bound for the triangle, or the per-site bound for the unequal case) |

If rationalisation fails for a case (rounding breaks exact feasibility), that case is reported as "not certified", not
as a failure of the theorem; the denominator limit may be raised once (fixed: 10^6 then 10^9).

## 2. Targeted search for a counterexample to the anchor conjecture (`scripts/shared_overlap_search.py`)
Conjecture: for a core A (a ≥ 1) and requested additions U_1..U_m ⊆ complement (overlap allowed), the exact minimax
cost equals the anchor bound (cheapest random query set at Y = A that hits every U and meets every site's sensitivity
requirement).
- **Exhaustive:** N = 5 with a ∈ {1, 2}; every family of 2 to 4 distinct nonempty subsets of the optional sites, up to
  relabelling of sites (canonical form), so every overlap pattern of that size appears once.
- **Targeted (N = 6):** structures where hitting binds: all edges of K4 on the optional sites, the triangle plus a
  pendant, two disjoint triangles' worth on 4 sites, stars, sunflowers (common core plus petals), chains plus a
  crossing set, all 2-subsets of 4 optional sites, and all 3-subsets of 4 optional sites; a ∈ {1, 2}.

| id | | prediction |
|---|---|---|
| O1 | ⭐ | optimum = anchor bound (|gap| < 1e-7) on every family searched; a single family with optimum > anchor + 1e-6 refutes the conjecture (it is then reported with its certificate from part 1's method) |
| O2 | | the anchor bound exceeds the per-site bound on some families (hitting binds) — descriptive count |

## 3. The missing fixed-budget comparator (`scripts/shared_budget.py`, design IND)
IND: for every requested union S, an independent run of the single-edit construction treating D_S as one addition
(A, D_S of size |S|d, everything else outside), fresh randomness per union and per round, answers cached across all
runs; the number of rounds is fixed before labelling as the largest whose expected distinct labels ≤ m (as for SH).
Same 16 cells, seeds, budgets and 400 replicates as Stage 0b; the other arms are rerun unchanged with the same seeds.

| id | | prediction |
|---|---|---|
| I1 | ⭐ | at m = 1000 SH has lower mean regret than IND on ≥ 9 of 16 (sharing saves labels) |
| I2 | | at m = 1000 IND is behind the best of SRS, STR-π, MA on ≥ 9 of 16 (it is an unbiased-estimate design, like SH) |

## Gates
Self-tests; IND's single run is unbiased for its union on a small instance (|mean − Δ| < 4.5 SE over 3,000 runs); the
Stage-0b arms reproduce their recorded table exactly with the same seeds (G-rep: SH, SRS, STR-π, MA means equal
`results/shared_stage0/budget.json`).

## Why, and why not the other way
| choice | why | alternative not taken |
|---|---|---|
| rationalised floating solutions, verified exactly | standard way to certify an LP without an exact solver in the environment | an exact rational simplex (not installed; never install into segov3) |
| exhaustive N = 5 up to relabelling | every small overlap pattern once; affordable | random families (done before: 96 cases) |
| IND over all unions | the guide's "independent estimates with label caching" | IND over singletons only (cannot estimate unions without new labels) |
