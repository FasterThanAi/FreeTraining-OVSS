# "One label sample for a family of map edits" — independent verification (Step 1)

External note (19 Dec 2026), theorem: core A (a ≥ 1), k disjoint equal groups (size d), N sites; a randomized adaptive
algorithm must return, for every nonempty union S, Z_S with E[Z_S] = J(B_S,Y) − J(A,Y) for every truth Y and
|Z_S| ≤ r_S. Claimed exact minimax expected distinct queries C_k = C_1 + (k−1)(a+b+1)/(2(b+1)) — the cost of the k
singletons alone — attained by a nonadaptive coordinated sample. Script `scripts/shared_sample_verify.py`; no real data.

| check | scope | result |
|---|---|---|
| A. exact per-site sensitivity bound, max over ALL unions | 155 instances, 963 requests, N ≤ 8 (exact fractions) | = C_k always; unions never raise a site's requirement ✅ |
| B. exact minimax LP over all adaptive randomized algorithms (knowledge states, shared query flow, vector outputs) | 6 single-edit controls + 23 vector cases, N ≤ 6, up to 31 unions | singletons-only optimum = all-unions optimum = C_k in every case ✅ |
| B. control: output range relaxed ×10 | N = 4, k = 2 | LP 0.283 < C_k 2.833 (the LP can find cheaper algorithms) ✅ |
| B. nonadaptive LP (query set fixed before answers) | 7 cases, N ≤ 5 | = C_k (nonadaptive suffices) ✅ |
| B. unequal disjoint groups | 7 cases, N ≤ 6 | exact optimum = the per-site sensitivity bound in all 7; the note's construction is 0.6–2.4 % above optimal (within its factor-2 claim). **Stronger than the note:** exactness appears to survive unequal sizes, with a better construction (conjecture, small N only) |
| B. overlapping triangle (a = 2, the three pairs of {x,y,z}) | N = 5 | per-site bound 2.25 < exact optimum 2.50: per-site bound not tight for overlap, as the note says ✅ |
| C. conditional prefix law (f_s, marks, uniform order) = uniform permutation given E_S | 5 configurations, every prefix, exact (sympy) | ✅ |
| C. stochastic dominance F_s ≥ F_d (s ≥ d) | a, d ≤ 4, s ≤ 12, exact rational grid | ✅ |
| C. E[K] = b/(a+1), E[T_d] = 2 p_O | a, d ≤ 5, exact | ✅ |
| C. Bin(d,t)>0 quantile nondecreasing in t and ≥ ordinary quantile | d ≤ 8, grid | ✅ |
| C. Monte Carlo of the whole shared sample (30,000 draws each) | (6,2,2,2), (6,1,1,3), (7,1,2,3), every truth and union | unbiased (max 2.76 SE), cost ≈ C_k (2.842/2.833, 4.172/4.167, 4.258/4.250), no envelope violation, T_S ≤ T_d always ✅ |
| C. mutations the note says must fail | drop positive conditioning; independent count seeds | 9,680 and 6,523 envelope violations ✅ |

**Not done:** exact rational primal/dual LP certificates. The exact lower bound is the analytic Nisan-type coupling,
verified in exact fractions (A); the exact upper bound is the construction's analytic cost (C, exact integrals); the
LP agreement (B) is numerical (HiGHS, |gap| < 1e-7) and is supporting evidence, not itself an exact proof.

**Prior art (Cohen et al.; notes in `research_notes/Shared label sample check/notes.md`):** known — shared-seed
coordinated sampling (Cohen–Kaplan–Sen, Thm 4.2: shared seeds minimise expected distinct keys; per-key max inclusion),
multi-objective sampling with per-key maximum probabilities and a factor-2 lower bound (Cohen 2015, Lemma 3.1,
Thm 3.1), closure under linear combinations (Thm 5.1), unbiased coordinated Jaccard estimators. Not found — the exact
minimax query cost for unbiased, range-bounded Jaccard *differences* against an unknown truth; exact attainment of the
per-site maximum for first-element (MinHash-type) coordinates, the case Cohen–Kaplan–Sen say is not generally
attainable for bottom-k; the envelope construction.

## Step 2, first extension: overlapping additions (descriptive, `scripts/shared_sample_extend.py`)

Anchor bound: at Y = A every requested addition U must be hit with probability 1 (Y = A and Y = A ∪ U force opposite
range endpoints), so min E|Q| over random query sets that hit every U with P(i ∈ Q) ≥ the per-site sensitivity
requirement is a lower bound. Exact minimax LP vs this bound: **equal in 63 of 63 cases at N = 5 and 33 of 33 at N = 6**
(`overlap_N5.txt`, `overlap_N6.txt`), including the 5 cases where it exceeds the per-site bound (triangle at N = 5
2.25 → 2.50, at N = 6 2.48 → 2.73). Conjecture only: optimum = anchor bound for additions to a common core. No
construction attaining it under overlap yet; random families, small N.
