# The anchor conjecture is false (part 2 of `prereg/predict_shared_followup.md`, O1 ⛔)

**Family.** N = 6, core A = {0, 1} (a = 2), requested additions U = {2,3}, {3,4}, {2,4}, {4,5}, {3,5} (two triangles on
sites 2-5 sharing the edge {3,4}); B_U = A ∪ U, r = 2/4 for every request.

**Exact values.**
- Anchor bound = 37/12 ≈ 3.0833, certified by an explicit query-set distribution at Y = A that hits every U and meets
  every per-site requirement (1/4, 1/4, 7/12, 7/12, 7/12, 7/12): P({3,4}) = 5/12, P({2,3,5}) = 1/6, P({2,4,5}) = 1/6,
  P({0,1,2,3,5}) = 1/4; value 37/12 exactly.
- Minimax optimum ≥ 31/10 = 3.1, certified by an exactly feasible dual of the full LP (`shared_certify.certify_dual`,
  value 31/10); the numerical optimum is 3.1000000. So optimum − anchor ≥ 1/60.
- Per-site (sensitivity) bound 2.8333.

**What the anchor bound misses.** The LP restricted to truths within Hamming distance 1 of A gives 2.8333 (the per-site
bound); within distance 2 it already gives 3.1, the full optimum. Truths where one requested pair is entirely true
add joint constraints that neither the single-site sensitivities nor the hitting requirement at Y = A capture.

**Search scope.** Exhaustive N = 5 (a ∈ {1, 2}, all families of 2-4 subsets up to relabelling, 175 families): no
counterexample. Targeted N = 6 (18 families): this one. Anchor bound above per-site bound on 17 of 193 families.

**Status.** Not a code fault: both sides certified in exact arithmetic; the numerical LP, the exact dual and the
radius-restricted LPs agree. The overlap characterisation is open again; a corrected candidate (LP over truths within
distance max|U| of A) is a new conjecture that would need its own pre-registration. The equal-group theorem and the
disjoint unequal case are not affected (their families have no overlap).
