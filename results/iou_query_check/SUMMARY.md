# Query cost of an IoU change (external note, 19 Dec 2026): exhaustive verification on synthetic masks

No real data. `scripts/iou_query_verify.py` (exact rational arithmetic).

**Claim.** N sites, nested A ⊊ B (a ≥ 1), r = (b − a)/b. For any randomized adaptive algorithm with E[Z] = IoU(B,Y) −
IoU(A,Y) for every truth Y and |Z| ≤ r, the worst-case expected number of distinct point queries is at least
C = ½[1 + (N+1)(a+b+1)/((a+1)(b+1))]; the note's MinHash-style algorithm attains C.

| check | scope | result |
|---|---|---|
| the swap construction = uniform order conditional on "first B site ∈ B∖A" | every (N ≤ 6, a, b) | ✅ exact |
| algorithm unbiased: E[Z] = Δ(Y) | every nested pair and every truth, N ≤ 6 (exact average over all orders, swapped sites and coin sides) | ✅ no exception |
| output range \|Z\| = r | same | ✅ |
| worst-case cost: max_Y E[Q] = C, attained at Y = A | same | ✅ exact equality |
| **lower bound (attempted disproof): exact minimax LP over ALL randomized adaptive query algorithms** (mixtures of all deterministic query trees, real leaf outputs in [−r, r], unbiased for every Y) | N = 2 (9 trees), N = 3 (244 trees), all nested pairs | ✅ LP optimum = C exactly (1.5, 1.8333, 1.75, 1.5); no cheaper algorithm exists |
| the note's five-site example (Δ table, cost 2) | — | ✅ |

**Controls that the checks can fail:** a sign flip on one coin side and a cheaper variant that skips the earlier-site
check are both caught (unbiasedness violated on many truths); relaxing the range bound ×10 makes the LP fall to exactly
C/10 (0.15, 0.1833, 0.175, 0.15), as the note predicts ("query rarely and divide"), so the LP can detect cheaper algorithms.

**Limits.** The LP covers N ≤ 3 only (N = 4 already has 238,145 deterministic trees); the algorithm check covers N ≤ 6.
The general-N lower bound rests on the note's coupling argument, which was not contradicted anywhere it could be tested.
The query model (unit cost per distinct site, no priors, nested masks, unbiased and range-bounded output) is the note's.
