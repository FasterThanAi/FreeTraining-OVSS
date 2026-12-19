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

## Independent check and literature (19 Dec 2026)
- A second, independently written exact minimax LP (over the 3^N query states; `research_notes/IoU query cost check/
  minimax_lp.py`) agrees with C for every (N, a, b) with a ≥ 1 and N ≤ 5, and six cases at N = 6.
- With A = ∅ the formula does not give the optimum ((N+1)/2 vs (N+2)/2 with IoU(∅,∅) = 1). The note already states
  0 < a and excludes empty A (pages 4 and 6), so this is outside the theorem, not a counterexample; the statement must
  keep that condition explicit.
- Literature: no source states the result. Known ingredients to cite, not claim: MinHash (Broder 1997, 1998); the
  (N+1)/(s+1) first-position identity (negative hypergeometric / inverse sampling); the lower bound is Nisan's (1991)
  block-sensitivity coupling in real-valued, unbiased, bounded form (cf. Nacu & Peres 2005, Prop. 23); Kaniewski, Lee &
  de Wolf (2014) bound worst-case depth, not expected count, and are not this result.
