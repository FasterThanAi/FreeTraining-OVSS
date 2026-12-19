#!/usr/bin/env python
"""Step 2 exploration (descriptive, small synthetic N): overlapping candidate additions.
For a core A and arbitrary requested additions U_m ⊆ complement (overlap allowed), compare
  opt    exact minimax LP over adaptive algorithms (all truths)
  local  the same LP restricted to truths within Hamming distance 1 of A (joint, not per-site)
  sens   sum of per-site sensitivity maxima at Y = A
  nonad  optimum over nonadaptive algorithms
    python scripts/shared_sample_extend.py [N] [trials]
"""
import itertools
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import shared_sample_verify as v  # noqa: E402


def reqs_from(A, Us):
    return [(tuple(sorted(U)), A | U, Fr(len(U), len(A | U))) for U in Us]


def anchor_bound(N, A, Us, reqs):
    """min E|Q| over distributions on query sets Q that hit every requested U (forced at Y = A) with
    P(i in Q) >= per-site sensitivity requirement."""
    import numpy as np
    from scipy.optimize import linprog
    per = v.sens_bound(N, A, reqs)[1]
    sets = [frozenset(c) for m in range(N + 1) for c in itertools.combinations(range(N), m)
            if all(set(c) & U for U in Us)]
    Aub = np.zeros((N, len(sets)))
    for j, Q in enumerate(sets):
        for i in Q:
            Aub[i, j] = -1
    bub = np.array([-float(per[i][0]) for i in range(N)])
    res = linprog([len(Q) for Q in sets], A_ub=Aub, b_ub=bub, A_eq=np.ones((1, len(sets))), b_eq=[1],
                  bounds=[(0, None)] * len(sets), method='highs')
    return res.fun


def main(N=5, trials=40, seed=0):
    rng = random.Random(seed)
    rows = []
    cases = []
    A = frozenset({0, 1})
    cases.append(('triangle', A, [frozenset(p) for p in itertools.combinations([2, 3, 4], 2)]))
    cases.append(('chain', A, [frozenset({2}), frozenset({2, 3}), frozenset({2, 3, 4})]))
    cases.append(('star', A, [frozenset({2, 3}), frozenset({2, 4}), frozenset({2})]))
    # hitting-heavy families: many small overlapping additions
    for t in range(trials):
        A = frozenset({0})
        rest = list(range(1, N))
        Us = set()
        while len(Us) < 4:
            U = frozenset(rng.sample(rest, rng.randint(1, 2)))
            Us.add(U)
        cases.append(('pairs%d' % t, A, sorted(Us, key=sorted)))
    for t in range(trials):
        a = rng.randint(1, 2)
        A = frozenset(range(a))
        rest = list(range(a, N))
        m = rng.randint(2, 4)
        Us = set()
        while len(Us) < m:
            U = frozenset(x for x in rest if rng.random() < 0.5)
            if U:
                Us.add(U)
        cases.append(('rand%d' % t, A, sorted(Us, key=sorted)))
    for name, A, Us in cases:
        reqs = reqs_from(A, Us)
        opt = v.lp_min_cost(N, A, reqs)
        sens = float(v.sens_bound(N, A, reqs)[0])
        anc = anchor_bound(N, A, Us, reqs)
        disjoint = all(not (U & W) for U, W in itertools.combinations(Us, 2))
        rows.append((name, sorted(A), [sorted(U) for U in Us], disjoint, sens, anc, opt))
        print('%-8s A=%s U=%s disjoint=%s  sens %.4f  anchor %.4f  opt %.4f  opt-anchor %.4f' % (
            name, sorted(A), [sorted(U) for U in Us], disjoint, sens, anc, opt, opt - anc))
    return rows


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5, int(sys.argv[2]) if len(sys.argv) > 2 else 40)
