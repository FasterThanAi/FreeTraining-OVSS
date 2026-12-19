#!/usr/bin/env python
"""Exhaustive check of the "query cost of an IoU change" theorem (external note, 19 Dec 2026; no real data).

Claim: N sites, nested A ⊊ B (a = |A| >= 1, b = |B|), r = (b - a) / b. Any randomized adaptive algorithm that, for every
truth Y, returns Z with E[Z] = IoU(B, Y) - IoU(A, Y) and |Z| <= r needs, in the worst case over Y, an expected number of
distinct queries of at least  C(N, a, b) = 1/2 [1 + (N+1)(a+b+1) / ((a+1)(b+1))],  and the proposed algorithm attains it.

Part 1 (algorithm, N <= 6): exact average over all permutations, all choices of the swapped D site and both coin sides,
for every nested pair (a, b) and every truth Y in {0,1}^N. Checks: the swap construction gives the uniform order
conditional on "first B site in D"; E[Z] = Δ(Y) exactly; |Z| = r; max_Y E[Q] = C and attained at Y = A.
Part 2 (lower bound, N <= 3): exact minimax LP over ALL deterministic adaptive query trees (mixtures, real leaf outputs
in [-r, r], unbiased for every Y): is any algorithm cheaper than C?

    python scripts/iou_query_verify.py --nmax 6 --lpmax 3
"""
import argparse
import itertools
import sys
from fractions import Fraction as Fr


def iou(S, Y):
    u = S | Y
    return Fr(len(S & Y), len(u)) if u else Fr(1)


def formula(N, a, b):
    return Fr(1, 2) * (1 + Fr((N + 1) * (a + b + 1), (a + 1) * (b + 1)))


def run_alg(order, A, B, Y):
    """One run on a fixed (conditioned) order; returns [(Z, Q), (Z, Q)] for the two coin sides."""
    pos_b = next(k for k, s in enumerate(order) if s in B)
    i = order[pos_b]
    before_i = order[:pos_b]                              # all outside B
    r = Fr(len(B) - len(A), len(B))
    out = []
    # new-mask side: Z = r(2 I_B - 1)
    q = 1
    if i not in Y:
        ib = 0
    else:
        ib = 1
        for s in before_i:                                # check that no earlier site is positive (stop at the first)
            q += 1
            if s in Y:
                ib = 0
                break
    out.append((r * (2 * ib - 1), q))
    # old-mask side: Z = r(1 - 2 I_A)
    q = 1
    if i in Y:
        ia = 0                                            # i precedes every A site and is a true positive outside A
    else:
        pos_a = next(k for k, s in enumerate(order) if s in A)
        j = order[pos_a]
        q += 1                                            # query j first
        if j not in Y:
            ia = 0
        else:
            ia = 1
            for s in order[:pos_a]:
                if s == i:
                    continue                              # known negative
                q += 1
                if s in Y:
                    ia = 0
                    break
    out.append((r * (1 - 2 * ia), q))
    return out


def part1(nmax):
    ok = True
    for N in range(2, nmax + 1):
        sites = list(range(N))
        perms = list(itertools.permutations(sites))
        for a in range(1, N):
            for b in range(a + 1, N + 1):
                A, B = frozenset(range(a)), frozenset(range(b))
                D = sorted(B - A)
                r = Fr(b - a, b)
                # (i) the swap construction = uniform order conditional on E
                dist = {}
                for p in perms:
                    fb = next(k for k, s in enumerate(p) if s in B)
                    for dsel in D:
                        q = list(p)
                        k2 = q.index(dsel)
                        q[fb], q[k2] = q[k2], q[fb]
                        t = tuple(q)
                        dist[t] = dist.get(t, 0) + 1
                cond = [p for p in perms if next(s for s in p if s in B) in D]
                tot = sum(dist.values())
                uniform = set(dist) == set(cond) and len(set(dist.values())) == 1 and tot == len(perms) * len(D)
                if not uniform:
                    print('  ⛔ N=%d a=%d b=%d: the swap construction is not uniform on E' % (N, a, b))
                    ok = False
                orders = cond                                     # uniform over E (verified above)
                worst, worstY, atA = Fr(-1), None, None
                for bits in itertools.product((0, 1), repeat=N):
                    Y = frozenset(s for s in sites if bits[s])
                    delta = iou(B, Y) - iou(A, Y)
                    sz, sq = Fr(0), Fr(0)
                    for o in orders:
                        for z, q in run_alg(o, A, B, Y):
                            if abs(z) != r:
                                print('  ⛔ |Z| != r'); ok = False
                            sz += z
                            sq += q
                    m = Fr(2 * len(orders))
                    ez, eq = sz / m, sq / m
                    if ez != delta:
                        print('  ⛔ N=%d a=%d b=%d Y=%s: E[Z]=%s, Δ=%s' % (N, a, b, sorted(Y), ez, delta))
                        ok = False
                    if eq > worst:
                        worst, worstY = eq, Y
                    if Y == A:
                        atA = eq
                f = formula(N, a, b)
                if worst != f or atA != f:
                    print('  ⛔ N=%d a=%d b=%d: max E[Q]=%s (Y=%s), E[Q|Y=A]=%s, formula %s' % (N, a, b, worst, sorted(worstY), atA, f))
                    ok = False
        print('  part 1 N=%d: %s' % (N, 'all pairs and truths checked'))
    return ok


# ------------------------------------------------------------------ part 2: exact minimax LP over all algorithms
def trees(S):
    """All deterministic adaptive query trees on the unqueried set S: ('L',) or ('Q', i, t0, t1)."""
    out = [('L',)]
    for i in sorted(S):
        sub = trees(S - {i})
        for t0 in sub:
            for t1 in sub:
                out.append(('Q', i, t0, t1))
    return out


def leaf_and_cost(t, Y, path=()):
    q = 0
    while t[0] == 'Q':
        _, i, t0, t1 = t
        q += 1
        ans = 1 if i in Y else 0
        path = path + ((i, ans),)
        t = t1 if ans else t0
    return path, q


def part2(lpmax, rscale=1.0):
    import numpy as np
    from scipy.optimize import linprog
    ok = True
    for N in range(2, lpmax + 1):
        sites = frozenset(range(N))
        T = trees(sites)
        truths = [frozenset(s for s in range(N) if bits[s]) for bits in itertools.product((0, 1), repeat=N)]
        for a in range(1, N):
            for b in range(a + 1, N + 1):
                A, B = frozenset(range(a)), frozenset(range(b))
                r = float(Fr(b - a, b)) * rscale     # rscale > 1 relaxes the range (control: the LP must go below)
                # variables: mu_T, w_{T,leaf}, t
                leaves, cost = [], []
                for ti, t in enumerate(T):
                    lv = {}
                    cq = []
                    for Y in truths:
                        path, q = leaf_and_cost(t, Y)
                        lv.setdefault(path, len(lv))
                        cq.append(q)
                    leaves.append(lv)
                    cost.append(cq)
                nT = len(T)
                woff = [nT]
                for lv in leaves:
                    woff.append(woff[-1] + len(lv))
                nv = woff[-1] + 1
                it = nv - 1
                A_eq, b_eq, A_ub, b_ub = [], [], [], []
                row = np.zeros(nv); row[:nT] = 1; A_eq.append(row); b_eq.append(1.0)
                for yi, Y in enumerate(truths):
                    row = np.zeros(nv)
                    for ti, t in enumerate(T):
                        path, _ = leaf_and_cost(t, Y)
                        row[woff[ti] + leaves[ti][path]] = 1
                    A_eq.append(row); b_eq.append(float(iou(B, Y) - iou(A, Y)))
                    row = np.zeros(nv)
                    for ti in range(nT):
                        row[ti] = cost[ti][yi]
                    row[it] = -1
                    A_ub.append(row); b_ub.append(0.0)
                for ti in range(nT):
                    for k in range(len(leaves[ti])):
                        for sgn in (1, -1):
                            row = np.zeros(nv); row[woff[ti] + k] = sgn; row[ti] = -r
                            A_ub.append(row); b_ub.append(0.0)
                c = np.zeros(nv); c[it] = 1
                bounds = [(0, None)] * nT + [(None, None)] * (nv - nT - 1) + [(0, None)]
                res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method='highs')
                f = float(formula(N, a, b))
                good = res.status == 0 and abs(res.fun - f) < 1e-7
                print('  part 2 N=%d a=%d b=%d: %d trees; LP optimum %.6f, formula %.6f %s' % (
                    N, a, b, nT, res.fun if res.status == 0 else float('nan'), f, '✅' if good else '⛔'))
                ok &= good
    return ok


def selftest():
    # the note's five-site example: N=5, A={1,2}, B={1,2,3} -> cost 2; table of expected outputs
    A, B = frozenset({1, 2}), frozenset({1, 2, 3})
    ex = {frozenset({1, 2}): Fr(-1, 3), frozenset({1, 2, 3}): Fr(1, 3), frozenset({1, 2, 4}): Fr(-1, 6), frozenset({3}): Fr(1, 3)}
    good = all(iou(B, Y) - iou(A, Y) == v for Y, v in ex.items()) and formula(5, 2, 3) == 2
    print('  ✅' if good else '  ⛔', "the note's five-site example (Δ table, cost 2)")
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, default=6)
    ap.add_argument('--lpmax', type=int, default=3)
    a = ap.parse_args()
    s = selftest()
    p1 = part1(a.nmax)
    p2 = part2(a.lpmax) if a.lpmax >= 2 else True
    print('IOU-QUERY-VERIFY', 'PASS' if (s and p1 and p2) else 'FAIL')
    sys.exit(0 if (s and p1 and p2) else 1)


if __name__ == '__main__':
    main()
