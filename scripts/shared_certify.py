#!/usr/bin/env python
"""Exact LP certificates for the shared-label minimax LP (prereg/predict_shared_followup.md, part 1).
LP (as shared_sample_verify.lp_min_cost): min z over randomized adaptive algorithms; knowledge states (0/1/2 = unknown),
q[σ,i] query mass, t[σ] stop mass, w[σ,S] signed output mass (|w| <= r_S t), flow conservation, unbiasedness per truth
and request, worst-case expected distinct queries <= z.
Certificate = an exactly feasible primal and an exactly feasible dual with equal objective (weak duality => optimum).
  python scripts/shared_certify.py selftest
  python scripts/shared_certify.py run --out results/shared_followup
"""
import argparse
import itertools
import json
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shared_sample_verify as sv  # noqa: E402


def build(N, A, reqs):
    states = list(itertools.product((0, 1, 2), repeat=N))
    sid = {s: n for n, s in enumerate(states)}
    nS, nr = len(states), len(reqs)
    cols, kind = {}, []

    def col(key, free=False):
        cols[key] = len(kind)
        kind.append('F' if free else 'P')
    for s in states:
        for i in range(N):
            if s[i] == 2:
                col(('q', sid[s], i))
    for n in range(nS):
        col(('t', n))
    for n in range(nS):
        for m in range(nr):
            col(('w', n, m), free=True)
    col(('z',))
    truths = [frozenset(i for i in range(N) if bits[i]) for bits in itertools.product((0, 1), repeat=N)]
    cons = {Y: [sid[s] for s in states if all(s[i] == 2 or s[i] == (1 if i in Y else 0) for i in range(N))] for Y in truths}
    eq, beq = [], []
    for s in states:
        n = sid[s]
        row = {cols[('t', n)]: Fr(1)}
        for i in range(N):
            if s[i] == 2:
                row[cols[('q', n, i)]] = row.get(cols[('q', n, i)], Fr(0)) + 1
            else:
                par = list(s)
                par[i] = 2
                key = cols[('q', sid[tuple(par)], i)]
                row[key] = row.get(key, Fr(0)) - 1
        eq.append(row)
        beq.append(Fr(1) if all(x == 2 for x in s) else Fr(0))
    for Y in truths:
        for m, (S, B, r) in enumerate(reqs):
            eq.append({cols[('w', n, m)]: Fr(1) for n in cons[Y]})
            beq.append(sv.J(B, Y) - sv.J(A, Y))
    ub, bub = [], []
    for Y in truths:
        row = {}
        for n in cons[Y]:
            known = sum(1 for x in states[n] if x != 2)
            if known:
                row[cols[('t', n)]] = Fr(known)
        row[cols[('z',)]] = Fr(-1)
        ub.append(row)
        bub.append(Fr(0))
    for n in range(nS):
        for m, (S, B, r) in enumerate(reqs):
            for sg in (1, -1):
                ub.append({cols[('w', n, m)]: Fr(sg), cols[('t', n)]: -Fr(r)})
                bub.append(Fr(0))
    c = [Fr(0)] * len(kind)
    c[cols[('z',)]] = Fr(1)
    return dict(states=states, sid=sid, cols=cols, kind=kind, eq=eq, beq=beq, ub=ub, bub=bub, c=c, truths=truths,
                cons=cons, nr=nr, reqs=reqs, N=N)


def solve_float(L):
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    nv = len(L['kind'])
    def mat(rows):
        M = lil_matrix((len(rows), nv))
        for r, row in enumerate(rows):
            for j, v in row.items():
                M[r, j] = float(v)
        return M.tocsr()
    bounds = [(0, None) if k == 'P' else (None, None) for k in L['kind']]
    res = linprog([float(x) for x in L['c']], A_ub=mat(L['ub']), b_ub=[float(x) for x in L['bub']], A_eq=mat(L['eq']),
                  b_eq=[float(x) for x in L['beq']], bounds=bounds, method='highs')
    if res.status != 0:
        raise SystemExit('LP status %d' % res.status)
    return res


def rat(x, den):
    return Fr(float(x)).limit_denominator(den)


def certify_dual(L, res, den):
    """Exact dual: y (equalities, free), u (<= rows, u <= 0). Free primal columns need c - A^T(y,u) = 0 exactly; we fix
    each output column's pair of range multipliers from that equation. Returns (ok, value, message)."""
    y = [rat(v, den) for v in res.eqlin.marginals]
    u = [min(Fr(0), rat(v, den)) for v in res.ineqlin.marginals]
    nv = len(L['kind'])
    cols = L['cols']
    # contributions of equality rows to every column
    gcol = [Fr(0)] * nv
    for r, row in enumerate(L['eq']):
        if y[r]:
            for j, v in row.items():
                gcol[j] += v * y[r]
    # repair the range multipliers of every w column: d_w = -g - u+ + u- = 0
    nT = len(L['truths'])
    ridx = {}
    k = nT
    for n in range(len(L['states'])):
        for m in range(L['nr']):
            ridx[(n, m)] = (k, k + 1)
            k += 2
    for (n, m), (ip, im) in ridx.items():
        g = gcol[cols[('w', n, m)]]
        up = min(Fr(0), -g)
        u[ip], u[im] = up, up + g
    # reduced costs
    d = list(L['c'])
    for j in range(nv):
        d[j] -= gcol[j]
    for r, row in enumerate(L['ub']):
        if u[r]:
            for j, v in row.items():
                d[j] -= v * u[r]
    bad = [j for j in range(nv) if (L['kind'][j] == 'P' and d[j] < 0) or (L['kind'][j] == 'F' and d[j] != 0)]
    if any(x > 0 for x in u):
        return False, None, 'u > 0'
    val = sum(b * v for b, v in zip(L['beq'], y)) + sum(b * v for b, v in zip(L['bub'], u))
    if bad:
        return False, val, '%d reduced costs violate (min %s)' % (len(bad), min(d[j] for j in bad if L['kind'][j] == 'P') if any(L['kind'][j] == 'P' for j in bad) else 'free')
    return True, val, 'dual feasible'


def certify_primal(L, res, den):
    """Exact primal: q rationalised; t from the flow equations; z = max cost; w solved exactly per request on the
    stopping states (basis chosen by slack), nonbasic w fixed to rationalised values; all bounds checked exactly."""
    cols, states, sid = L['cols'], L['states'], L['sid']
    x = res.x
    N = L['N']
    q = {}
    for key, j in cols.items():
        if key[0] == 'q':
            q[(key[1], key[2])] = max(Fr(0), rat(x[j], den))
    nS = len(states)
    inflow = [Fr(0)] * nS
    order = sorted(range(nS), key=lambda n: sum(1 for v in states[n] if v != 2))
    t = [Fr(0)] * nS
    for n in order:
        s = states[n]
        if all(v == 2 for v in s):
            inflow[n] = Fr(1)
        else:
            inflow[n] = sum(q.get((sid[tuple(s[:i] + (2,) + s[i + 1:])], i), Fr(0)) for i in range(N) if s[i] != 2)
        out = sum(q.get((n, i), Fr(0)) for i in range(N) if s[i] == 2)
        if out > inflow[n]:                                  # scale the outgoing queries down to the inflow
            sc = inflow[n] / out if out else Fr(0)
            for i in range(N):
                if s[i] == 2 and (n, i) in q:
                    q[(n, i)] *= sc
            out = inflow[n]
        t[n] = inflow[n] - out
    costs = [sum(t[n] * sum(1 for v in states[n] if v != 2) for n in L['cons'][Y]) for Y in L['truths']]
    z = max(costs)
    # outputs
    for m, (S, B, r) in enumerate(L['reqs']):
        sup = [n for n in range(nS) if t[n] > 0]
        wf = {n: rat(x[cols[('w', n, m)]], den) for n in sup}
        slack = {n: float(r * t[n] - abs(wf[n])) for n in sup}
        rows = [[Fr(1) if n in L['cons'][Y] else Fr(0) for n in sup] for Y in L['truths']]
        rhs = [sv.J(B, Y) - sv.J(A_of(L), Y) for Y in L['truths']]
        colorder = sorted(range(len(sup)), key=lambda c: -slack[sup[c]])
        basis, M, b = gauss_basis(rows, rhs, colorder)
        if basis is None:
            return False, None, 'request %d: unbiasedness system inconsistent on the support' % m
        w = {sup[c]: wf[sup[c]] for c in range(len(sup))}
        # solve for basic columns given nonbasic values
        sol = solve_basic(M, b, basis, [w[sup[c]] for c in range(len(sup))])
        for c, v in sol.items():
            w[sup[c]] = v
        for Y, rh in zip(L['truths'], rhs):
            if sum(w[n] for n in sup if n in L['cons'][Y]) != rh:
                return False, None, 'request %d: unbiasedness not exact' % m
        if any(abs(w[n]) > r * t[n] for n in sup):
            return False, None, 'request %d: range bound violated after the exact solve' % m
    return True, z, 'primal feasible'


def A_of(L):
    return L['A']


def gauss_basis(rows, rhs, colorder):
    """Row-reduce [rows | rhs] choosing pivots in colorder. Returns (pivot columns, reduced matrix, rhs) or None."""
    M = [list(r) for r in rows]
    b = list(rhs)
    piv = []
    r0 = 0
    for c in colorder:
        p = next((r for r in range(r0, len(M)) if M[r][c] != 0), None)
        if p is None:
            continue
        M[r0], M[p] = M[p], M[r0]
        b[r0], b[p] = b[p], b[r0]
        inv = 1 / M[r0][c]
        M[r0] = [v * inv for v in M[r0]]
        b[r0] *= inv
        for r in range(len(M)):
            if r != r0 and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * bb for a, bb in zip(M[r], M[r0])]
                b[r] -= f * b[r0]
        piv.append(c)
        r0 += 1
        if r0 == len(M):
            break
    if any(b[r] != 0 for r in range(r0, len(M))):
        return None, None, None
    return piv, M[:r0], b[:r0]


def solve_basic(M, b, basis, vals):
    """M in reduced row echelon form on the basis columns: basic = b - sum over nonbasic of M * value."""
    nb = set(basis)
    out = {}
    for r, c in enumerate(basis):
        out[c] = b[r] - sum(M[r][j] * vals[j] for j in range(len(vals)) if j not in nb and M[r][j] != 0)
    return out


def certify(N, A, reqs, target):
    L = build(N, A, reqs)
    L['A'] = A
    res = solve_float(L)
    out = dict(float_opt=float(res.fun), target=str(target))
    for den in (10 ** 6, 10 ** 9):
        okd, vd, md = certify_dual(L, res, den)
        okp, vp, mp_ = certify_primal(L, res, den)
        out.update(den=den, dual=md, primal=mp_, dual_value=str(vd), primal_value=str(vp))
        if okd and okp and vd == vp:
            out.update(certified=True, value=str(vd), equals_target=(vd == target))
            return out
    out.update(certified=False)
    return out


def cases():
    F = sv.Fr
    out = []
    A, D = sv.instance(3, 1, [1])
    out.append(('single edit N=3 a=1 d=1', 3, A, sv.requests(A, D, 'all'), sv.C1(3, 1, 1)))
    for N, a, d, k in [(4, 1, 1, 2), (4, 1, 1, 3), (5, 2, 1, 2)]:
        A, D = sv.instance(N, a, [d] * k)
        out.append(('equal groups N=%d a=%d d=%d k=%d' % (N, a, d, k), N, A, sv.requests(A, D, 'all'), sv.Ck(N, a, d, k)))
    A, D = sv.instance(5, 1, [1, 2])
    reqs = sv.requests(A, D, 'all')
    out.append(('unequal groups N=5 a=1 sizes 1,2', 5, A, reqs, sv.sens_bound(5, A, reqs)[0]))
    A = frozenset({0, 1})
    reqs = [(p, A | set(p), F(2, 4)) for p in itertools.combinations([2, 3, 4], 2)]
    out.append(('overlap triangle N=5 a=2', 5, A, reqs, F(5, 2)))
    return out


def cmd_run(a):
    outd = Path(a.out)
    outd.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, N, A, reqs, target in cases():
        r = certify(N, A, reqs, Fr(target))
        r['case'] = name
        rows.append(r)
        print('%-40s certified %s  value %s  target %s  (%s; %s)' % (name, r.get('certified'), r.get('value'), r['target'],
                                                                     r['dual'], r['primal']), flush=True)
    ok = all(r.get('certified') and r.get('equals_target') for r in rows)
    (outd / 'certificates.json').write_text(json.dumps(dict(rows=rows, C1=ok), indent=1))
    L = ['# Exact LP certificates (part 1 of `prereg/predict_shared_followup.md`)', '',
         'Generated by `scripts/shared_certify.py`. A certificate is an exactly feasible primal and an exactly feasible dual '
         'with equal objective, so the value is the exact minimax optimum over all randomized adaptive algorithms.', '',
         '| case | certified | exact value | formula / bound | equal |', '|---|---|---|---|---|']
    for r in rows:
        L.append('| %s | %s | %s | %s | %s |' % (r['case'], '✅' if r.get('certified') else '⛔ (%s; %s)' % (r['dual'], r['primal']),
                                                 r.get('value', '—'), r['target'], '✅' if r.get('equals_target') else '—'))
    L += ['', '**C1 %s**' % ('✅' if ok else '⛔')]
    (outd / 'CERTIFICATES.md').write_text('\n'.join(L) + '\n')
    print('C1', 'PASS' if ok else 'FAIL')


def selftest(_a):
    ok = []

    def check(c, m):
        ok.append(bool(c))
        print(('  ✅ ' if c else '  ⛔ ') + m)
    A, D = sv.instance(2, 1, [1])
    reqs = sv.requests(A, D, 'all')
    r = certify(2, A, reqs, Fr(sv.C1(2, 1, 1)))
    check(r.get('certified') and r.get('equals_target'), 'N=2 single edit certified at 3/2 (%s)' % r.get('value'))
    # mutation: a wrong dual (scaled) must fail the exact check, and a wrong target must not be "equal"
    L = build(2, A, reqs)
    L['A'] = A
    res = solve_float(L)
    res.eqlin.marginals = res.eqlin.marginals * 1.5
    okd, vd, _ = certify_dual(L, res, 10 ** 6)
    check(not (okd and vd == Fr(3, 2)), 'mutation: a scaled dual is not a certificate of 3/2')
    r2 = certify(2, A, reqs, Fr(7, 5))
    check(not r2.get('equals_target'), 'mutation: a wrong target is not reported as equal')
    # gauss basis on a tiny consistent / inconsistent system
    piv, M, b = gauss_basis([[Fr(1), Fr(1)], [Fr(1), Fr(0)]], [Fr(3), Fr(1)], [0, 1])
    check(piv is not None and solve_basic(M, b, piv, [Fr(0), Fr(0)]) == {0: Fr(1), 1: Fr(2)}, 'exact basis solve')
    piv, _, _ = gauss_basis([[Fr(1)], [Fr(1)]], [Fr(1), Fr(2)], [0])
    check(piv is None, 'inconsistent system detected')
    print('SHARED-CERTIFY-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_run(a)


if __name__ == '__main__':
    main()
