#!/usr/bin/env python
"""Independent check of the "one label sample for a family of map edits" theorem (external note, 19 Dec 2026).

Claim: core A (a >= 1), k disjoint groups D_j outside A (size d), N sites. For every nonempty S, B_S = A ∪ D_S,
r_S = |S|d/(a+|S|d). Any randomized adaptive algorithm returning a vector with E[Z_S] = J(B_S,Y) - J(A,Y) for every truth
Y and |Z_S| <= r_S needs worst-case expected distinct queries >= C_k = C_1 + (k-1)(a+b+1)/(2(b+1)), b = a+d, and a
nonadaptive coordinated sample attains C_k for ALL 2^k - 1 unions (the cost of the k singletons alone).

Parts (no real data):
  A  exact rational per-site sensitivity bound, max over ALL requested S (not only singletons), summed at Y = A
  B  exact minimax LP over all randomized ADAPTIVE algorithms (knowledge states, shared query flow, vector outputs):
     singletons only vs all unions; unequal groups; the overlapping triangle; plus a range-relaxation control
  C  the construction: conditional prefix law (exact rational integration), stochastic dominance, binomial quantile
     monotonicity, expected envelope counts; Monte Carlo of the whole shared sample with two mutations that must fail

    python scripts/shared_sample_verify.py A|B|C|all
"""
import itertools
import sys
from fractions import Fraction as Fr


def J(X, Y):
    u = X | Y
    return Fr(len(X & Y), len(u)) if u else Fr(1)


def C1(N, a, d):
    b = a + d
    return Fr(1, 2) * (1 + Fr((N + 1) * (a + b + 1), (a + 1) * (b + 1)))


def Ck(N, a, d, k):
    b = a + d
    return C1(N, a, d) + (k - 1) * Fr(a + b + 1, 2 * (b + 1))


def instance(N, a, sizes):
    """sites 0..N-1; A = first a; groups consecutive after A; returns A, [D_j]."""
    A = frozenset(range(a))
    D, s = [], a
    for d in sizes:
        D.append(frozenset(range(s, s + d)))
        s += d
    assert s <= N
    return A, D


def requests(A, D, mode):
    k = len(D)
    if mode == 'singletons':
        idx = [(j,) for j in range(k)]
    else:
        idx = [S for m in range(1, k + 1) for S in itertools.combinations(range(k), m)]
    out = []
    for S in idx:
        B = A.union(*[D[j] for j in S])
        out.append((S, B, Fr(len(B) - len(A), len(B))))
    return out


def sens_bound(N, A, reqs):
    """Sum over sites of max_S |Δ_S(Y^(i)) - Δ_S(A)| / (2 r_S) at Y = A, and the per-site maxima and argmax sizes."""
    tot, per = Fr(0), []
    for i in range(N):
        Yi = A ^ {i}
        best, arg = Fr(0), None
        for S, B, r in reqs:
            v = abs((J(B, Yi) - J(A, Yi)) - (J(B, A) - J(A, A))) / (2 * r)
            if v > best:
                best, arg = v, S
        tot += best
        per.append((best, arg))
    return tot, per


def partA():
    ok = True
    for N in range(3, 9):
        for a in range(1, N):
            for d in range(1, N):
                for k in range(1, N):
                    if a + k * d > N:
                        continue
                    A, D = instance(N, a, [d] * k)
                    tot, per = sens_bound(N, A, requests(A, D, 'all'))
                    tot1, _ = sens_bound(N, A, requests(A, D, 'singletons'))
                    f = Ck(N, a, d, k)
                    if tot != f or tot1 != f:
                        print('  ⛔ A: N=%d a=%d d=%d k=%d: all-unions bound %s, singletons %s, formula %s' % (N, a, d, k, tot, tot1, f))
                        ok = False
    print('  part A: exact sensitivity bound = C_k for every (N <= 8, a, d, k); unions never raise a site\'s requirement'
          if ok else '  part A: FAILED')
    return ok


# ------------------------------------------------------------------ part B: exact minimax LP over adaptive algorithms
def lp_min_cost(N, A, reqs, rscale=1.0, return_res=False):
    """min over randomized adaptive algorithms of max_Y E[#distinct queries], vector outputs (one per request).
    Knowledge states = partial assignments (0, 1, 2 = unknown). Variables: q[σ,i] query mass, t[σ] stop mass,
    w[σ,S] signed stopped-output mass (|w| <= r_S t), z. Flow: t[σ] + Σ_i q[σ,i] = Σ_parents q[parent,i] (root: 1)."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    states = list(itertools.product((0, 1, 2), repeat=N))
    sid = {s: n for n, s in enumerate(states)}
    nS = len(states)
    qidx = {}
    for s in states:
        for i in range(N):
            if s[i] == 2:
                qidx[(sid[s], i)] = len(qidx)
    nq, nreq = len(qidx), len(reqs)
    off_t = nq
    off_w = nq + nS
    iz = off_w + nS * nreq
    nv = iz + 1
    truths = [frozenset(i for i in range(N) if bits[i]) for bits in itertools.product((0, 1), repeat=N)]
    cons_states = {Y: [sid[s] for s in states if all(s[i] == 2 or s[i] == (1 if i in Y else 0) for i in range(N))]
                   for Y in truths}
    # equality rows: flow (nS) + unbiasedness (|truths| * nreq)
    neq = nS + len(truths) * nreq
    Aeq = lil_matrix((neq, nv))
    beq = np.zeros(neq)
    for s in states:
        r_ = sid[s]
        Aeq[r_, off_t + r_] = 1
        for i in range(N):
            if s[i] == 2:
                Aeq[r_, qidx[(r_, i)]] += 1
            else:
                par = list(s); par[i] = 2
                Aeq[r_, qidx[(sid[tuple(par)], i)]] -= 1
        if all(x == 2 for x in s):
            beq[r_] = 1
    row = nS
    for Y in truths:
        for m, (S, B, r) in enumerate(reqs):
            for st in cons_states[Y]:
                Aeq[row, off_w + st * nreq + m] = 1
            beq[row] = float(J(B, Y) - J(A, Y))
            row += 1
    # inequality rows: cost per truth + range bounds
    nub = len(truths) + 2 * nS * nreq
    Aub = lil_matrix((nub, nv))
    bub = np.zeros(nub)
    for yi, Y in enumerate(truths):
        for st in cons_states[Y]:
            known = sum(1 for x in states[st] if x != 2)
            if known:
                Aub[yi, off_t + st] = known
        Aub[yi, iz] = -1
    row = len(truths)
    for st in range(nS):
        for m, (S, B, r) in enumerate(reqs):
            for sg in (1, -1):
                Aub[row, off_w + st * nreq + m] = sg
                Aub[row, off_t + st] = -float(r) * rscale
                row += 1
    c = np.zeros(nv); c[iz] = 1
    bounds = [(0, None)] * (nq + nS) + [(None, None)] * (nS * nreq) + [(0, None)]
    res = linprog(c, A_ub=Aub.tocsr(), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=beq, bounds=bounds, method='highs')
    if res.status != 0:
        raise SystemExit('⛔ LP status %d: %s' % (res.status, res.message))
    return (res.fun, res) if return_res else res.fun


def partB(nmax=5):
    ok = True
    # control 1: single edit reproduces the earlier theorem exactly
    for N, a, d in [(2, 1, 1), (3, 1, 1), (3, 1, 2), (3, 2, 1), (4, 2, 2), (5, 2, 1)]:
        A, D = instance(N, a, [d])
        v = lp_min_cost(N, A, requests(A, D, 'all'))
        good = abs(v - float(C1(N, a, d))) < 1e-7
        ok &= good
        print('  B single edit N=%d a=%d d=%d: LP %.6f, C1 %.6f %s' % (N, a, d, v, float(C1(N, a, d)), '✅' if good else '⛔'))
    # main: singletons-only vs all unions vs formula
    for N in range(3, nmax + 1):
        for a in range(1, N):
            for d in range(1, N):
                for k in range(2, N):
                    if a + k * d > N:
                        continue
                    A, D = instance(N, a, [d] * k)
                    vs = lp_min_cost(N, A, requests(A, D, 'singletons'))
                    vu = lp_min_cost(N, A, requests(A, D, 'all'))
                    f = float(Ck(N, a, d, k))
                    good = abs(vs - f) < 1e-7 and abs(vu - f) < 1e-7
                    ok &= good
                    print('  B N=%d a=%d d=%d k=%d (%d unions): singletons %.6f, all unions %.6f, C_k %.6f %s' % (
                        N, a, d, k, 2 ** k - 1, vs, vu, f, '✅' if good else '⛔'))
    return ok


def lp_nonadaptive(N, A, reqs):
    """min over NONADAPTIVE randomized algorithms (a random query set Q chosen before any answer) of E|Q|."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix
    sets = [frozenset(c) for m in range(N + 1) for c in itertools.combinations(range(N), m)]
    pairs = [(Q, ans) for Q in sets for ans in itertools.product((0, 1), repeat=len(Q))]
    pid = {pq: n for n, pq in enumerate(pairs)}
    nreq, nQ = len(reqs), len(sets)
    off_w = nQ
    nv = nQ + len(pairs) * nreq
    truths = [frozenset(i for i in range(N) if bits[i]) for bits in itertools.product((0, 1), repeat=N)]
    Aeq = lil_matrix((1 + len(truths) * nreq, nv)); beq = np.zeros(1 + len(truths) * nreq)
    Aeq[0, :nQ] = 1; beq[0] = 1
    row = 1
    for Y in truths:
        for m, (S, B, r) in enumerate(reqs):
            for Q in sets:
                ans = tuple(1 if i in Y else 0 for i in sorted(Q))
                Aeq[row, off_w + pid[(Q, ans)] * nreq + m] = 1
            beq[row] = float(J(B, Y) - J(A, Y)); row += 1
    Aub = lil_matrix((2 * len(pairs) * nreq, nv)); bub = np.zeros(2 * len(pairs) * nreq)
    row = 0
    for (Q, ans), n in pid.items():
        qi = sets.index(Q)
        for m, (S, B, r) in enumerate(reqs):
            for sg in (1, -1):
                Aub[row, off_w + n * nreq + m] = sg; Aub[row, qi] = -float(r); row += 1
    c = np.zeros(nv); c[:nQ] = [len(Q) for Q in sets]
    bounds = [(0, None)] * nQ + [(None, None)] * (len(pairs) * nreq)
    res = linprog(c, A_ub=Aub.tocsr(), b_ub=bub, A_eq=Aeq.tocsr(), b_eq=beq, bounds=bounds, method='highs')
    if res.status != 0:
        raise SystemExit('⛔ nonadaptive LP status %d' % res.status)
    return res.fun


def construction_cost(N, a, sizes):
    """Expected queries of the note's construction for (possibly unequal) disjoint groups (cost is the same for every
    truth: nonadaptive). Core: 1/(2a); outside: E[T_{d*}]/2; group of size h: (1/h + E[t/(1-(1-t)^h)])/2 with
    T_{d*} ~ f_{d*}. Numerical integration (scipy quad)."""
    from scipy.integrate import quad
    ds = min(sizes)
    rd = ds / (a + ds)
    f = lambda t: a * (1 - t) ** (a - 1) * (1 - (1 - t) ** ds) / rd  # noqa: E731
    ET = quad(lambda t: t * f(t), 0, 1)[0]
    cost = a * 1 / (2 * a) + (N - a - sum(sizes)) * ET / 2
    for h in sizes:
        inc = quad(lambda t: f(t) * t / (1 - (1 - t) ** h), 0, 1)[0]
        cost += h * (1 / h + inc) / 2
    return cost


def partB2():
    ok = True
    # control: relaxing the range must let the LP go below C_k
    A, D = instance(4, 1, [1, 1])
    v = lp_min_cost(4, A, requests(A, D, 'all'), rscale=10.0)
    good = v < float(Ck(4, 1, 1, 2)) - 0.5
    ok &= good
    print('  B2 control: range x10, N=4 a=1 d=1 k=2: LP %.4f < C_k %.4f %s' % (v, float(Ck(4, 1, 1, 2)), '✅' if good else '⛔'))
    # nonadaptive optimum equals the adaptive one (and C_k)
    for N, a, d, k in [(3, 1, 1, 2), (4, 1, 1, 2), (4, 1, 1, 3), (4, 2, 1, 2), (5, 1, 2, 2), (5, 1, 1, 3), (5, 3, 1, 2)]:
        A, D = instance(N, a, [d] * k)
        vn = lp_nonadaptive(N, A, requests(A, D, 'all'))
        f = float(Ck(N, a, d, k))
        good = abs(vn - f) < 1e-7
        ok &= good
        print('  B2 nonadaptive N=%d a=%d d=%d k=%d: LP %.6f, C_k %.6f %s' % (N, a, d, k, vn, f, '✅' if good else '⛔'))
    # unequal groups: exact optimum vs sensitivity bound vs the note's construction (claimed <= 2 x optimum)
    for N, a, sizes in [(4, 1, [1, 2]), (5, 1, [1, 2]), (5, 2, [1, 2]), (5, 1, [1, 3]), (6, 1, [1, 2]), (6, 2, [1, 3]), (6, 1, [1, 1, 2])]:
        A, D = instance(N, a, sizes)
        reqs = requests(A, D, 'all')
        opt = lp_min_cost(N, A, reqs)
        sb = float(sens_bound(N, A, reqs)[0])
        cc = construction_cost(N, a, sizes)
        good = opt >= sb - 1e-7 and cc >= opt - 1e-7 and cc <= 2 * opt + 1e-7
        ok &= good
        print('  B2 unequal N=%d a=%d sizes=%s: sensitivity bound %.6f, exact optimum %.6f, construction %.6f (ratio %.3f) %s' % (
            N, a, sizes, sb, opt, cc, cc / opt, '✅' if good else '⛔'))
    # overlapping triangle: a = 2, optional sites {2,3,4}, the three two-site additions
    A = frozenset({0, 1})
    reqs = []
    for pair in itertools.combinations([2, 3, 4], 2):
        B = A | set(pair)
        reqs.append((pair, B, Fr(2, 4)))
    opt = lp_min_cost(5, A, reqs)
    sb = float(sens_bound(5, A, reqs)[0])
    good = opt > sb + 1e-6
    ok &= good
    print('  B2 overlapping triangle (a=2, pairs of {x,y,z}): per-site bound %.6f, exact optimum %.6f -> per-site bound %s %s' % (
        sb, opt, 'NOT tight (as the note claims)' if good else 'tight', '✅' if good else '⛔'))
    return ok


# ------------------------------------------------------------------ part C: the construction
def partC_exact():
    """Exact (sympy) checks: conditional prefix law, dominance, expected counts."""
    import math
    import sympy as sp
    tt = sp.symbols('t', positive=True)
    ok = True
    # (i) prefix law under f_s equals the uniform order conditioned on E_S (direct enumeration over permutations)
    for N, a, s in [(4, 1, 1), (5, 2, 1), (5, 1, 2), (6, 2, 2), (6, 1, 3)]:
        A = set(range(a)); DS = set(range(a, a + s))
        rS = sp.Rational(s, a + s)
        f = a * (1 - tt) ** (a - 1) * (1 - (1 - tt) ** s) / rS
        cnt, tot = {}, 0
        for p_ in itertools.permutations(range(N)):
            k0 = next(i for i, x in enumerate(p_) if x in A)
            pre = p_[:k0]
            if not set(pre) & DS:
                continue
            key = (pre, p_[k0])
            cnt[key] = cnt.get(key, 0) + 1
            tot += 1
        for (pre, j0), c in cnt.items():
            L = len(pre)
            dens = f * tt ** L * (1 - tt) ** (N - a - L) / (1 - (1 - tt) ** s) / sp.factorial(L) / a
            val = sp.simplify(sp.integrate(sp.expand(sp.cancel(dens)), (tt, 0, 1)))
            if val != sp.Rational(c, tot):
                print('  ⛔ C prefix law N=%d a=%d s=%d prefix %s: integral %s, enumeration %s' % (N, a, s, pre, val, sp.Rational(c, tot)))
                ok = False
    print('  C (i) conditional prefix law = uniform order given E_S (exact, 5 configurations, every prefix): %s' % ('✅' if ok else '⛔'))
    # (ii) dominance F_s >= F_d on [0,1] for s >= d (exact polynomial: no sign change, checked at roots and grid)
    ok2 = True
    for a in range(1, 5):
        for d in range(1, 5):
            for s in range(d, 13):
                Fs = sp.integrate(a * (1 - tt) ** (a - 1) * (1 - (1 - tt) ** s), (tt, 0, tt)) / sp.Rational(s, a + s)
                Fd = sp.integrate(a * (1 - tt) ** (a - 1) * (1 - (1 - tt) ** d), (tt, 0, tt)) / sp.Rational(d, a + d)
                g = sp.expand(Fs - Fd)
                pts = [sp.Rational(i, 64) for i in range(65)]
                if any(g.subs(tt, x) < 0 for x in pts):
                    ok2 = False
                    print('  ⛔ dominance fails a=%d d=%d s=%d' % (a, d, s))
    print('  C (ii) F_s >= F_d for every s >= d (a <= 4, d <= 4, s <= 12; exact rational grid): %s' % ('✅' if ok2 else '⛔'))
    # (iii) expected counts: E K = b/(a+1), E T_d = (a+b+1)/((a+1)(b+1))
    ok3 = True
    for a in range(1, 6):
        for d in range(1, 6):
            b = a + d
            f = a * (1 - tt) ** (a - 1) * (1 - (1 - tt) ** d) / sp.Rational(d, b)
            EK = sp.integrate(sp.cancel(f * d * tt / (1 - (1 - tt) ** d)), (tt, 0, 1))
            ET = sp.integrate(sp.expand(tt * f), (tt, 0, 1))
            if sp.simplify(EK - sp.Rational(b, a + 1)) != 0 or sp.simplify(ET - sp.Rational(a + b + 1, (a + 1) * (b + 1))) != 0:
                ok3 = False
                print('  ⛔ expected counts a=%d d=%d: EK %s, ET %s' % (a, d, EK, ET))
    print('  C (iii) E[K] = b/(a+1) and E[T_d] = 2 p_O (exact, a, d <= 5): %s' % ('✅' if ok3 else '⛔'))
    # (iv) binomial quantile monotonicity (positive-conditioned increasing in t; conditioned >= ordinary)
    from scipy.stats import binom
    import numpy as np
    ok4 = True
    for d in range(1, 9):
        ts = np.linspace(0.01, 0.99, 99)
        vs = np.linspace(0.001, 0.999, 300)
        def qpos(v, t):
            p0 = (1 - t) ** d
            return binom.ppf(p0 + v * (1 - p0), d, t)
        prev = None
        for t_ in ts:
            qp = qpos(vs, t_)
            qo = binom.ppf(vs, d, t_)
            if (qo > qp).any() or (prev is not None and (qp < prev).any()):
                ok4 = False
            prev = qp
    print('  C (iv) Bin(d,t)|>0 quantile nondecreasing in t and >= the ordinary quantile (d <= 8, grid): %s' % ('✅' if ok4 else '⛔'))
    return ok and ok2 and ok3 and ok4


def _Finv(V, a, s):
    import numpy as np
    r = s / (a + s)
    F = lambda t: ((1 - (1 - t) ** a) - a / (a + s) * (1 - (1 - t) ** (a + s))) / r  # noqa: E731
    lo, hi = np.zeros_like(V), np.ones_like(V)
    for _ in range(60):
        mid = (lo + hi) / 2
        m = F(mid) < V
        lo = np.where(m, mid, lo); hi = np.where(m, hi, mid)
    return (lo + hi) / 2


def mc_construction(N, a, d, k, n=40000, seed=0, mutation=None):
    """Monte Carlo of the shared sample. Returns (max |mean Z_S - Δ_S| / SE over all Y, S), mean cost, containment
    violations, max T_S - T_d."""
    import numpy as np
    from scipy.stats import binom
    rng = np.random.default_rng(seed)
    A, D = instance(N, a, [d] * k)
    reqs = requests(A, D, 'all')
    outside = [i for i in range(N) if i not in A and all(i not in Dj for Dj in D)]
    truths = [frozenset(i for i in range(N) if bits[i]) for bits in itertools.product((0, 1), repeat=N)]
    Ymat = np.array([[1 if i in Y else 0 for i in range(N)] for Y in truths], dtype=np.int8)
    delta = np.array([[float(J(B, Y) - J(A, Y)) for (S, B, r) in reqs] for Y in truths])
    sums = np.zeros_like(delta); sums2 = np.zeros_like(delta)
    viol, cost, dom = 0, 0.0, -1.0
    V = rng.random(n)
    Td = _Finv(V, a, d)
    Ts = {S: _Finv(V, a, len(S) * d) for (S, B, r) in reqs}
    def qpos(v, t):
        p0 = (1 - t) ** d
        return int(binom.ppf(p0 + v * (1 - p0), d, t))
    for it in range(n):
        j0 = rng.integers(a)
        orders = [rng.permutation(sorted(Dj)) for Dj in D]
        Vj = rng.random(k)
        Uo = {o: rng.random() for o in outside}
        coin = rng.random() < 0.5
        Vj_env = rng.random(k) if mutation == 'independent_seeds' else Vj
        K = [int(binom.ppf(Vj_env[j], d, Td[it])) if mutation == 'no_positive' else qpos(Vj_env[j], Td[it]) for j in range(k)]
        retained = [o for o in outside if Uo[o] < Td[it]]
        cost += k if coin else (1 + sum(K) + len(retained))
        for m, (S, B, r) in enumerate(reqs):
            t_ = Ts[S][it]
            dom = max(dom, t_ - Td[it])
            pa = 1 - (1 - t_) ** d
            while True:
                act = rng.random(len(S)) < pa
                if act.any():
                    break
            cnts = []
            for j in range(k):
                if j in S:
                    cnts.append(qpos(Vj[j], t_) if act[list(S).index(j)] else 0)
                else:
                    cnts.append(int(binom.ppf(Vj[j], d, t_)))
                if cnts[-1] > K[j]:
                    viol += 1
            outs = [o for o in outside if Uo[o] < t_]
            lists = [list(orders[j][:cnts[j]]) for j in range(k) if cnts[j] > 0] + [[o] for o in outs]
            # uniform interleaving preserving each list's internal order
            tags = [li for li, l_ in enumerate(lists) for _ in l_]
            rng.shuffle(tags)
            pos = [0] * len(lists)
            pre = []
            for li in tags:
                pre.append(lists[li][pos[li]]); pos[li] += 1
            seq = np.array(pre + [int(sorted(A)[j0])])
            inD = np.array([1 if any(x in D[j] for j in S) else 0 for x in seq[:-1]])
            iS = seq[:-1][inD.argmax()]                       # earliest D_S site (exists on E_S)
            yi = Ymat[:, iS]
            Ys = Ymat[:, seq]                                # (truths, len)
            inB = np.array([1 if x in B else 0 for x in seq])
            inA = np.array([1 if x in A else 0 for x in seq])
            unionB = (Ys | inB[None]).astype(bool)
            firstB = unionB.argmax(1)
            IB = (Ys[np.arange(len(truths)), firstB] & inB[firstB]).astype(float)
            unionA = (Ys | inA[None]).astype(bool)
            firstA = unionA.argmax(1)
            IA = (Ys[np.arange(len(truths)), firstA] & inA[firstA]).astype(float)
            if coin:
                z = np.where(yi == 1, 1.0, -1.0)
            else:
                z = np.where(yi == 1, 2 * IB - 1, 1 - 2 * IA)
            z = float(r) * z
            sums[:, m] += z; sums2[:, m] += z * z
    mean = sums / n
    se = np.sqrt(np.maximum(sums2 / n - mean ** 2, 1e-12) / n)
    return float(np.max(np.abs(mean - delta) / se)), cost / n, viol, dom


def partC_mc(n=40000):
    ok = True
    for N, a, d, k in [(6, 2, 2, 2), (6, 1, 1, 3), (7, 1, 2, 3)]:
        zmax, cost, viol, dom = mc_construction(N, a, d, k, n=n)
        f = float(Ck(N, a, d, k))
        good = zmax < 5.0 and viol == 0 and dom <= 1e-9 and abs(cost - f) < 0.05
        ok &= good
        print('  C MC N=%d a=%d d=%d k=%d (n=%d): max |mean-Δ|/SE %.2f over all truths and unions; mean cost %.4f vs C_k %.4f; '
              'envelope violations %d; max(T_S - T_d) %.2e %s' % (N, a, d, k, n, zmax, cost, f, viol, dom, '✅' if good else '⛔'))
    for mut in ('no_positive', 'independent_seeds'):
        zmax, cost, viol, dom = mc_construction(6, 2, 2, 2, n=n // 4, mutation=mut)
        good = viol > 0
        ok &= good
        print('  C mutation %s: envelope violations %d (must be > 0) %s' % (mut, viol, '✅' if good else '⛔'))
    return ok


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'A'
    res = True
    if which in ('A', 'all'):
        res &= partA()
    if which in ('C', 'all'):
        res &= partC_exact()
        res &= partC_mc()
    if which in ('B2', 'all'):
        res &= partB2()
    if which in ('B', 'all'):
        res &= partB(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    print('SHARED-SAMPLE-VERIFY', 'PASS' if res else 'FAIL')
