#!/usr/bin/env python
"""Paper 2 Stage 0b (prereg/predict_shared_stage0.md): fixed-budget estimation and selection of map revisions.
Designs at equal distinct labels m: SH (the shared-sample construction, repeated, answers cached), SRS, STR-pi
(stratified with the theorem's per-site requirements as allocation), MA (model-assisted: Neyman allocation from scores,
difference estimator). Synthetic truths, site level, fixed Y.
  python scripts/shared_budget.py selftest
  python scripts/shared_budget.py gate            # G-sim (unbiasedness, cost = C_k)
  python scripts/shared_budget.py run --out results/shared_stage0 [--reps 400 --workers 16]
"""
import argparse
import itertools
import json
import os
import sys
from fractions import Fraction as Fr
from pathlib import Path

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
N = 100_000
BUDGETS = (100, 500, 1000)
PREC = (0.1, 0.3, 0.5, 0.7, 0.9)
PREC_A, MISS_O = 0.8, 0.01
KAPPA = dict(weak=50.0, informative=1.0)     # Beta concentration of the calibrated scores


# ------------------------------------------------------------------ scenario
class Scenario:
    def __init__(self, a, k, variant, seed):
        self.a, self.k, self.variant, self.seed = a, k, variant, seed
        self.d = a // (2 * k)
        rng = np.random.default_rng(1000 + seed)
        self.prec = rng.choice(PREC, size=k)
        self.nO = N - a - k * self.d
        kap = KAPPA[variant]
        rates = [PREC_A] + list(self.prec) + [MISS_O]
        sizes = [a] + [self.d] * k + [self.nO]
        self.q, self.y = [], []                # per stratum: scores and truths (positives first after sorting)
        for p, n in zip(rates, sizes):
            q = rng.beta(p * kap, (1 - p) * kap, n)
            y = (rng.random(n) < q).astype(np.int8)
            o = np.argsort(-y, kind='stable')  # positives first: truth of index i is (i < count)
            self.q.append(q[o])
            self.y.append(y[o])
        self.cnt = np.array([int(y.sum()) for y in self.y])
        self.sizes = np.array(sizes)
        self.subsets = [S for m in range(1, k + 1) for S in itertools.combinations(range(k), m)]
        self.delta = np.array([self.true_delta(S) for S in self.subsets])

    @property
    def name(self):
        return 'a%d_k%d_%s' % (self.a, self.k, self.variant) + ('_draw2' if self.seed >= 8 else '')

    def J(self, inter, bsize, ysize):
        return inter / (bsize + ysize - inter)

    def true_delta(self, S, cnt=None):
        c = self.cnt if cnt is None else cnt
        ysize = c.sum()
        jA = self.J(c[0], self.a, ysize)
        inter = c[0] + sum(c[1 + j] for j in S)
        return self.J(inter, self.a + len(S) * self.d, ysize) - jA


def plug_delta(sc, cnt_hat):
    """Δ̂_S from estimated positive counts per stratum (clipped to [0, size])."""
    c = np.clip(cnt_hat, 0, sc.sizes)
    ysize = max(c.sum(), 1e-9)
    jA = c[0] / (sc.a + ysize - c[0])
    out = np.empty(len(sc.subsets))
    for i, S in enumerate(sc.subsets):
        inter = c[0] + sum(c[1 + j] for j in S)
        out[i] = inter / (sc.a + len(S) * sc.d + ysize - inter) - jA
    return out


# ------------------------------------------------------------------ the construction
def F(t, a, s):
    return ((1 - (1 - t) ** a) - a / (a + s) * (1 - (1 - t) ** (a + s))) / (s / (a + s))


def Finv(V, a, s):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if F(mid, a, s) < V:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def q_pos(v, d, t):
    """v-quantile of Bin(d, t) conditioned on > 0 (accurate for small t, via survival ratios)."""
    h = np.arange(0, d + 1)
    sf = binom.sf(h, d, t)                    # P(X > h)
    ratio = sf / sf[0]                        # P(X > h | X > 0)
    return int(np.argmax(ratio[1:] <= 1 - v) + 1) if (ratio[1:] <= 1 - v).any() else d


def q_ord(v, d, t):
    return int(binom.ppf(v, d, t))


def sh_rep(sc, rng, mutation=None):
    """One repetition. Returns (queried site ids as a set of (stratum, index), Z vector over subsets)."""
    a, d, k = sc.a, sc.d, sc.k
    V = rng.random()
    Td = Finv(V, a, d)
    Ts = {q: Finv(V, a, q * d) for q in range(1, k + 1)}
    j0 = int(rng.integers(a))
    y0 = int(sc.y[0][j0])
    coin = rng.random() < 0.5
    perms = [rng.permutation(d) for _ in range(k)]
    Vj = rng.random(k)
    Kj = [q_pos(Vj[j], d, Td) for j in range(k)]
    nret = rng.binomial(sc.nO, Td)
    ret = rng.choice(sc.nO, size=nret, replace=False) if nret else np.zeros(0, int)
    Uo = rng.random(nret) * Td
    if coin:
        queried = {(1 + j, int(perms[j][0])) for j in range(k)}
    else:
        queried = {(0, j0)} | {(1 + j, int(i)) for j in range(k) for i in perms[j][:Kj[j]]} | \
                  {(1 + k, int(i)) for i in ret}
    Z = np.empty(len(sc.subsets))
    ytr = [sc.y[1 + j] for j in range(k)]
    yO = sc.y[1 + k]
    for m, S in enumerate(sc.subsets):
        s = len(S) * d
        t = Ts[len(S)]
        r = s / (a + s)
        pa = 1 - (1 - t) ** d
        while True:
            act = rng.random(len(S)) < pa
            if mutation == 'no_condition' or act.any():
                break
        cnt = []
        for j in range(k):
            if j in S:
                cnt.append(q_pos(Vj[j], d, t) if act[S.index(j)] else 0)
            else:
                cnt.append(q_ord(Vj[j], d, t))
        outs = ret[Uo < t]
        # uniform interleaving preserving internal orders: sorted uniform keys per list
        keys, site_g, site_y = [], [], []
        for j in range(k):
            if cnt[j]:
                kk = np.sort(rng.random(cnt[j]))
                keys.append(kk)
                site_g += [j] * cnt[j]
                site_y.append(ytr[j][perms[j][:cnt[j]]])
        if len(outs):
            keys.append(rng.random(len(outs)))
            site_g += [-1] * len(outs)
            site_y.append(yO[outs])
        if not keys:                          # only under the mutation (no conditioning): E_S failed
            Z[m] = 0.0
            continue
        keys = np.concatenate(keys)
        site_g = np.array(site_g)
        site_y = np.concatenate(site_y)
        inDS = np.isin(site_g, S)
        if not inDS.any():
            Z[m] = 0.0
            continue
        iS = np.flatnonzero(inDS)[np.argmin(keys[inDS])]
        yi = int(site_y[iS])
        if coin:
            Z[m] = r * (1 if yi else -1)
        else:
            R = inDS | (site_y == 1)
            first = np.flatnonzero(R)[np.argmin(keys[R])]
            IB = int(inDS[first] and site_y[first] == 1)
            IA = 0 if (site_y == 1).any() else y0
            Z[m] = r * ((2 * IB - 1) if yi else (1 - 2 * IA))
    return queried, Z


def sh_reps_for_budget(sc, budgets, seed, trials=60, nmax=20000):
    """Largest n with E[distinct labels of n repetitions] <= m (design randomness only; truth-independent).
    All trials advance in lockstep until every one exceeds 1.5 x the largest budget, so the mean curve is exact up to
    there (an earlier version stopped trials one by one and capped n too early; found before the run)."""
    rng = np.random.default_rng(seed)
    seen = [set() for _ in range(trials)]
    mean = []
    for _ in range(nmax):
        for s in seen:
            s |= sh_query_only(sc, rng)
        sizes = [len(s) for s in seen]
        mean.append(float(np.mean(sizes)))
        if min(sizes) > 1.5 * max(budgets):
            break
    mean = np.array(mean)
    return {m: int((mean <= m).sum()) for m in budgets}, mean


def sh_query_only(sc, rng):
    a, d, k = sc.a, sc.d, sc.k
    V = rng.random()
    Td = Finv(V, a, d)
    j0 = int(rng.integers(a))
    coin = rng.random() < 0.5
    perms = [rng.permutation(d) for _ in range(k)]
    Vj = rng.random(k)
    if coin:
        return {(1 + j, int(perms[j][0])) for j in range(k)}
    Kj = [q_pos(Vj[j], d, Td) for j in range(k)]
    nret = rng.binomial(sc.nO, Td)
    ret = rng.choice(sc.nO, size=nret, replace=False) if nret else []
    return {(0, j0)} | {(1 + j, int(i)) for j in range(k) for i in perms[j][:Kj[j]]} | {(1 + k, int(i)) for i in ret}


def Ck(N_, a, d, k):
    b = a + d
    return float(Fr(1, 2) * (1 + Fr((N_ + 1) * (a + b + 1), (a + 1) * (b + 1))) + (k - 1) * Fr(a + b + 1, 2 * (b + 1)))


# ------------------------------------------------------------------ comparators
def alloc(m, weights, caps):
    """Largest-remainder allocation of m over strata, at most caps, at least 1 where possible."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    n = np.minimum(np.floor(w * m).astype(int), caps)
    n = np.maximum(n, np.minimum(1, caps))
    while n.sum() > m:
        n[np.argmax(n)] -= 1
    rem = w * m - n
    while n.sum() < m:
        free = n < caps
        if not free.any():
            break
        j = np.flatnonzero(free)[np.argmax(rem[free])]
        n[j] += 1
        rem[j] -= 1
    return n


def est_srs(sc, m, rng):
    idx = rng.choice(N, size=m, replace=False)
    edges = np.concatenate([[0], np.cumsum(sc.sizes)])
    h = np.searchsorted(edges, idx, side='right') - 1
    loc = idx - edges[h]
    cnt = np.zeros(len(sc.sizes))
    nh = np.bincount(h, minlength=len(sc.sizes))
    pos = np.bincount(h, weights=np.array([sc.y[hh][ll] for hh, ll in zip(h, loc)]), minlength=len(sc.sizes))
    pooled = pos.sum() / max(nh.sum(), 1)
    for j in range(len(sc.sizes)):
        p = pos[j] / nh[j] if nh[j] else pooled
        cnt[j] = p * sc.sizes[j]
    return plug_delta(sc, cnt)


def pi_weights(sc):
    a, d = sc.a, sc.d
    b = a + d
    pA, pD, pO = 1 / (2 * a), (a + b + 1) / (2 * d * (a + 1)), (a + b + 1) / (2 * (a + 1) * (b + 1))
    return np.array([a * pA] + [d * pD] * sc.k + [sc.nO * pO])


def est_strat(sc, n_h, rng, ma=False):
    cnt = np.zeros(len(sc.sizes))
    for h, n in enumerate(n_h):
        if n == 0:
            cnt[h] = sc.q[h].sum() if ma else np.nan
            continue
        s = rng.choice(sc.sizes[h], size=n, replace=False)
        if ma:
            cnt[h] = sc.q[h].sum() + sc.sizes[h] * np.mean(sc.y[h][s] - sc.q[h][s])
        else:
            cnt[h] = sc.y[h][s].mean() * sc.sizes[h]
    if np.isnan(cnt).any():
        cnt[np.isnan(cnt)] = 0.0
    return plug_delta(sc, cnt)


def ma_alloc(sc, m):
    sd = np.array([np.sqrt(np.mean(q * (1 - q))) for q in sc.q])
    return alloc(m, sc.sizes * np.maximum(sd, 1e-6), sc.sizes)


# ------------------------------------------------------------------ one replicate experiment
def metrics(sc, est):
    d = sc.delta
    best = max(0.0, d.max())
    j = int(np.argmax(est))
    chosen = d[j] if est[j] > 0 else 0.0
    return dict(sq=((est - d) ** 2), regret=best - chosen, correct=float(chosen == best))


def replicate(args):
    a, k, variant, scen_seed, rep, n_for = args
    sc = Scenario(a, k, variant, scen_seed)
    rng = np.random.default_rng(10_000 * scen_seed + rep)
    out = {}
    nmax = max(n_for.values())
    Zs, seen, distinct = [], set(), {}
    for i in range(nmax):
        qs, Z = sh_rep(sc, rng)
        seen |= qs
        Zs.append(Z)
        for m, n in n_for.items():
            if n == i + 1:
                distinct[m] = len(seen)
    for m in BUDGETS:
        n = n_for[m]
        est = np.mean(Zs[:n], 0) if n else np.zeros(len(sc.subsets))
        out[('SH', m)] = metrics(sc, est)
        out[('SH', m)]['labels'] = distinct.get(m, 0)
        out[('SRS', m)] = metrics(sc, est_srs(sc, m, rng))
        out[('STRpi', m)] = metrics(sc, est_strat(sc, alloc(m, pi_weights(sc), sc.sizes), rng))
        out[('MA', m)] = metrics(sc, est_strat(sc, ma_alloc(sc, m), rng, ma=True))
    return out


GRID = [(a, k, v) for a in (2000, 10000) for k in (4, 8) for v in ('weak', 'informative')]
SCENARIOS = [(a, k, v, s) for s, (a, k, v) in enumerate(GRID)]
SCENARIOS_A1 = [(a, k, v, 8 + s) for s, (a, k, v) in enumerate(GRID)]   # amendment A1: second precision draw


def run(out_dir, reps, workers, scenarios=None):
    from multiprocessing import Pool
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / 'budget.json'
    res = {}
    if scenarios is not None and f.is_file():          # A1: append to the cells already run
        js = json.loads(f.read_text())
        res = js.get('per', js)
    for (a, k, v, s) in (scenarios or SCENARIOS):
        sc = Scenario(a, k, v, s)
        n_for, curve = sh_reps_for_budget(sc, BUDGETS, seed=77 + s)
        jobs = [(a, k, v, s, r, n_for) for r in range(reps)]
        with Pool(workers) as p:
            rows = p.map(replicate, jobs, chunksize=4)
        cell = {}
        for key in rows[0]:
            arm, m = key
            sq = np.mean([r[key]['sq'] for r in rows], 0)
            cell['%s|%d' % (arm, m)] = dict(rmse=float(np.mean(np.sqrt(sq))), regret=float(np.mean([r[key]['regret'] for r in rows])),
                                           regret_se=float(np.std([r[key]['regret'] for r in rows]) / np.sqrt(reps)),
                                           correct=float(np.mean([r[key]['correct'] for r in rows])),
                                           labels=float(np.mean([r[key].get('labels', m) for r in rows])))
        res[sc.name] = dict(cells=cell, n_reps_SH=n_for, Ck=Ck(N, a, sc.d, k), prec=list(map(float, sc.prec)),
                            counts=sc.cnt.tolist(), best_delta=float(max(0, sc.delta.max())), n_subsets=len(sc.subsets))
        print(sc.name, 'SH reps', n_for, 'C_k %.1f' % Ck(N, a, sc.d, k),
              ' '.join('%s@1000 regret %.4f' % (arm, cell['%s|1000' % arm]['regret']) for arm in ('SH', 'SRS', 'STRpi', 'MA')),
              flush=True)
        (out_dir / 'budget.json').write_text(json.dumps(res, indent=1))
    return res


def card(res, out_dir):
    names = list(res)
    def best_comp(c, m, key):
        return min(c['%s|%d' % (arm, m)][key] for arm in ('SRS', 'STRpi', 'MA'))
    n1 = sum(res[n]['cells']['SH|1000']['regret'] <= 0.8 * best_comp(res[n]['cells'], 1000, 'regret') for n in names)
    n2 = sum(res[n]['cells']['SH|1000']['rmse'] < best_comp(res[n]['cells'], 1000, 'rmse') for n in names)
    n3 = sum(res[n]['cells']['STRpi|1000']['regret'] < res[n]['cells']['SRS|1000']['regret'] for n in names)
    preds = [dict(id='S0b', star='⭐', prediction='at m = 1000 SH has ≥ 20% lower mean regret than the best comparator on ≥ 9 of 16',
                  ok=n1 >= 9, count=n1),
             dict(id='S0b-est', star='', prediction='at m = 1000 SH mean RMSE below the best comparator on ≥ 9 of 16', ok=n2 >= 9, count=n2),
             dict(id='S0b-pi', star='', prediction='STR-pi beats SRS in mean regret at m = 1000 on ≥ 9 of 16', ok=n3 >= 9, count=n3)]
    L = ['# Paper 2 Stage 0b: fixed-budget estimation and selection (synthetic)', '',
         'Generated by `scripts/shared_budget.py` from `prereg/predict_shared_stage0.md`. N = 100,000 sites; regret and '
         'RMSE in IoU units (×100 = points); mean over replicate experiments.', '',
         '| | | prediction | count | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %d of %d | %s |' % (p['id'], p['star'], p['prediction'], p['count'], len(names), '✅' if p['ok'] else '⛔')
          for p in preds]
    h1 = [n for n in names if not n.endswith('_draw2')]
    h2 = [n for n in names if n.endswith('_draw2')]
    if h2:
        cnt = lambda ns, f: sum(f(res[n]['cells']) for n in ns)  # noqa: E731
        f1 = lambda c: c['SH|1000']['regret'] <= 0.8 * min(c['%s|1000' % x]['regret'] for x in ('SRS', 'STRpi', 'MA'))  # noqa: E731
        f2 = lambda c: c['SH|1000']['rmse'] < min(c['%s|1000' % x]['rmse'] for x in ('SRS', 'STRpi', 'MA'))  # noqa: E731
        f3 = lambda c: c['STRpi|1000']['regret'] < c['SRS|1000']['regret']  # noqa: E731
        L += ['', 'Per half (amendment A1): first precision draw S0b %d, S0b-est %d, S0b-pi %d of %d; second draw %d, %d, %d of %d.'
              % (cnt(h1, f1), cnt(h1, f2), cnt(h1, f3), len(h1), cnt(h2, f1), cnt(h2, f2), cnt(h2, f3), len(h2))]
    for m in BUDGETS:
        L += ['', '## m = %d labels' % m, '',
              '| scenario | SH reps | SH labels (mean) | best Δ | regret SH | SRS | STR-π | MA | RMSE SH | SRS | STR-π | MA | P(best) SH | MA |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for n in names:
            c = res[n]['cells']
            g = lambda arm, key: c['%s|%d' % (arm, m)][key]  # noqa: E731
            L.append('| %s | %d | %.0f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.2f | %.2f |' % (
                n, res[n]['n_reps_SH'][str(m)] if str(m) in res[n]['n_reps_SH'] else res[n]['n_reps_SH'][m],
                g('SH', 'labels'), res[n]['best_delta'],
                g('SH', 'regret'), g('SRS', 'regret'), g('STRpi', 'regret'), g('MA', 'regret'),
                g('SH', 'rmse'), g('SRS', 'rmse'), g('STRpi', 'rmse'), g('MA', 'rmse'), g('SH', 'correct'), g('MA', 'correct')))
    Path(out_dir, 'BUDGET.md').write_text('\n'.join(L) + '\n')
    js = json.loads(Path(out_dir, 'budget.json').read_text())
    js_out = dict(per=js, predictions=preds)
    Path(out_dir, 'budget.json').write_text(json.dumps(js_out, indent=1))
    print('\n'.join(L[:10]))


# ------------------------------------------------------------------ IND (prereg/predict_shared_followup.md, part 3)
def _sites_of(sc, S):
    """Identities (stratum, index) of D_S, in group order."""
    return [(1 + j, i) for j in S for i in range(sc.d)]


def ind_rep(sc, S, rng, query_only=False):
    """One run of the single-edit construction for union S alone: A, D = D_S (size s = |S| d), outside = every other
    site (other groups and O). Returns (queried ids, Z_S)."""
    a, d = sc.a, sc.d
    s = len(S) * d
    r = s / (a + s)
    V = rng.random()
    T = Finv(V, a, s)
    j0 = int(rng.integers(a))
    coin = rng.random() < 0.5
    perm = rng.permutation(s)
    Dsites = _sites_of(sc, S)
    K = q_pos(rng.random(), s, T)
    others = [j for j in range(sc.k) if j not in S]
    ret = []                                         # retained outside sites: other groups' sites and O, uniform < T
    for j in others:
        nr_ = rng.binomial(d, T)
        ret += [(1 + j, int(i)) for i in rng.choice(d, size=nr_, replace=False)] if nr_ else []
    nr_ = rng.binomial(sc.nO, T)
    ret += [(1 + sc.k, int(i)) for i in rng.choice(sc.nO, size=nr_, replace=False)] if nr_ else []
    first = Dsites[perm[0]]
    if coin:
        q = {first}
    else:
        q = {(0, j0)} | {Dsites[perm[i]] for i in range(K)} | set(ret)
    if query_only:
        return q, None
    y = lambda st: int(sc.y[st[0]][st[1]])  # noqa: E731
    yi = y(first)
    if coin:
        return q, r * (1 if yi else -1)
    # long branch: prefix = first K of D_S (internal order) interleaved uniformly with the retained outside sites;
    # the earliest D_S site is `first`; I_B = earliest of (D_S ∪ positives) is a positive D_S site.
    nD, nO_ = K, len(ret)
    keysD = np.sort(rng.random(nD))
    keysO = rng.random(nO_)
    yD = np.array([y(Dsites[perm[i]]) for i in range(K)])
    yO = np.array([y(st) for st in ret]) if nO_ else np.zeros(0, int)
    candD = keysD[0]                                 # D_S sites are all in the R set; the first one is the earliest D site
    posO = keysO[yO == 1]
    if len(posO) and posO.min() < candD:
        IB = 0                                       # an outside positive comes first
    else:
        IB = int(yD[0] == 1)
    IA = 0 if (yD == 1).any() or (yO == 1).any() else int(sc.y[0][j0])
    return q, r * ((2 * IB - 1) if yi else (1 - 2 * IA))


def ind_rounds_for_budget(sc, budgets, seed, trials=20, nmax=400):
    rng = np.random.default_rng(seed)
    seen = [set() for _ in range(trials)]
    mean = []
    for _ in range(nmax):
        for s_ in seen:
            for S in sc.subsets:
                s_ |= ind_rep(sc, S, rng, query_only=True)[0]
        sizes = [len(s_) for s_ in seen]
        mean.append(float(np.mean(sizes)))
        if min(sizes) > 1.5 * max(budgets):
            break
    mean = np.array(mean)
    return {m: int((mean <= m).sum()) for m in budgets}, mean


def replicate_ind(args):
    a, k, variant, scen_seed, rep, n_for, r_for = args
    base = replicate((a, k, variant, scen_seed, rep, n_for))        # the recorded arms, same seeds (G-rep)
    sc = Scenario(a, k, variant, scen_seed)
    rng = np.random.default_rng(7_000_000 + 10_000 * scen_seed + rep)
    rmax = max(r_for.values())
    sums, seen, distinct = np.zeros(len(sc.subsets)), set(), {}
    hist = []
    for rd in range(rmax):
        for m_, S in enumerate(sc.subsets):
            q, z = ind_rep(sc, S, rng)
            seen |= q
            sums[m_] += z
        hist.append(sums.copy())
        for m, n in r_for.items():
            if n == rd + 1:
                distinct[m] = len(seen)
    for m in BUDGETS:
        n = r_for[m]
        est = hist[n - 1] / n if n else np.zeros(len(sc.subsets))
        base[('IND', m)] = metrics(sc, est)
        base[('IND', m)]['labels'] = distinct.get(m, 0)
    return base


def run_ind(out_dir, reps, workers):
    from multiprocessing import Pool
    out_dir = Path(out_dir)
    rec = json.loads((out_dir / 'budget.json').read_text())['per']
    res = {}
    for (a, k, v, s) in SCENARIOS + SCENARIOS_A1:
        sc = Scenario(a, k, v, s)
        n_for = {int(m): n for m, n in rec[sc.name]['n_reps_SH'].items()}
        r_for, _ = ind_rounds_for_budget(sc, BUDGETS, seed=99 + s)
        with Pool(workers) as p:
            rows = p.map(replicate_ind, [(a, k, v, s, r, n_for, r_for) for r in range(reps)], chunksize=4)
        cell = {}
        for key in rows[0]:
            arm, m = key
            sq = np.mean([r[key]['sq'] for r in rows], 0)
            cell['%s|%d' % (arm, m)] = dict(rmse=float(np.mean(np.sqrt(sq))), regret=float(np.mean([r[key]['regret'] for r in rows])),
                                           correct=float(np.mean([r[key]['correct'] for r in rows])),
                                           labels=float(np.mean([r[key].get('labels', m) for r in rows])))
        grep = all(abs(cell['%s|%d' % (arm, m)][key] - rec[sc.name]['cells']['%s|%d' % (arm, m)][key]) < 1e-12
                   for arm in ('SH', 'SRS', 'STRpi', 'MA') for m in BUDGETS for key in ('rmse', 'regret'))
        res[sc.name] = dict(cells=cell, ind_rounds=r_for, G_rep=grep)
        print(sc.name, 'IND rounds', r_for, 'G-rep', grep,
              'regret@1000 IND %.4f SH %.4f best-comp %.4f' % (cell['IND|1000']['regret'], cell['SH|1000']['regret'],
                                                              min(cell['%s|1000' % x]['regret'] for x in ('SRS', 'STRpi', 'MA'))), flush=True)
        (out_dir / 'budget_ind.json').write_text(json.dumps(res, indent=1))
    names = list(res)
    i1 = sum(res[n]['cells']['SH|1000']['regret'] < res[n]['cells']['IND|1000']['regret'] for n in names)
    i2 = sum(res[n]['cells']['IND|1000']['regret'] > min(res[n]['cells']['%s|1000' % x]['regret'] for x in ('SRS', 'STRpi', 'MA'))
             for n in names)
    grep_all = all(res[n]['G_rep'] for n in names)
    preds = [dict(id='I1', star='⭐', prediction='at m = 1000 SH has lower mean regret than IND on ≥ 9 of 16', count=i1, ok=i1 >= 9),
             dict(id='I2', star='', prediction='at m = 1000 IND is behind the best of SRS, STR-π, MA on ≥ 9 of 16', count=i2, ok=i2 >= 9)]
    L = ['# Fixed budgets: the independent-estimates comparator (part 3 of `prereg/predict_shared_followup.md`)', '',
         'Generated by `scripts/shared_budget.py ind`. IND = one independent single-edit run per union per round, answers '
         'cached; rounds fixed from expected distinct labels. G-rep (the Stage-0b arms reproduce their recorded table with '
         'the same seeds): %s.' % ('✅' if grep_all else '⛔'), '',
         '| | | prediction | count | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %d of %d | %s |' % (p_['id'], p_['star'], p_['prediction'], p_['count'], len(names), '✅' if p_['ok'] else '⛔')
          for p_ in preds]
    L += ['', '| scenario | IND rounds (100/500/1000) | IND labels @1000 | regret @1000: IND | SH | best of SRS/STR-π/MA | RMSE @1000: IND | SH |',
          '|---|---|---|---|---|---|---|---|']
    for n in names:
        c = res[n]['cells']
        rf = res[n]['ind_rounds']
        L.append('| %s | %s | %.0f | %.4f | %.4f | %.4f | %.4f | %.4f |' % (
            n, '/'.join(str(rf[m] if m in rf else rf[str(m)]) for m in BUDGETS), c['IND|1000']['labels'], c['IND|1000']['regret'],
            c['SH|1000']['regret'], min(c['%s|1000' % x]['regret'] for x in ('SRS', 'STRpi', 'MA')), c['IND|1000']['rmse'], c['SH|1000']['rmse']))
    (out_dir / 'BUDGET_IND.md').write_text('\n'.join(L) + '\n')
    js = dict(per=res, predictions=preds, G_rep=grep_all)
    (out_dir / 'budget_ind.json').write_text(json.dumps(js, indent=1))
    print('\n'.join(L[:8]))


# ------------------------------------------------------------------ gates and self-test
def gate(n=20000):
    ok = True
    for (a, k, v, s) in [(60, 2, 'weak', 0), (40, 3, 'informative', 1)]:
        sc = Scenario.__new__(Scenario)
        # a small instance on N = 600 sites for the gate (same class, smaller N)
        global N
        N_old = N
        N = 600
        sc.__init__(a, k, v, s)
        rng = np.random.default_rng(5)
        Z = np.empty((n, len(sc.subsets)))
        cost = 0
        for i in range(n):
            qs, Z[i] = sh_rep(sc, rng)
            cost += len(qs)
        se = Z.std(0) / np.sqrt(n)
        dev = np.max(np.abs(Z.mean(0) - sc.delta) / np.maximum(se, 1e-12))
        c = Ck(N, a, sc.d, k)
        good = dev < 4 and abs(cost / n - c) / c < 0.02
        print('  G-sim a=%d k=%d d=%d N=%d: max |mean − Δ|/SE %.2f over %d unions; mean cost %.3f vs C_k %.3f %s' % (
            a, k, sc.d, N, dev, len(sc.subsets), cost / n, c, '✅' if good else '⛔'))
        ok &= good
        N = N_old
    print('SHARED-BUDGET-GATE', 'PASS' if ok else 'FAIL')
    return ok


def selftest(_a=None):
    ok = []

    def check(c, m):
        ok.append(bool(c))
        print(('  ✅ ' if c else '  ⛔ ') + m)
    # conditional binomial quantile against brute force
    for d, t in [(5, 0.3), (20, 0.01), (250, 0.0005), (3, 0.9)]:
        p = binom.pmf(np.arange(d + 1), d, t)
        pc = p[1:] / p[1:].sum()
        cdf = np.cumsum(pc)
        good = all(q_pos(v, d, t) == int(np.argmax(cdf >= v - 1e-12) + 1) for v in (0.01, 0.3, 0.5, 0.9, 0.999))
        check(good, 'positive-conditioned quantile equals the direct cdf (d=%d, t=%g)' % (d, t))
    check(all(abs(F(Finv(v, 7, 3), 7, 3) - v) < 1e-9 for v in (0.1, 0.5, 0.9)), 'F_s inverse')
    sc = Scenario.__new__(Scenario)
    global N
    N_old = N
    N = 2000
    sc.__init__(100, 4, 'weak', 3)
    check(len(sc.subsets) == 15, '15 unions for k = 4')
    exact = plug_delta(sc, sc.cnt.astype(float))
    check(np.allclose(exact, sc.delta), 'plug-in with the true counts equals the true Δ')
    check(alloc(10, [1, 1, 8], np.array([5, 5, 100])).tolist() == [1, 1, 8], 'allocation by largest remainder')
    check(alloc(10, [10, 0.001, 0.001], np.array([3, 100, 100])).sum() == 10, 'allocation respects caps and total')
    est = est_strat(sc, sc.sizes.copy(), np.random.default_rng(0))
    check(np.allclose(est, sc.delta), 'a census through the stratified estimator gives the true Δ')
    est = est_strat(sc, sc.sizes.copy(), np.random.default_rng(0), ma=True)
    check(np.allclose(est, sc.delta), 'a census through the difference estimator gives the true Δ')
    m = metrics(sc, sc.delta)
    check(m['regret'] == 0 and m['correct'] == 1, 'perfect estimates have zero regret')
    # SH: envelope containment (no mutation) and the conditioning mutation must break unbiasedness/containment
    rng = np.random.default_rng(1)
    Z = np.array([sh_rep(sc, rng)[1] for _ in range(3000)])
    se = Z.std(0) / np.sqrt(len(Z))
    check(np.max(np.abs(Z.mean(0) - sc.delta) / se) < 4.5, 'SH unbiased on a small instance (3000 repetitions)')
    rngm = np.random.default_rng(1)
    Zm = np.array([sh_rep(sc, rngm, mutation='no_condition')[1] for _ in range(3000)])
    sem = Zm.std(0) / np.sqrt(len(Zm))
    check(np.max(np.abs(Zm.mean(0) - sc.delta) / np.maximum(sem, 1e-12)) > 4.5, 'mutation (no positive conditioning) is biased')
    rngi = np.random.default_rng(4)
    Si = sc.subsets[5]
    zi = np.array([ind_rep(sc, Si, rngi)[1] for _ in range(3000)])
    check(abs(zi.mean() - sc.delta[5]) / (zi.std() / np.sqrt(len(zi))) < 4.5, 'IND unbiased for its union (3000 runs)')
    n_for, curve = sh_reps_for_budget(sc, (20, 60, 120), seed=2, trials=20)
    check(n_for[20] <= n_for[60] <= n_for[120] and n_for[120] > n_for[60] and curve[n_for[120] - 1] <= 120 < curve[n_for[120]],
          'budget calibration: n grows with m and the expected labels of n repetitions just fit (%s)' % n_for)
    N = N_old
    print('SHARED-BUDGET-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    sp.add_parser('gate')
    p = sp.add_parser('run')
    p.add_argument('--out', required=True)
    p.add_argument('--reps', type=int, default=400)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--a1', action='store_true', help='amendment A1: the second precision draw, appended')
    p = sp.add_parser('card')
    p.add_argument('--out', required=True)
    p = sp.add_parser('ind')
    p.add_argument('--out', required=True)
    p.add_argument('--reps', type=int, default=400)
    p.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    if a.cmd == 'ind':
        run_ind(a.out, a.reps, a.workers)
        return
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    if a.cmd == 'gate':
        sys.exit(0 if gate() else 1)
    if a.cmd == 'run':
        res = run(a.out, a.reps, a.workers, SCENARIOS_A1 if a.a1 else None)
        card(res, a.out)
    if a.cmd == 'card':
        card(json.loads(Path(a.out, 'budget.json').read_text())['per'] if 'per' in json.loads(Path(a.out, 'budget.json').read_text())
             else json.loads(Path(a.out, 'budget.json').read_text()), a.out)


if __name__ == '__main__':
    main()
