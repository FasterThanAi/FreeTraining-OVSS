#!/usr/bin/env python3
"""Zero-label rules for a conflict between published SAM 3 and a specialist (prereg/predict_conflict_rules.md).
CPU. Reuses step A1's saved tree-cover maps and the recorded caches.

  python scripts/conflict_rules.py selftest
  python scripts/conflict_rules.py run        # writes results/conflict/SCORECARD.md and conflict.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
from specialist_tree import DATASETS, TREE, POLICIES, NB   # noqa: E402

RULES = ['R0', 'R1', 'R2', 'R3', 'R4']
NAMES = dict(R0='override', R1='fill', R2='add-only', R3='veto-only', R4='quantile')
GAIN, LOSS, F2_LOSS, F3_FLOOR, F4_NEED, F5_RHO = 2.0, -1.0, -0.5, -1.0, 3, 0.8
_G = {}


def base_parts(flat, nc, bg, edges, tree):
    """Published decision d1, the decision with tree removed dx, the winner's raw score s1."""
    ar = np.arange(len(flat))

    def dec(sc):
        p = sc.argmax(1)
        raw = flat[ar, p]
        b = np.clip((raw * NB).astype(np.int32), 0, NB - 1)
        return np.where((p != bg) & (b >= edges[p]), p, bg), raw
    d1, s1 = dec(flat.copy())
    sc = flat.copy()
    sc[:, tree] = -np.inf
    dx, _ = dec(sc)
    return d1, dx, s1


def apply_rules(d1, dx, s1, spec, bg, tree, cdf_spec, cdf_sam):
    """spec uint8 tree probability. Returns {rule: decision}."""
    says = spec >= 128
    out = {'R0': np.where(says, tree, dx),
           'R1': np.where(says & (d1 == bg), tree, d1),
           'R2': np.where(says, tree, d1),
           'R3': np.where((d1 == tree) & ~says, dx, d1)}
    u_sam = cdf_sam[np.clip((s1 * NB).astype(np.int32), 0, NB - 1)]
    u_yes = cdf_spec[spec]                                   # percentile of the tree probability
    u_no = 1.0 - np.concatenate([[0.0], cdf_spec])[spec]     # share of pixels at least as tree-like
    r4 = d1.copy()
    add = says & (d1 != tree) & ((d1 == bg) | (u_yes > u_sam))
    r4[add] = tree
    rem = ~says & (d1 == tree) & (u_no > u_sam)
    r4[rem] = dx[rem]
    out['R4'] = r4
    return out


def _pass1(i):
    from fair_eval import load_tile
    stem, path = _G['tiles'][i]
    L, gt = load_tile(path, _G['k'])
    flat = L.reshape(L.shape[0], -1).T
    d1, dx, s1 = base_parts(flat, _G['nc'], _G['bg'], _G['edges'], _G['tree'])
    hs = np.stack([np.bincount(_G['P'][i][j].ravel(), minlength=256) for j in range(len(POLICIES))])
    hm = np.bincount(np.clip((s1 * NB).astype(np.int32), 0, NB - 1), minlength=NB)
    return hs, hm, s1, d1, i


def _pass2(i):
    from fair_eval import load_tile
    stem, path = _G['tiles'][i]
    nc, bg, tree = _G['nc'], _G['bg'], _G['tree']
    ncp = max(nc, bg + 1)
    L, gt = load_tile(path, _G['k'])
    flat = L.reshape(L.shape[0], -1).T
    d1, dx, s1 = base_parts(flat, nc, bg, _G['edges'], tree)
    m = (gt > 0).ravel()
    g0 = gt.ravel()[m].astype(np.int64) - 1
    K = np.zeros((len(POLICIES), len(RULES) + 1, nc, ncp), np.int64)
    anat = np.zeros((len(POLICIES), 4, 3), np.int64)     # conflict type x (truth tree, truth = SAM 3's class, neither)
    stat = np.zeros((len(POLICIES), 3), np.int64)        # label-free: on SAM 3's confident quarter: both, spec only, sam only
    conf = s1 >= _G['q75']
    for j in range(len(POLICIES)):
        spec = _G['P'][i][j].ravel()
        dec = apply_rules(d1, dx, s1, spec, bg, tree, _G['cdf_spec'][j], _G['cdf_sam'])
        K[j, 0] = np.bincount(g0 * ncp + d1[m], minlength=nc * ncp).reshape(nc, ncp)
        for r, name in enumerate(RULES):
            K[j, r + 1] = np.bincount(g0 * ncp + dec[name][m], minlength=nc * ncp).reshape(nc, ncp)
        says = spec >= 128
        a, b = says & conf, (d1 == tree) & conf
        stat[j] = [(a & b).sum(), (a & ~b).sum(), (~a & b).sum()]
        sm, dm = says[m], d1[m]
        types = [sm & (dm != tree) & (dm != bg), ~sm & (dm == tree), sm & (dm == bg), sm & (dm == tree)]
        for t, sel in enumerate(types):
            anat[j, t] = [(sel & (g0 == tree)).sum(), (sel & (g0 == dm) & (g0 != tree)).sum(),
                          (sel & (g0 != tree) & (g0 != dm)).sum()]
    return i, K, anat, stat


def run(a):
    import multiprocessing as mp
    import prompt_ceiling as pc
    from point_budget import edges_of, land_full, scene_keys_of, boot_weights
    a1 = Path(a.a1).expanduser()
    card = json.loads((REPO / 'results' / 'specialist_tree' / 'specialist_tree.json').read_text())['results']
    res = {}
    for ds in DATASETS:
        z = np.load(a1 / ('tree_%s.npz' % ds), allow_pickle=False)
        S = pc.selection(ds, a.fair_dir, a.alt_root, draw=0)
        rec, nc, bg, real, s0 = S['rec'], S['nc'], S['bg'], S['real'], S['s0']
        ev = sorted(S['ev'])
        assert [str(s) for s in z['stems']] == [str(s) for s in ev]
        tree = rec['classes'].index(TREE[ds])
        Pm = z['P'] if 'P' in z.files else [z['p%d' % i] for i in range(len(ev))]
        _G.update(nc=nc, bg=bg, tree=tree, k=S['k'], P=Pm, tiles=[(s, S['files_ev'][s]) for s in ev],
                  edges=edges_of(np.full(nc, S['tau'])))
        T = len(ev)
        hs, hm, s_all = np.zeros((len(POLICIES), 256)), np.zeros(NB), []
        with mp.get_context('fork').Pool(a.workers) as pool:
            for h1, h2, s1, d1, i in pool.imap_unordered(_pass1, range(T), chunksize=4):
                hs += h1
                hm += h2
                s_all.append(np.quantile(s1[d1 != bg], 0.75) if (d1 != bg).any() else np.nan)
        cdf_sam = np.cumsum(hm) / hm.sum()
        _G.update(cdf_spec=[np.cumsum(h) / h.sum() for h in hs], cdf_sam=cdf_sam, q75=float(np.nanmedian(s_all)))
        ncp = max(nc, bg + 1)
        K = np.zeros((T, len(POLICIES), len(RULES) + 1, nc, ncp), np.int64)
        AN = np.zeros((len(POLICIES), 4, 3), np.int64)
        ST = np.zeros((len(POLICIES), 3), np.int64)
        with mp.get_context('fork').Pool(a.workers) as pool:
            for i, k_, an, st in pool.imap_unordered(_pass2, range(T), chunksize=4):
                K[i] = k_
                AN += an
                ST += st
        lA = float(land_full(K[:, 0, 0].sum(0), real)[0])
        if abs(lA - s0['A_land']) > 0.005:
            raise SystemExit('⛔ G-A: %s %.3f vs %.3f' % (ds, lA, s0['A_land']))
        W = boot_weights(scene_keys_of(ds, list(ev)), 0)
        Kb = (W @ K.reshape(T, -1).astype(np.float64)).reshape((len(W),) + K.shape[1:])
        land, full = land_full(Kb, real)                       # (boot, pol, rule+1)

        def ci(v):
            return [float(v[0]), float(np.nanpercentile(v[1:], 2.5)), float(np.nanpercentile(v[1:], 97.5))]
        r = dict(tree=TREE[ds], A_land=lA, rules={}, anatomy={}, stat={})
        for j, pol in enumerate(POLICIES):
            for q, name in enumerate(RULES):
                r['rules'][pol + name] = dict(land=ci(land[:, j, q + 1] - land[:, j, 0]),
                                              full=ci(full[:, j, q + 1] - full[:, j, 0]))
            r['anatomy'][pol] = AN[j].tolist()
            r['stat'][pol] = float(ST[j, 0] / max(ST[j].sum(), 1))
        ref = card[ds]['cells']['RA']['Z'][0]
        if abs(r['rules']['RR0']['land'][0] - ref) > 0.01:
            raise SystemExit('⛔ G-R0: %s override %+.3f, A1 recorded %+.3f' % (ds, r['rules']['RR0']['land'][0], ref))
        print('  %s gates: A %.3f vs %.3f | R0 %+.2f vs A1 %+.2f' % (ds, lA, s0['A_land'], r['rules']['RR0']['land'][0], ref))
        res[ds] = r
    rows, L = render(res)
    out = REPO / 'results' / 'conflict'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'SCORECARD.md').write_text('\n'.join(L) + '\n')
    (out / 'conflict.json').write_text(json.dumps(dict(
        predictions=[dict(key=k, text=t, measured=m, ok=bool(o)) for k, _, t, m, o in rows], results=res), indent=1))
    for x in rows:
        print('| %s | %s | %s | %s |' % (x[0], x[2][:60], x[3][:260], '✅' if x[4] else '⛔'))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def rule_ok(res, name):
    dss = list(res)
    c = [res[d]['rules']['R' + name] for d in dss]
    good = sum(x['land'][0] >= GAIN and x['land'][1] > 0 for x in c)
    safe = all(x['land'][0] >= LOSS and x['full'][0] >= LOSS for x in c)
    return good, safe


def predictions(res):
    dss = list(res)
    rows = []
    txt, anyok = [], False
    for name in RULES[1:]:
        good, safe = rule_ok(res, name)
        anyok |= good >= 2 and safe
        txt.append('%s: ≥ +2.0 on %d of %d, %s' % (NAMES[name], good, len(dss), 'safe' if safe else 'not safe'))
    rows.append(('F1', '⭐', 'a useful and safe zero-label rule exists among fill, add-only, veto-only, quantile '
                 '(≥ +2.0 with interval above 0 on ≥ 2 datasets; no loss beyond 1.0, land-cover or full)',
                 '; '.join(txt), anyok))
    c = [res[d]['rules']['RR1'] for d in dss]
    rows.append(('F2', '', 'fill is safe: no dataset loses more than 0.5 (land-cover or full)',
                 ', '.join('%s %+.2f / %+.2f' % (d, x['land'][0], x['full'][0]) for d, x in zip(dss, c)),
                 all(x['land'][0] >= F2_LOSS and x['full'][0] >= F2_LOSS for x in c)))
    if 'vaihingen' in res:
        v = res['vaihingen']['rules']
        rows.append(('F3', '', 'add-only removes Vaihingen\'s loss (≥ −1.0)',
                     'add-only %+.2f (override %+.2f)' % (v['RR2']['land'][0], v['RR0']['land'][0]),
                     v['RR2']['land'][0] >= F3_FLOOR))
    w, txt = 0, []
    for d in dss:
        t, s, n = res[d]['anatomy']['R'][0]
        w += t > s
        txt.append('%s %.0f%% vs %.0f%%' % (d, 100 * t / max(t + s + n, 1), 100 * s / max(t + s + n, 1)))
    rows.append(('F4', '', 'SAM 3 names another class, the specialist says tree: the specialist is right more often '
                 '(specialist right vs SAM 3 right) on ≥ %d of %d' % (F4_NEED, len(dss)), ', '.join(txt),
                 w >= min(F4_NEED, len(dss))))
    st = [res[d]['stat']['R'] for d in dss]
    gn = [res[d]['rules']['RR0']['land'][0] for d in dss]
    rho = spearman(st, gn) if len(dss) > 2 else float('nan')
    rows.append(('F5', '', 'the label-free agreement statistic orders the datasets like the override gain '
                 '(Spearman ≥ %.1f)' % F5_RHO,
                 'rho %+.2f; ' % rho + ', '.join('%s %.2f → %+.2f' % (d, s, g) for d, s, g in zip(dss, st, gn)),
                 rho >= F5_RHO))
    return rows


def render(res):
    rows = predictions(res)
    L = ['# Zero-label conflict rules, SAM 3 vs a tree specialist: scorecard (prereg/predict_conflict_rules.md)', '',
         'Generated by `scripts/conflict_rules.py run`. Base: published SegEarth-OV3 (no labelled tile). Specialist: '
         'the tree-cover maps of step A1. Gains over the base, 95% scene bootstrap; policy R (10 cm/px) unless '
         'marked. No rule uses a label.', '', '| | | prediction | measured | |', '|---|---|---|---|---|']
    for k, star, text, meas, ok in rows:
        L.append('| %s | %s | %s | %s | %s |' % (k, star, text, meas, '✅' if ok else '⛔'))
    for met in ('land', 'full'):
        L += ['', '## Gain over published SAM 3, %s mIoU (policy R)' % ('land-cover' if met == 'land' else 'full'), '',
              '| dataset (class) | ' + ' | '.join(NAMES[n] for n in RULES) + ' |', '|' + '---|' * (len(RULES) + 1)]
        for d, r in res.items():
            L.append('| %s (%s) | ' % (d, r['tree']) + ' | '.join(
                '%+.2f [%+.2f, %+.2f]' % tuple(r['rules']['R' + n][met]) for n in RULES) + ' |')
    L += ['', '## Policy N (native pixels), land-cover', '', '| dataset | ' + ' | '.join(NAMES[n] for n in RULES) + ' |',
          '|' + '---|' * (len(RULES) + 1)]
    for d, r in res.items():
        L.append('| %s | ' % d + ' | '.join('%+.2f' % r['rules']['N' + n]['land'][0] for n in RULES) + ' |')
    L += ['', '## Who is right in each kind of disagreement (labelled pixels, policy R)', '',
          '| dataset | SAM 3: other class, specialist: tree (pixels; truth tree / truth SAM 3\'s class / neither) | '
          'SAM 3: tree, specialist: no (truth tree) | SAM 3: silent, specialist: tree (truth tree) | both say tree '
          '(truth tree) |', '|---|---|---|---|---|']
    for d, r in res.items():
        an = np.array(r['anatomy']['R'], float)
        tot = np.maximum(an.sum(1), 1)
        L.append('| %s | %d px; %.0f%% / %.0f%% / %.0f%% | %d px; %.0f%% | %d px; %.0f%% | %d px; %.0f%% |' % (
            d, an[0].sum(), *(100 * an[0] / tot[0]), an[1].sum(), 100 * an[1, 0] / tot[1], an[2].sum(),
            100 * an[2, 0] / tot[2], an[3].sum(), 100 * an[3, 0] / tot[3]))
    return rows, L


def selftest(a):
    rng = np.random.default_rng(1)
    ok = True

    def chk(n, c):
        nonlocal ok
        ok &= bool(c)
        print('  %s %s' % ('✅' if c else '⛔', n))
    from point_budget import edges_of
    nc, bg, tree, P = 5, 0, 2, 4000
    flat = np.clip(rng.random((P, nc)).astype(np.float32), 0, 0.999)
    d1, dx, s1 = base_parts(flat, nc, bg, edges_of(np.full(nc, 0.6)), tree)
    spec = rng.integers(0, 256, P).astype(np.uint8)
    cs = np.cumsum(np.bincount(spec, minlength=256)) / P
    cm = np.cumsum(np.bincount(np.clip((s1 * NB).astype(int), 0, NB - 1), minlength=NB)) / P
    o = apply_rules(d1, dx, s1, spec, bg, tree, cs, cm)
    says = spec >= 128
    chk('tree is never the reduced decision', not (dx == tree).any())
    chk('fill changes only catch-all pixels', np.array_equal(o['R1'][d1 != bg], d1[d1 != bg]))
    chk('add-only never removes SAM 3\'s tree', (o['R2'][d1 == tree] == tree).all() and (o['R2'][says] == tree).all())
    chk('veto-only never adds tree', not ((o['R3'] == tree) & (d1 != tree)).any())
    chk('override equals A1\'s rule', np.array_equal(o['R0'], np.where(says, tree, dx)))
    chk('quantile lies between fill and override', ((o['R4'] == tree) >= (o['R1'] == tree)).all()
        or ((o['R4'] == tree) & ~says & (d1 != tree)).sum() == 0)
    spec0 = np.zeros(P, np.uint8)
    o0 = apply_rules(d1, dx, s1, spec0, bg, tree, np.ones(256), cm)
    chk('a specialist that never says tree changes nothing under fill and add-only',
        np.array_equal(o0['R1'], d1) and np.array_equal(o0['R2'], d1))
    chk('spearman', abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9 and spearman([1, 2, 3], [3, 2, 1]) < -0.99)
    print('CONFLICT-RULES-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'run'])
    ap.add_argument('--a1', default='~/fable_outputs/a1_tree')
    ap.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
    ap.add_argument('--alt-root', default='~/outputs/resolve_hist')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    selftest(a) if a.cmd == 'selftest' else run(a)
