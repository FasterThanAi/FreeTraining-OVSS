#!/usr/bin/env python
"""Routing the target on never-labelled pixels, step 1 (prereg/predict_route_s1.md). CPU, recorded data only.

For each labelled class L of the never-labelled unit, o(L) = share of the unit's never-labelled training pixels that
published SegEarth-OV3 labels L (published tau, record's stride), against the recorded outcome Delta(L) = IoU under
the anchor (A) minus IoU under the free negatives (N) (results/sam3ft/sam3ft_anchor.json).

    python scripts/route_s1.py selftest
    python scripts/route_s1.py run --out results/route
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = [0, 1, 2]
CUT = 0.10
NPERM = 10000


def occupancy(C, U, seen):
    """o(L): share of the never-labelled rows' pixels predicted L; r(L): o(L) / L's own recall."""
    U = list(U)
    tot = C[U].sum()
    o = {L: (C[U, L].sum() / tot if tot else np.nan) for L in seen}
    r = {L: (o[L] / (C[L, L] / C[L].sum()) if C[L].sum() and C[L, L] else np.nan) for L in seen}
    return o, r


def spearman(x, y):
    from scipy.stats import rankdata
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def perm_p(x, y, n=NPERM, seed=0):
    rho = spearman(x, y)
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    hits = sum(spearman(x, rng.permutation(y)) >= rho for _ in range(n))
    return rho, (hits + 1) / (n + 1)


def r2(rows, cut=CUT):
    hi = [d for o, d in rows if o >= cut]
    lo = [d for o, d in rows if o < cut]
    if not hi or not lo:
        return None, len(hi), len(lo)
    return float(np.mean(hi) - np.mean(lo)), len(hi), len(lo)


def selftest():
    ok = True

    def check(c, m):
        nonlocal ok
        print(('  ok   ' if c else '  FAIL ') + m)
        ok &= bool(c)
    # confusion: rows gt, cols pred. classes 0 bg, 1 L1 (overlaps U), 2 L2 (separate), 3 U
    C = np.zeros((4, 4), np.int64)
    C[3, 1], C[3, 2], C[3, 3], C[3, 0] = 30, 5, 50, 15
    C[1, 1], C[1, 0] = 80, 20
    C[2, 2], C[2, 3] = 90, 10
    o, r = occupancy(C, [3], [1, 2])
    check(abs(o[1] - 0.30) < 1e-12 and abs(o[2] - 0.05) < 1e-12, 'o(L) equals the planted share (0.30, 0.05)')
    check(abs(r[1] - 0.30 / 0.8) < 1e-12, 'r(L) = o / own recall')
    o2, _ = occupancy(C, [2], [1])          # mutated ignore set
    check(abs(o2[1] - 0.30) > 1e-6, 'a mutated ignore set changes o(L)')
    x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    rho, p = perm_p(x, [2 * v for v in x], n=2000)
    check(abs(rho - 1) < 1e-12 and p < 0.01, 'perfect rank agreement: rho 1, p < 0.01')
    rho, p = perm_p(x, [-v for v in x], n=2000)
    check(rho < -0.99 and p > 0.9, 'reversed ranks: one-sided p near 1')
    d, nh, nl = r2([(0.3, 5.0), (0.2, 3.0), (0.01, 0.0), (0.05, -1.0)])
    check(abs(d - 4.5) < 1e-12 and nh == 2 and nl == 2, 'R2 difference of group means')
    check(r2([(0.3, 1.0)])[0] is None, 'R2 undefined with an empty group')
    print('ROUTE-S1-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def run(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile, cache_stride
    from resolve_test import tile_hist
    from tau_oracle import confusion_at, per_class_iou
    rec = json.loads((REPO / 'results/sam3ft/sam3ft_anchor.json').read_text())['per']
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, per = [], {}
    for ds in DATASETS:
        R = rec[ds]
        o_d, r_d, gpub = [], [], []
        for d in DRAWS:
            S = pc.selection(ds, draw=d)
            U = sb.unseen_classes(S['real'])
            if sorted(U) != sorted(R['U']):
                raise SystemExit('⛔ G-unit: %s draw %d unseen %s vs recorded %s' % (ds, d, U, R['U']))
            seen = [c for c in S['real'] if c not in U]
            kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // cache_stride(S['cal_cache'])
            H = None
            for s in sb.cal_subset(S, 200):
                L, gt = load_tile(S['files_cal'][s], kc)
                h = tile_hist(L, gt)[0]
                H = h if H is None else H + h
            C = confusion_at(H, np.full(S['nc'], S['tau']), S['bg'], pc.NB)
            v = per_class_iou(C)
            gpub.append(float(np.nanmean(v[S['real']])))
            o, r = occupancy(C, U, seen)
            o_d.append(o)
            r_d.append(r)
        seen = [c for c in R['real'] if c not in R['U']]
        cls = R['classes']
        per[ds] = dict(U=[cls[c] for c in R['U']], cal_land_pub=gpub, classes={})
        print('%s: never labelled %s; published land-cover on the training tiles %s' % (
            ds, per[ds]['U'], ['%.2f' % x for x in gpub]))
        for L in seen:
            o = float(np.nanmean([x[L] for x in o_d]))
            r = float(np.nanmean([x[L] for x in r_d]))
            iA, iN = R['per_class']['A'][L], R['per_class']['N'][L]
            dl = None if (iA == 0 and iN == 0) else float(iA - iN)
            per[ds]['classes'][cls[L]] = dict(o=o, r=r, A=iA, N=iN, delta=dl)
            print('  %-20s o %.3f  r %.3f   A %6.2f  N %6.2f  A-N %s' % (
                cls[L], o, r, iA, iN, 'dropped (0/0)' if dl is None else '%+.2f' % dl))
            if dl is not None:
                rows.append((ds, cls[L], o, dl))
    x, y = [r[2] for r in rows], [r[3] for r in rows]
    rho, p = perm_p(x, y)
    d2, nh, nl = r2([(r[2], r[3]) for r in rows])
    within = {}
    for ds in DATASETS:
        rr = [r for r in rows if r[0] == ds]
        if len(rr) >= 3:
            within[ds] = spearman([r[2] for r in rr], [r[3] for r in rr])
    R1 = rho >= 0.5 and p < 0.05
    R2 = d2 is not None and d2 >= 2.0
    R3 = sum(v > 0 for v in within.values()) >= 3
    pred = [
        ('R1', '⭐', 'Spearman(o(L), A − N on L) pooled, rho ≥ +0.5 and p < 0.05', 'rho %+.3f, p %.4f, n %d' % (rho, p, len(rows)), R1),
        ('R2', '', 'mean A − N for o ≥ %.2f minus the rest ≥ +2.0' % CUT,
         'n/a (empty group: %d / %d)' % (nh, nl) if d2 is None else '%+.2f (%d vs %d classes)' % (d2, nh, nl), R2),
        ('R3', '', 'within-dataset Spearman > 0 on ≥ 3 of 5 (datasets with ≥ 3 labelled classes)',
         ', '.join('%s %+.2f' % kv for kv in within.items()), R3)]
    md = ['# Routing the target on never-labelled pixels, step 1: scorecard (prereg/predict_route_s1.md)', '',
          'Generated by `scripts/route_s1.py run`. CPU, recorded data. o(L): share of the unit\'s never-labelled training '
          'pixels (200 tiles, mean of three draws) that published SegEarth-OV3 labels L at the published tau. '
          'Outcome: IoU under the anchor A minus under the free negatives N, per labelled class '
          '(`results/sam3ft/sam3ft_anchor.json`).', '',
          '| | | prediction | measured | |', '|---|---|---|---|---|']
    md += ['| %s | %s | %s | %s | %s |' % (i, s, t, m, '✅' if v else '⛔') for i, s, t, m, v in pred]
    md += ['', '**Branch:** ' + ('R1 ✅: step 2 (GPU, one draw, hindsight-best per-word assignment vs max(A, N)) may be '
                                  'pre-registered with o(L) and its 0.10 cut fixed.' if R1 else
                                  'R1 ⛔: the per-word router is not supported by recorded data; candidate 1 stops as '
                                  'a method; A and N are reported as two remedies with their per-class costs.'), '',
           '| dataset | labelled class | o(L) | r(L) | IoU A | IoU N | A − N |', '|---|---|---|---|---|---|---|']
    for ds in DATASETS:
        for c, v in per[ds]['classes'].items():
            md.append('| %s | %s | %.3f | %.3f | %.2f | %.2f | %s |' % (
                ds, c, v['o'], v['r'], v['A'], v['N'], 'dropped' if v['delta'] is None else '%+.2f' % v['delta']))
    md += ['', 'Never-labelled classes: ' + '; '.join('%s %s' % (ds, ', '.join(per[ds]['U'])) for ds in DATASETS)]
    (out / 'SCORECARD_s1.md').write_text('\n'.join(md) + '\n')
    (out / 'route_s1.json').write_text(json.dumps(dict(per=per, rho=rho, p=p, r2=d2, within=within,
                                                       predictions={i: bool(v) for i, _, _, _, v in pred}), indent=1))
    print('\n'.join(md[:12]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--out', default=str(REPO / 'results/route'))
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    run(a)


if __name__ == '__main__':
    main()
