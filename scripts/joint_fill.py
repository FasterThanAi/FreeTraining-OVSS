#!/usr/bin/env python3
"""Joint-query consistency: can a zero-label rule fill the gaps of the per-class SAM 3 map?

Pre-registration: prereg/predict_joint_fill.md. Stage 1 (this file, CPU): the ceiling, from the recorded
SegEarth-OV3 caches. A "gap" is a pixel whose best real class scored below the published threshold and was sent
to the catch-all. A fill rule keeps the best class on some gaps instead.

  A        the published rule                       F_all  fill every gap (threshold 0)
  F_orc    fill exactly the gaps whose best class is right (the peeking oracle)
  F(r, f)  a selector that fills a share r of the right gaps and a share f of the wrong ones (expected confusion)

  python scripts/joint_fill.py selftest
  python scripts/joint_fill.py ceiling --out results/joint_fill --workers 16
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
REPO = Path(__file__).resolve().parent.parent
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NB = 200
RS = [0.25, 0.5, 0.75, 1.0]
FS = [0.0, 0.1, 0.25, 0.5, 1.0]
TOL = 0.005
K1_GAIN, K3_F, NEED = 3.0, 0.25, 3
_G = {}


def parts(H, tau, bg):
    """H (nc, nc, NB) [truth, best class, score bin] -> (C_A, D_right, D_wrong), each (nc, ncp): the published
    confusion, and what filling every right / every wrong gap adds to it."""
    nc = H.shape[0]
    ncp = max(nc, bg + 1)
    e = int(np.clip(np.rint(tau * NB), 0, NB))
    CA, DR, DW = (np.zeros((nc, ncp)) for _ in range(3))
    for p in range(nc):
        tot = H[:, p, :].sum(-1).astype(np.float64)
        if p == bg:
            CA[:, bg] += tot
            continue
        keep = H[:, p, e:].sum(-1).astype(np.float64)
        gap = tot - keep
        CA[:, p] += keep
        CA[:, bg] += gap
        right = np.zeros(nc)
        right[p] = gap[p]
        wrong = gap - right
        DR[:, p] += right
        DR[:, bg] -= right
        DW[:, p] += wrong
        DW[:, bg] -= wrong
    return CA, DR, DW


def miou(C, real):
    nc = C.shape[0]
    tp = C[np.arange(nc), np.arange(nc)]
    den = C.sum(1) + C.sum(0)[:nc] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(den > 0, 100.0 * tp / den, np.nan)
    return float(np.nanmean(v[real])), float(np.nanmean(v)), v


def _tile(job):
    import prompt_ceiling as pc
    from fair_eval import load_tile
    s, path, k = job
    return pc.hist_of(*load_tile(path, k)).astype(np.int64)


def run_dataset(ds, fair_dir, alt_root, workers):
    import multiprocessing as mp
    import prompt_ceiling as pc
    S = pc.selection(ds, fair_dir, alt_root, draw=0)
    nc, bg, real, tau = S['nc'], S['bg'], S['real'], S['tau']
    ev = sorted(S['ev'])
    jobs = [(s, S['files_ev'][s], S['k']) for s in ev]
    H = np.zeros((nc, nc, NB), np.int64)
    with mp.get_context('fork').Pool(workers) as pool:
        for h in pool.imap_unordered(_tile, jobs, chunksize=8):
            H += h
    CA, DR, DW = parts(H, tau, bg)
    A = miou(CA, real)
    if abs(A[0] - S['s0']['A_land']) > TOL:
        raise SystemExit('⛔ G-A: %s: %.3f, the record says %.3f' % (ds, A[0], S['s0']['A_land']))
    n = float(H.sum())
    grid = {'%.2f_%.2f' % (r, f): miou(CA + r * DR + f * DW, real)[:2] for r in RS for f in FS}
    be = {}
    for r in RS:                                   # largest false-fill share at which the rule still beats A
        fs = np.linspace(0, 1, 201)
        ok = [f for f in fs if miou(CA + r * DR + f * DW, real)[0] > A[0]]
        be[str(r)] = float(max(ok)) if ok else float('nan')
    orc, allf = miou(CA + DR, real), miou(CA + DR + DW, real)
    return dict(dataset=ds, classes=S['rec']['classes'], real=real, tau=tau, n_ev=len(ev), gate=[A[0], S['s0']['A_land']],
                A=A[:2], F_all=allf[:2], F_orc=orc[:2], grid=grid, breakeven=be,
                gap_share=float((DR[:, :].clip(min=0).sum() + DW.clip(min=0).sum()) / n),
                gap_right=float(DR.clip(min=0).sum() / max(1.0, DR.clip(min=0).sum() + DW.clip(min=0).sum())),
                per_class=dict(A=[float(x) for x in A[2]], F_orc=[float(x) for x in orc[2]],
                               F_all=[float(x) for x in allf[2]]))


def predictions(R):
    dss = list(R)
    need = NEED if len(dss) >= 5 else max(1, -(-NEED * len(dss) // 5))
    P = []

    def add(pid, text, cells, k, star=False):
        P.append(dict(id=pid, text=text, cells=cells, passed=int(k), need=need, ok=bool(k >= need), star=star))

    c = {ds: R[ds]['F_orc'][0] - R[ds]['A'][0] for ds in dss}
    add('K1', 'ceiling: filling exactly the right gaps gains >= %+.1f land-cover, on >= 3 of 5' % K1_GAIN,
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(v >= K1_GAIN for v in c.values()), star=True)
    c = {ds: R[ds]['F_all'][0] - R[ds]['A'][0] for ds in dss}
    add('K2', 'filling every gap is not the answer: it gains less than +1.0, on >= 3 of 5',
        {ds: '%+.2f' % c[ds] for ds in dss}, sum(v < 1.0 for v in c.values()))
    c = {ds: R[ds]['breakeven']['0.5'] for ds in dss}
    add('K3', 'a mediocre selector is enough: one that finds half the right gaps still gains while it wrongly fills '
        'up to %d%% of the wrong ones, on >= 3 of 5' % round(100 * K3_F),
        {ds: ('%.0f%%' % (100 * c[ds]) if np.isfinite(c[ds]) else 'never') for ds in dss},
        sum(np.isfinite(v) and v >= K3_F for v in c.values()))
    return P


def branch(P):
    ok = {p['id']: p['ok'] for p in P}
    if not ok['K1']:
        return 'K1 fails: even perfect gap filling buys too little. The joint query is not run.'
    if ok['K3']:
        return 'K1 and K3 hold: the room is there and a mediocre selector would reach part of it. The joint query is run (stage 2).'
    return ('K1 holds, K3 fails: the room is there but only a precise selector reaches it. The joint query is run once '
            '(stage 2) with that requirement stated.')


def cmd_ceiling(a):
    R = {ds: run_dataset(ds, a.fair_dir, a.alt_root, a.workers) for ds in DATASETS}
    P = predictions(R)
    L = ['# Joint-query consistency, stage 1: the ceiling of gap filling', '',
         'Generated by `scripts/joint_fill.py ceiling`. Pre-registration: `prereg/predict_joint_fill.md`.',
         'Published SegEarth-OV3 (no labelled tile), the record\'s draw-0 evaluation tiles. Land-cover mIoU '
         '(catch-all excluded) unless marked full. Oracle rows peek at the truth.', '',
         '## Predictions', '', '| | prediction | ' + ' | '.join(R) + ' | passed | verdict |',
         '|---|---|' + '---|' * (len(R) + 2)]
    for p in P:
        L.append('| %s%s | %s | %s | %d (need %d) | %s |' % (p['id'], ' ⭐' if p['star'] else '', p['text'],
                 ' | '.join(p['cells'][ds] for ds in R), p['passed'], p['need'], '✅' if p['ok'] else '⛔'))
    L += ['', '**Branch:** ' + branch(P), '', '## The gaps', '',
          '| dataset | pixels in gaps | of which the best class is right | A | fill all | fill the right ones | '
          'full: A / fill all / fill right |', '|---|---|---|---|---|---|---|']
    for ds, r in R.items():
        L.append('| %s | %.1f%% | %.1f%% | %.2f | %.2f (%+.2f) | %.2f (%+.2f) | %.2f / %.2f / %.2f |' % (
            ds, 100 * r['gap_share'], 100 * r['gap_right'], r['A'][0], r['F_all'][0], r['F_all'][0] - r['A'][0],
            r['F_orc'][0], r['F_orc'][0] - r['A'][0], r['A'][1], r['F_all'][1], r['F_orc'][1]))
    L += ['', '## What a selector must do (gain over A in land-cover mIoU)', '',
          'Rows: share of the right gaps it fills. Columns: share of the wrong gaps it also fills.', '']
    for ds, r in R.items():
        L += ['**%s** (break-even wrong-fill share at half the right gaps: %s)' % (
            ds, ('%.0f%%' % (100 * r['breakeven']['0.5'])) if np.isfinite(r['breakeven']['0.5']) else 'never'), '',
            '| right \\ wrong | ' + ' | '.join('%.0f%%' % (100 * f) for f in FS) + ' |', '|---|' + '---|' * len(FS)]
        for rr in RS:
            L.append('| %.0f%% | ' % (100 * rr) + ' | '.join('%+.2f' % (r['grid']['%.2f_%.2f' % (rr, f)][0] - r['A'][0])
                                                           for f in FS) + ' |')
        L.append('')
    L += ['## Per class (IoU): published / fill all / fill the right ones', '']
    for ds, r in R.items():
        L.append('- %s: ' % ds + '; '.join('%s %.1f / %.1f / %.1f' % (r['classes'][c], r['per_class']['A'][c],
                 r['per_class']['F_all'][c], r['per_class']['F_orc'][c]) for c in r['real']))
    L += ['', '## Gates', ''] + ['- %s: A %.3f, record %.3f (%d tiles)' % (ds, *r['gate'], r['n_ev']) for ds, r in R.items()]
    txt = '\n'.join(L) + '\n'
    print(txt)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'CEILING.md').write_text(txt)
    (out / 'ceiling.json').write_text(json.dumps(dict(results=R, predictions=P, branch=branch(P)), indent=1))


def selftest(a):
    from tau_oracle import confusion_at
    ok = True

    def check(c, msg):
        nonlocal ok
        print('  %s %s' % ('✅' if c else '⛔', msg))
        ok = ok and bool(c)

    rng = np.random.default_rng(0)
    for nc, bg in ((5, 0), (6, 5), (4, 4)):
        H = rng.integers(0, 50, (nc, nc, NB)).astype(np.int64)
        tau = 0.37
        CA, DR, DW = parts(H, tau, bg)
        ref = confusion_at(H, np.full(nc, tau), bg, NB)
        check(np.array_equal(CA, ref[:, :CA.shape[1]]), 'published confusion equals tau_oracle.confusion_at (%d classes, catch-all %d)' % (nc, bg))
        ref0 = confusion_at(H, np.zeros(nc), bg, NB)
        check(np.array_equal(CA + DR + DW, ref0[:, :CA.shape[1]]), 'filling every gap equals threshold 0')
        check(abs((CA + 0.3 * DR + 0.7 * DW).sum() - H.sum()) < 1e-6 and (CA + DR).min() >= 0, 'every pixel is counted once under any selector')
        real = [c for c in range(nc) if c != bg]
        check(miou(CA + DR, real)[0] >= miou(CA, real)[0], 'the oracle fill never lowers land-cover mIoU')
    R = {ds: dict(A=[50, 48], F_orc=[56, 55], F_all=[49, 44], breakeven={'0.5': 0.4}) for ds in DATASETS}
    v = {p['id']: p['ok'] for p in predictions(R)}
    check(v == dict(K1=True, K2=True, K3=True), 'verdicts follow the bars')
    for ds in DATASETS[:3]:
        R[ds]['F_orc'] = [51, 50]
    check(not predictions(R)[0]['ok'] and 'not run' in branch(predictions(R)), 'K1 failing stops stage 2')
    print('JOINT-FILL-SELFTEST %s' % ('PASS' if ok else 'FAIL'))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    c = sp.add_parser('ceiling')
    c.add_argument('--fair-dir', default=str(REPO / 'results' / 'fair'))
    c.add_argument('--alt-root', default='~/outputs/resolve_hist')
    c.add_argument('--out', required=True)
    c.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    {'selftest': selftest, 'ceiling': cmd_ceiling}[a.cmd](a)


if __name__ == '__main__':
    main()
