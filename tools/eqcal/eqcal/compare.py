"""Compare several methods under equal calibration on identical tiles and draws."""
import json
from pathlib import Path

import numpy as np

from . import stats


def load(path):
    p = Path(path).expanduser()
    res = json.loads(p.read_text())
    arr = np.load(p.with_suffix('.npz'))
    return res, arr


def check_same(runs):
    r0 = runs[0][0]
    for res, _ in runs[1:]:
        if res['tiles'] != r0['tiles']:
            raise SystemExit(f"{res['name']} and {r0['name']} were run on different tiles; fatal")
        if len(res['seeds']) != len(r0['seeds']):
            raise SystemExit('different numbers of calibration draws; fatal')
        for a, b in zip(res['seeds'], r0['seeds']):
            if (a['cal_digest'], a['ev_digest']) != (b['cal_digest'], b['ev_digest']):
                raise SystemExit(f"{res['name']}: calibration draws differ from {r0['name']}; run both with "
                                 f"the same --calib, --seeds and scene options; fatal")
            if a['gt_digest'] != b['gt_digest']:
                raise SystemExit(f"{res['name']}: ground truth differs from {r0['name']} (pixel grid or "
                                 f"labels); fatal")
        if res['bg'] != r0['bg'] or len(res['classes']) != len(r0['classes']):
            raise SystemExit('the methods do not share a label set (class count / catch-all); fatal')


def pair(ra, rb, level=0.95):
    """Paired difference a - b: at rung A over all tiles (scene jackknife), and at rung C per draw
    (scene jackknife within each draw's evaluation tiles). The rung-C SE is the mean of the per-draw
    SEs, an upper bound on the SE of the draw mean (draws are not independent)."""
    (a, A), (b, B) = ra, rb
    land = stats.land_of(a['bg'])
    sid = A['sid']
    eA, sA, G = stats.jackknife_pair(A['CA'], B['CA'], sid, land)
    lo, hi = stats.interval(eA, sA, G, level)
    eC, sC, gC = [], [], []
    for k in range(A['CC'].shape[0]):
        m = A['inev'][k]
        e, s, g = stats.jackknife_pair(A['CC'][k, m], B['CC'][k, m], sid[m], land)
        eC.append(e), sC.append(s), gC.append(g)
    e, s = float(np.mean(eC)), float(np.mean(sC))
    loC, hiC = stats.interval(e, s, min(gC), level)
    return dict(A=eA, A_ci=[lo, hi], A_sig=bool(lo > 0 or hi < 0), C=e, C_ci=[loC, hiC],
                C_sig=bool(loC > 0 or hiC < 0), C_draws=eC, scenes=G)


def compare(paths, ref=None):
    runs = [load(p) for p in paths]
    check_same(runs)
    names = [r[0]['name'] or Path(p).stem for r, p in zip(runs, paths)]
    if len(set(names)) != len(names):
        raise SystemExit(f'method names are not unique: {names}')
    A = [r[0]['land_A_all_tiles'] for r in runs]
    C = [float(np.mean([s['C_land'] for s in r[0]['seeds']])) for r in runs]
    out = dict(methods=names, A=A, C=C, kendall_A_C=stats.kendall_tau(A, C),
               spread_A=max(A) - min(A), spread_C=max(C) - min(C), pairs=[])
    if ref is not None:
        if ref not in names:
            raise SystemExit(f'--ref {ref} is not one of {names}')
        prs = [(i, names.index(ref)) for i in range(len(names)) if names[i] != ref]
    else:                                           # adjacent methods in published (rung A) order
        o = list(np.argsort(A)[::-1])
        prs = [(o[i], o[i + 1]) for i in range(len(o) - 1)]
    for i, j in prs:
        p = pair(runs[i], runs[j])
        p.update(a=names[i], b=names[j])
        out['pairs'].append(p)
    return out


def card(cmp):
    L = ['# Equal-calibration comparison\n',
         'Land-cover mIoU. A = each method at its published threshold (all evaluation tiles); '
         'C = both levers fitted on the same labelled tiles for every method (mean of draws).\n',
         '| method | A | rank A | C | rank C |', '|---|---|---|---|---|']
    rA = {n: k + 1 for k, n in enumerate(sorted(cmp['methods'], key=lambda n: -cmp['A'][cmp['methods'].index(n)]))}
    rC = {n: k + 1 for k, n in enumerate(sorted(cmp['methods'], key=lambda n: -cmp['C'][cmp['methods'].index(n)]))}
    for n, a, c in zip(cmp['methods'], cmp['A'], cmp['C']):
        L.append(f'| {n} | {a:.2f} | {rA[n]} | {c:.2f} | {rC[n]} |')
    L.append(f"\nKendall τ between the two orders: **{cmp['kendall_A_C']:+.2f}**; spread (best − worst) "
             f"{cmp['spread_A']:.2f} at A, {cmp['spread_C']:.2f} at C.\n")
    L.append('| a − b | at published thresholds | 95% scene interval | under equal calibration | 95% scene interval | reading |')
    L.append('|---|---|---|---|---|---|')
    for p in cmp['pairs']:
        if p['A_sig'] and not p['C_sig']:
            rd = '⚠️ resolved at A, not after equal calibration: the gap is not shown to survive calibration'
        elif p['A'] * p['C'] < 0 and p['C_sig']:
            rd = '⛔ order reverses under equal calibration'
        elif p['C_sig']:
            rd = 'survives equal calibration'
        else:
            rd = 'not resolved at the scene unit'
        L.append(f"| {p['a']} − {p['b']} | {p['A']:+.2f} | [{p['A_ci'][0]:+.2f}, {p['A_ci'][1]:+.2f}] | "
                 f"{p['C']:+.2f} | [{p['C_ci'][0]:+.2f}, {p['C_ci'][1]:+.2f}] | {rd} |")
    L.append('\nIntervals are delete-one-scene jackknife t intervals on paired differences; the rung-C '
             'interval uses the mean of the per-draw standard errors, which is conservative.')
    return '\n'.join(L) + '\n'
