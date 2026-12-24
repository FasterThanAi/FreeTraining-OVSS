"""Scorecard for pricing a TRAINED open-vocabulary remote-sensing segmenter, RSKT-Seg, against training-free SAM 3
(prereg/predict_rskt_price.md). Reads the fair-eval records (results/fair/<ds>_{SegEarth-OV3,RSKT-Seg}.json) and the
label-value runs (results/rskt/<ds>.json); writes the scorecard from the prediction list. CPU, numpy only.

    python scripts/rskt_price.py selftest
    python scripts/rskt_price.py score --fair-dir results/fair --lv-dir results/rskt --md results/rskt/SCORECARD.md \\
        --json results/rskt/rskt_price.json
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage0_ceiling import CONCEPT  # noqa: E402  (the strict concept map, fixed 6 Nov)

DS4 = ['loveda', 'potsdam', 'vaihingen', 'uavid']
SAM, RSKT = 'SegEarth-OV3', 'RSKT-Seg'
# RSKT-Seg's released model is trained on DLRSD; a class is SEEN if its concept is one of DLRSD's (strict map)
DLRSD_CLASSES = ['airplane', 'bare soil', 'buildings', 'cars', 'chaparral', 'court', 'dock', 'field', 'grass',
                 'mobile home', 'pavement', 'sand', 'sea', 'ship', 'tanks', 'trees', 'water']
SEEN = sorted({CONCEPT[c] for c in DLRSD_CLASSES if c in CONCEPT})


def mean_key(rec, k):
    return float(np.mean([s[k] for s in rec['seeds']]))


def per_class(rec, k):
    return np.mean([s[k] for s in rec['seeds']], 0)


def num(x):
    return math.inf if x == 'inf' else float(x)


def fmt_lev(x):
    x = num(x)
    return '>200' if math.isinf(x) else ('0' if x == 0 else ('<1' if x < 1 else '%.0f' % x))


def collect(fair_dir, lv_dir, dsets=DS4):
    out = {}
    for ds in dsets:
        S = json.loads((Path(fair_dir) / ('%s_%s.json' % (ds, SAM))).read_text())
        R = json.loads((Path(fair_dir) / ('%s_%s.json' % (ds, RSKT))).read_text())
        if S['classes'] != R['classes'] or S['real'] != R['real'] or S['bg'] != R['bg']:
            raise SystemExit('⛔ %s: the two records do not share one label space' % ds)
        if [x['ev_digest'] for x in S['seeds']] != [x['ev_digest'] for x in R['seeds']] or \
                [x['cal_digest'] for x in S['seeds']] != [x['cal_digest'] for x in R['seeds']]:
            raise SystemExit('⛔ V0: %s: the two records were not scored on the same draws' % ds)
        LV = json.loads((Path(lv_dir) / ('%s.json' % ds)).read_text())
        cells = {(c['older'], c['newer']): c for c in LV['cells']}
        row = dict(classes=S['classes'], real=S['real'])
        for tag, rec in (('S', S), ('R', R)):
            for k in ('A_land', 'B_land', 'C_land', 'A_full', 'C_full'):
                row['%s_%s' % (tag, k)] = mean_key(rec, k)
            row[tag + '_Ac'] = per_class(rec, 'A').tolist()
            row[tag + '_Cc'] = per_class(rec, 'C').tolist()
        row['lev_S_to_R'] = cells[(SAM, RSKT)]['lev'] if (SAM, RSKT) in cells else None
        row['lev_R_to_S'] = cells[(RSKT, SAM)]['lev'] if (RSKT, SAM) in cells else None
        row['seen'] = [S['classes'][c] for c in S['real'] if CONCEPT.get(S['classes'][c].lower()) in SEEN]
        out[ds] = row
    return out


def cells_of(res, seen, key='A'):
    """(dataset, class, SAM 3 IoU - RSKT-Seg IoU) over real classes that are seen (True) or unseen (False)."""
    v = []
    for ds, r in res.items():
        for c in r['real']:
            name = r['classes'][c]
            if (name in r['seen']) == seen:
                v.append((ds, name, r['S_%sc' % key][c] - r['R_%sc' % key][c]))
    return v


def predictions(res):
    dA = {d: r['S_A_land'] - r['R_A_land'] for d, r in res.items()}
    dC = {d: r['S_C_land'] - r['R_C_land'] for d, r in res.items()}
    un, se = cells_of(res, False), cells_of(res, True)
    un_g, se_g = [x[2] for x in un], [x[2] for x in se]
    lead = [d for d in res if dA[d] < 0]
    t5 = [num(res[d]['lev_S_to_R']) for d in lead]
    fmt = lambda v: ', '.join('%s %+.2f' % (d, x) for d, x in v.items())  # noqa: E731
    P = [('T1', '⭐', 'training-free SAM 3 beats the trained RSKT-Seg at both published settings: SegEarth-OV3 A − RSKT-Seg A '
          '> 0 on ≥ 3 of 4 datasets (land-cover mIoU)', fmt(dA), sum(v > 0 for v in dA.values()) >= 3),
         ('T2', '⭐', 'it also beats it on classes RSKT-Seg never trained on: unseen-class IoU difference (SAM 3 − RSKT-Seg, '
          'published settings) has mean > 0 and is positive on ≥ 2/3 of the (dataset, class) cells',
          '%d cells, mean %+.2f, positive on %d' % (len(un_g), float(np.mean(un_g)) if un_g else float('nan'),
                                                   sum(x > 0 for x in un_g)),
          bool(un_g) and np.mean(un_g) > 0 and sum(x > 0 for x in un_g) >= 2 * len(un_g) / 3),
         ('T3', '', 'RSKT-Seg\'s training shows where it was trained: the SAM 3 lead is smaller on seen than on unseen classes',
          'seen %d cells mean %+.2f, unseen mean %+.2f' % (len(se_g), float(np.mean(se_g)) if se_g else float('nan'),
                                                         float(np.mean(un_g)) if un_g else float('nan')),
          bool(se_g) and bool(un_g) and np.mean(se_g) < np.mean(un_g)),
         ('T4', '', 'the order survives equal calibration: SegEarth-OV3 C − RSKT-Seg C > 0 on ≥ 3 of 4', fmt(dC),
          sum(v > 0 for v in dC.values()) >= 3),
         ('T5', '', 'where RSKT-Seg leads at the published settings, SAM 3 matches it with ≤ 200 labelled tiles',
          ('; '.join('%s LEV %s' % (d, fmt_lev(res[d]['lev_S_to_R'])) for d in lead)) if lead else
          'not applicable: RSKT-Seg leads on no dataset', (all(x <= 200 for x in t5)) if lead else None)]
    return [(k, st, p, m, None if o is None else bool(o)) for k, st, p, m, o in P]


def branch(ok):
    if ok['T1'] and ok['T2']:
        return ('T1 ✅ T2 ✅: training on another remote-sensing benchmark\'s labels does not buy what SAM 3 has without '
                'them, on these four benchmarks. It enters the audit paper as a priced trained step.')
    if not ok['T1']:
        return ('T1 ⛔: the trained model leads on at least two benchmarks; its lead is priced in SAM 3 calibration '
                'tiles (T5) and enters the price list as a trained step.')
    return ('T1 ✅ T2 ⛔: SAM 3 leads overall but not on unseen classes; reported as such, with the per-class table.')


def cmd_score(a):
    res = collect(a.fair_dir, a.lv_dir)
    P = predictions(res)
    ok = {k: o for k, _, _, _, o in P}
    mark = lambda o: 'n/a' if o is None else ('✅' if o else '⛔')  # noqa: E731
    L = ['# Pricing a trained open-vocabulary segmenter: scorecard (prereg/predict_rskt_price.md)', '',
         'Generated by `scripts/rskt_price.py score`. RSKT-Seg (ViT-L, released DLRSD weights) and SegEarth-OV3 on the '
         'same tiles, ground truth and three calibration draws. Land-cover (real-class) mIoU unless marked full; '
         'A = published setting, B = per-class thresholds on 200 labelled tiles, C = thresholds and scale.', '',
         'Seen concepts (in DLRSD, strict map): ' + ', '.join(SEEN) + '.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, mark(o)) for k, st, p, m, o in P]
    L += ['', '**Branch:** ' + branch(ok), '',
          '| dataset | SAM 3 A | RSKT A | SAM 3 B | RSKT B | SAM 3 C | RSKT C | full A: SAM 3 / RSKT | LEV SAM 3 → RSKT | '
          'LEV RSKT → SAM 3 |', '|---|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f / %.2f | %s | %s |' % (
            ds, r['S_A_land'], r['R_A_land'], r['S_B_land'], r['R_B_land'], r['S_C_land'], r['R_C_land'],
            r['S_A_full'], r['R_A_full'], fmt_lev(r['lev_S_to_R']) if r['lev_S_to_R'] is not None else '—',
            fmt_lev(r['lev_R_to_S']) if r['lev_R_to_S'] is not None else '—'))
    L += ['', '| dataset | class | seen | SAM 3 A | RSKT A | SAM 3 C | RSKT C |', '|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        for c in r['real']:
            n = r['classes'][c]
            L.append('| %s | %s | %s | %.2f | %.2f | %.2f | %.2f |' % (ds, n, 'yes' if n in r['seen'] else 'no',
                                                                       r['S_Ac'][c], r['R_Ac'][c], r['S_Cc'][c],
                                                                       r['R_Cc'][c]))
    txt = '\n'.join(L) + '\n'
    print(txt)
    if a.md:
        Path(a.md).write_text(txt)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(per=res, seen=SEEN, predictions=[
            dict(id=k, star=st, prediction=p, measured=m, ok=o) for k, st, p, m, o in P]), indent=1))


# ============================================================================ self-test
def selftest(a):
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg)
        ok.append(bool(c))
    check(SEEN == ['building', 'car', 'grass', 'tree', 'water'], 'seen concepts from DLRSD (strict map): %s' % SEEN)
    tmp = Path(tempfile.mkdtemp(prefix='rsktp_'))
    try:
        fair, lv = tmp / 'fair', tmp / 'lv'
        fair.mkdir()
        lv.mkdir()
        real = json.loads((Path(__file__).resolve().parent.parent / 'results/fair/potsdam_SegEarth-OV3.json').read_text())

        def rec(name, shift, ds, cls_shift=None):
            r = dict(real, name=name, dataset=ds)
            seeds = []
            for s in real['seeds']:
                t = dict(s)
                for k in ('A_land', 'B_land', 'C_land', 'A_full', 'C_full'):
                    t[k] = s[k] + shift
                t['A'] = [x + (cls_shift[i] if cls_shift else shift) for i, x in enumerate(s['A'])]
                t['C'] = [x + shift for x in s['C']]
                seeds.append(t)
            r['seeds'] = seeds
            return r
        # RSKT-Seg 5 below everywhere; on seen classes (building, grass, tree, car) only 1 below; unseen road 5 below
        cs = [-5, -1, -1, -1, -1, 0]
        for ds in DS4:
            (fair / ('%s_%s.json' % (ds, SAM))).write_text(json.dumps(rec(SAM, 0, ds)))
            (fair / ('%s_%s.json' % (ds, RSKT))).write_text(json.dumps(rec(RSKT, -5, ds, cs)))
            (lv / ('%s.json' % ds)).write_text(json.dumps(dict(cells=[
                dict(older=SAM, newer=RSKT, lev=0.0), dict(older=RSKT, newer=SAM, lev='inf')])))
        res = collect(fair, lv)
        P = {k: o for k, _, _, _, o in predictions(res)}
        check(P['T1'] and P['T2'] and P['T3'] and P['T4'] and P['T5'] is None,
              'synthetic: SAM 3 ahead everywhere, more on unseen classes -> T1-T4 ✅, T5 not applicable')
        un = cells_of(res, False)
        check(len(un) == 4 and all(abs(x[2] - 5) < 1e-9 for x in un) and all(x[1] == 'road' for x in un),
              'the unseen cells are road on the four datasets, each +5.00')
        (fair / ('loveda_%s.json' % RSKT)).write_text(json.dumps(dict(rec(RSKT, -5, 'loveda', cs), seeds=[
            dict(s, ev_digest='x') for s in rec(RSKT, -5, 'loveda', cs)['seeds']])))
        try:
            collect(fair, lv)
            v0 = False
        except SystemExit:
            v0 = True
        check(v0, 'V0 stops when the two records were scored on different draws')
        out = tmp / 'sc.md'
        (fair / ('loveda_%s.json' % RSKT)).write_text(json.dumps(rec(RSKT, 2, 'loveda', None)))
        (lv / 'loveda.json').write_text(json.dumps(dict(cells=[dict(older=SAM, newer=RSKT, lev=12.0),
                                                               dict(older=RSKT, newer=SAM, lev=0.0)])))
        cmd_score(argparse.Namespace(fair_dir=fair, lv_dir=lv, md=out, json=tmp / 'x.json'))
        txt = out.read_text()
        check('| T5 |' in txt and 'loveda LEV 12' in txt and '✅ |' in txt.split('| T5 |')[1].split('\n')[0],
              'where RSKT-Seg leads (LoveDA, +2), T5 reads its price in SAM 3 tiles (12 ≤ 200 ✅)')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('RSKT-PRICE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('score')
    p.add_argument('--fair-dir', default='results/fair')
    p.add_argument('--lv-dir', default='results/rskt')
    p.add_argument('--md')
    p.add_argument('--json')
    a = ap.parse_args()
    {'selftest': selftest, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
