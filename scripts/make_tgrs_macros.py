#!/usr/bin/env python
"""Write paper_equal/numbers_tgrs.tex: the final-review GPU programme (docs/TGRS_PLAN.md) and the deferral-added
diagnostic. No number is typed by hand; every macro is read from a results file (the one cited constant, ConceptBank's
reported LoveDA score, is marked).
  python scripts/make_tgrs_macros.py           # writes the file
  python scripts/make_tgrs_macros.py --check   # self-test against cells of the scorecards and summaries
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = [('loveda', 'Love'), ('potsdam', 'Pots'), ('vaihingen', 'Vai'), ('uavid', 'Uav'), ('dlrsd', 'Dlr')]
DS3 = DS[:3]
CB_REPORTED = 49.4   # cited: ConceptBank's reported LoveDA mIoU (Pei et al., arXiv 2602.06333; G-repro target)


WORDS = dict(zip('123456789', ['One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))


def lab(pid):
    """prediction id -> letters only (E3 -> EThree)."""
    return ''.join(WORDS.get(ch, ch) for ch in pid)


def sg(x, d=2):
    s = '%+.*f' % (d, x)
    return s.replace('-', '\\(-\\)') if s.startswith('-') else s


def ci(v, d=2):
    return '[%s, %s]' % (sg(v[1], d), sg(v[2], d))


def flip(v):
    return [-v[0], -v[2], -v[1]] + list(v[3:])


def load(rel):
    return json.load(open(os.path.join(ROOT, rel)))


def build():
    M = {}

    def put(name, val):
        if not re.fullmatch('[A-Za-z]+', name):
            raise SystemExit('bad macro name %s' % name)
        M[name] = val

    def put_ci(name, v):
        put(name, sg(v[0]))
        put(name + 'CI', ci(v))
    verdict = lambda ok: 'passed' if ok else 'failed'  # noqa: E731

    # ---------------- SEED
    s = load('results/seeds3/seeds3.json')
    res = 0
    for ds, t in DS:
        r = s['per'][ds]
        put('tgSeedLead' + t, r['leader'])
        put('tgSeedRun' + t, r['runner'])
        put_ci('tgSeedLeadDiff' + t, r['lead_run'])
        put_ci('tgSeedBestFS' + t, r['best_FS'])
        put('tgSeedBest' + t, r['best'])
        put_ci('tgSeedFTFS' + t, r['FT_FS'])
        res += r['lead_run'][1] > 0 or r['lead_run'][2] < 0
    put('tgSeedResolvedN', str(res))
    every = 0
    for ds, _ in DS:
        r = s['per'][ds]
        if not (r['lead_run'][1] > 0):
            continue
        per = r['per']['land']
        every += all(sum(per['%s|d%d|s%d' % (r['leader'], d, sd)] - per['%s|d%d|s%d' % (r['runner'], d, sd)]
                         for d in (0, 1, 2)) > 0 for sd in (1, 2, 3))
    put('tgSeedEverySeedN', str(every))
    for arm in ('LR', 'FTES', 'FTS'):
        put('tgSeedLead%sN' % arm, str(sum(s['per'][ds]['leader'] == arm and s['per'][ds]['lead_run'][1] > 0 for ds, _ in DS)))
    put('tgSeedUnresolved', ', '.join(dict(DS)[ds] if False else {'loveda': 'LoveDA', 'potsdam': 'Potsdam', 'vaihingen': 'Vaihingen',
                                               'uavid': 'UAVid', 'dlrsd': 'DLRSD'}[ds]
                                      for ds, _ in DS if s['per'][ds]['lead_run'][1] <= 0 <= s['per'][ds]['lead_run'][2]))
    bfs = [s['per'][ds]['best_FS'][0] for ds, _ in DS]
    ftfs = [s['per'][ds]['FT_FS'][0] for ds, _ in DS]
    put('tgSeedBestFSMin', sg(min(bfs)))
    put('tgSeedBestFSMax', sg(max(bfs)))
    put('tgSeedFTFSMin', sg(min(ftfs)))
    put('tgSeedFTFSMax', sg(max(ftfs)))
    put('tgSeedBelowFT', str(s['below']['FT']))
    put('tgSeedBelowLR', str(s['below']['LR']))
    for p in s['predictions']:
        put('tgSeed' + lab(p['id']), verdict(p['ok']))

    # ---------------- CB
    c = load('results/cb_equal/cb_equal.json')
    for b, tb in (('n5', 'V'), ('n25', 'XXV'), ('n200', 'CC')):
        arm = 'FTS' if b == 'n200' else 'FT'
        vals = []
        for ds, t in DS3:
            r = c['per'][ds][b]
            put('tgCb' + t + tb, '%.2f' % r['land']['CB'])
            put_ci('tgCbFTCB' + t + tb, r['FT_CB'])
            put_ci('tgCbPA' + t + tb, flip(r['P_A_CB']))         # CB − P_A
            if b == 'n200':
                put_ci('tgCbFTSCB' + t + tb, r['FTS_CB'])
            vals.append(r[arm + '_CB'][0])
        put('tgCbAdaptMin' + tb, sg(min(vals)))
        put('tgCbAdaptMax' + tb, sg(max(vals)))
    for p in c['predictions']:
        put('tgCb' + lab(p['id']), verdict(p['ok']))
    pilot = open(os.path.join(ROOT, 'results/cb_equal/pilot.txt')).read()
    put('tgCbRepro', re.search(r'mIoU ([0-9.]+)', pilot).group(1))
    put('tgCbReported', '%.1f' % CB_REPORTED)
    rel = load('results/cb_equal/released.json')['per']
    put('tgCbRelLand', '%.2f' % rel['n25']['land']['CBrel'])
    put('tgCbPALand', '%.2f' % rel['n25']['land']['P_A'])
    put_ci('tgCbRelPA', rel['n25']['CBrel_PA'])
    put_ci('tgCbFTRelXXV', rel['n25']['FT_CBrel'])
    put_ci('tgCbFTRelCC', rel['n200']['FT_CBrel'])

    # ---------------- FSS controls
    f = load('results/fss_controls/fss_controls.json')
    sup = load('results/fss_controls/support_d0.json')['per']
    npos = 0
    for ds, t in DS:
        r = f['per'][ds]
        put_ci('tgFssGeo' + t, r['FSM_PA'])
        put_ci('tgFssSup' + t, r['FSA_FSM'])
        put_ci('tgFssSupE' + t, sup[ds]['FSA_FSE'])
        put_ci('tgFssCanvas' + t, sup[ds]['FSE_PA'])
        npos += r['FSA_FSM'][1] > 0
    put('tgFssSupPosN', str(npos))
    q = f['per']['loveda']
    put('tgFssQueryW', str(q['query_rect'][0]))
    put('tgFssQueryH', str(q['query_rect'][1]))
    for p in f['predictions']:
        if p['ok'] is not None:
            put('tgFss' + lab(p['id']), verdict(p['ok']))

    # ---------------- GEO
    g = load('results/geo/geo.json')
    for arm, t in (('FT', 'FT'), ('LR', 'LR'), ('FS', 'FS'), ('P_C', 'PC')):
        put_ci('tgGeo' + t, g['per'][arm]['delta'])
    put_ci('tgGeoFTPC', g['per']['FT_minus_P_C'])
    put_ci('tgGeoLRPC', g['per']['LR_minus_P_C'])
    put('tgGeoPA', '%.2f' % g['per']['P_A'])
    cpa = g['per']['FT']['conc_PA']
    put('tgGeoConcAboveN', str(sum(v[1] > 0 for v in cpa.values())))
    put('tgGeoConcN', str(len(cpa)))
    put('tgGeoConcPAMin', sg(min(v[0] for v in cpa.values())))
    put('tgGeoConcPAMax', sg(max(v[0] for v in cpa.values())))
    put('tgGeoTiles', '24')  # the pre-registered selection size (prereg/predict_geo_sampling.md)
    for p in g['predictions']:
        put('tgGeo' + lab(p['id']), verdict(p['ok']))

    # ---------------- HELD
    h = load('results/held/held.json')
    rows = [h['per'][ds][pt] for ds, _ in DS for pt in ('0', '1', '2')]
    ftu = [r['FT_P_U'] for r in rows]
    put('tgHeldCells', str(len(rows)))
    put('tgHeldFTHarmN', str(sum(v[2] < 0 for v in ftu)))
    put('tgHeldFTPUMin', sg(min(v[0] for v in ftu)))
    put('tgHeldFTPUMax', sg(max(v[0] for v in ftu)))
    dfu = [r['DFT_P_U'][0] for r in rows]
    put('tgHeldDFTPUMin', sg(min(dfu)))
    put('tgHeldDFTPUMax', sg(max(dfu)))
    put('tgHeldDFTKeepN', str(sum(x >= -1.0 for x in dfu)))
    dh = [r['DFT_FT_H'] for r in rows]
    put('tgHeldDFTFTHMin', sg(min(v[0] for v in dh)))
    put('tgHeldDFTFTHMax', sg(max(v[0] for v in dh)))
    put('tgHeldDFTFTHPosN', str(sum(v[1] > 0 for v in dh)))
    a = [v[0] for v in ftu]
    b = [v[0] for v in dh]
    rank = lambda x: [sorted(x).index(v) + 1 for v in x]  # noqa: E731  (no ties in these values)
    ra, rb = rank(a), rank(b)
    n = len(a)
    rho = 1 - 6 * sum((p - q) ** 2 for p, q in zip(ra, rb)) / (n * (n * n - 1))
    put('tgHeldRho', sg(rho))
    for p in h['predictions']:
        put('tgHeld' + lab(p['id']), verdict(p['ok']))
        put('tgHeld' + lab(p['id']) + 'Counts', ', '.join(str(x) for x in p['counts']))

    # ---------------- deferral-added pixels
    d = load('results/defer_added/defer_added.json')
    cells = [(ds, cl, v) for ds in d for cl, v in d[ds].items()]
    put('tgDefCells', str(len(cells)))
    put('tgDefSmallShareN', str(sum(v['share'] < 0.05 for _, _, v in cells)))
    ship, veg = d['dlrsd']['ship'], d['uavid']['vegetation']
    put('tgDefShipIoU', sg(ship['dIoU_mean']))
    put('tgDefShipPrec', '%.1f' % (100 * ship['precision']))
    put('tgDefShipShare', '%.1f' % (100 * ship['share']))
    put('tgDefVegIoU', sg(veg['dIoU_mean']))
    put('tgDefVegPrec', '%.1f' % (100 * veg['precision']))
    return M


def write(M):
    L = ['% generated by scripts/make_tgrs_macros.py; do not edit']
    L += ['\\newcommand{\\%s}{%s}' % (k, v) for k, v in sorted(M.items())]
    out = os.path.join(ROOT, 'paper_equal', 'numbers_tgrs.tex')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('wrote %s (%d macros)' % (out, len(M)))


def check():
    M = build()
    ok = []

    def chk(c, m):
        ok.append(bool(c))
        print(('  ✅ ' if c else '  ⛔ ') + m)
    card = open(os.path.join(ROOT, 'results/seeds3/SCORECARD.md')).read()
    chk('+1.36 [+0.48, +2.35] (LR − FTES)' in card and M['tgSeedLeadDiffPots'] == '+1.36' and M['tgSeedLeadPots'] == 'LR',
        'seed: Potsdam leader and difference equal the scorecard')
    chk(M['tgSeedResolvedN'] == '4' and M['tgSeedEverySeedN'] == '4', 'seed: leader resolved on 4 of 5, winning every seed there')
    chk(M['tgSeedEThree'] == 'failed' and M['tgSeedEOne'] == 'passed', 'seed verdicts as in the card')
    cb = open(os.path.join(ROOT, 'results/cb_equal/SCORECARD.md')).read()
    chk('+5.85 [+4.59, +7.07]' in cb and M['tgCbFTCBLoveXXV'] == '+5.85', 'CB: LoveDA FT − CB at 25 equals the card')
    chk('-0.84 [-1.80, +0.04]' in cb and M['tgCbPALoveXXV'] == '+0.84' and M['tgCbPALoveXXVCI'] == '[\\(-\\)0.04, +1.80]',
        'CB: CB − P_A is the sign flip of the card\'s P_A − CB, interval flipped')
    chk(M['tgCbRepro'] == '49.38' and M['tgCbRelPA'] == '+2.06' and M['tgCbFTRelXXV'] == '+4.63', 'CB: pilot and released bank')
    fs = open(os.path.join(ROOT, 'results/fss_controls/SCORECARD.md')).read()
    chk('+3.89 [+3.06, +4.74]' in fs and M['tgFssSupPots'] == '+3.89' and M['tgFssSupPosN'] == '2', 'FSS: support effect and count')
    chk(M['tgFssSupEDlr'] == '+8.44' and M['tgFssQueryH'] == '404', 'FSS: descriptive FSA − FSE and query size')
    geo = open(os.path.join(ROOT, 'results/geo/SCORECARD.md')).read()
    chk('+2.50 [+1.02, +4.04]' in geo and M['tgGeoFT'] == '+2.50' and M['tgGeoConcAboveN'] == '4', 'GEO: FT effect and G3 count')
    hc = open(os.path.join(ROOT, 'results/held/SCORECARD.md')).read()
    chk('[5, 4, 3]' in hc and M['tgHeldQFourCounts'] == '5, 4, 3' and M['tgHeldQFour'] == 'failed', 'held: Q4 counts and verdict')
    chk(M['tgHeldRho'] == '\\(-\\)0.94' and M['tgHeldFTHarmN'] == '13' and M['tgHeldDFTKeepN'] == '15',
        'held: rho, harmed cells, deferral within 1.0 on all cells')
    da = open(os.path.join(ROOT, 'results/defer_added/SUMMARY.md')).read()
    chk('| dlrsd | ship | 12639 | 11694 | 0.925 | 0.3049 | +4.58 |' in da and M['tgDefShipIoU'] == '+4.58' and
        M['tgDefSmallShareN'] == '12' and M['tgDefCells'] == '14', 'deferral-added: ship row and share count')
    chk(all(re.fullmatch('[A-Za-z]+', k) for k in M), 'macro names are letters only')
    print('TGRS-MACROS-CHECK', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


if __name__ == '__main__':
    if '--check' in sys.argv:
        sys.exit(0 if check() else 1)
    write(build())
