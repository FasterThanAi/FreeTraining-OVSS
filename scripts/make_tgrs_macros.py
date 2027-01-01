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
FULL = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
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
    put('tgHeldFTHarmN', str(sum(v[2] < 0 for v in ftu)))             # interval below zero
    put('tgHeldFTNegN', str(sum(v[0] < 0 for v in ftu)))              # mean below zero
    if not all(r['LR_P_U'][2] < 0 for r in rows):
        raise SystemExit('the text says that LoRA lowers them in every test, each interval below zero')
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

    # ---------------- read-through additions (22 Dec): seed cells whose interval contains zero
    names = dict(FT='the fine-tune', LR='LoRA', FTS='the fused fine-tune', FTES='the fused deeper fine-tune')
    over = [(ds, arm) for ds, _ in DS for arm in ('FT', 'LR', 'FTS', 'FTES') if s['per'][ds]['each_FS'][arm][1] <= 0]
    put('tgSeedOverlapN', str(len(over)))
    put('tgSeedArmCells', str(4 * len(DS)))
    put('tgSeedOverlapList', '; '.join('%s on %s' % (names[arm], ' and '.join(FULL[ds] for ds, a_ in over if a_ == arm))
                                       for arm in names if any(a_ == arm for _, a_ in over)))
    if any(s['per'][ds]['each_FS'][arm][0] <= 0 for ds, _ in DS for arm in names):
        raise SystemExit('an adapted arm has a mean at or below FS: the caption must change')

    # ---------------- HELD: labelled gain with and without deferral (30 points of the trade-off figure)
    kept = n_pts = 0
    for r in rows:
        P_ = r['mean']['FT_P']['Lab']
        for arm in ('FT', 'LR'):
            n_pts += 1
            kept += (r['mean'][arm + '_DX']['Lab'] - P_) >= (r['mean'][arm + '_X']['Lab'] - P_) - 0.5
    drop = sorted(r['mean'][arm + '_X']['Lab'] - r['mean'][arm + '_DX']['Lab'] for r in rows for arm in ('FT', 'LR'))
    put('tgHeldLabDropN', str(n_pts - kept))
    put('tgHeldLabDropLo', '%.1f' % drop[kept])
    put('tgHeldLabDropHi', '%.1f' % drop[-1])
    put('tgHeldLabKeepN', str(kept))
    put('tgHeldPts', str(n_pts))

    # ---------------- does the specification still matter after fine-tuning (results/spec_ft)
    sp = load('results/spec_ft/spec_ft.json')
    g25 = [v['ci']['gap_25'] for v in sp['per'].values()]
    g0 = [v['ci']['gap_zero'] for v in sp['per'].values()]
    put('tgSpecCells', str(len(g25)))
    put('tgSpecGapLo', sg(min(v[0] for v in g25)))
    put('tgSpecGapHi', sg(max(v[0] for v in g25)))
    put('tgSpecZeroLo', sg(min(v[0] for v in g0)))
    put('tgSpecZeroHi', sg(max(v[0] for v in g0)))
    put('tgSpecNullN', str(sum(v[1] <= 0 <= v[2] for v in g25)))
    uc = sp['per']['uavid']['ci']
    put_ci('tgSpecV', uc['gap_5'])
    put_ci('tgSpecNever', uc['U_never'])
    put_ci('tgSpecNeverLab', uc['U_lab'])

    # ---------------- pair-isolated deferral
    pi = [v['PI_DLR_H'][0] for v in load('results/pair_iso/pair_iso.json')['per'].values()]
    put('tgPairLo', sg(min(pi)))
    put('tgPairHi', sg(max(pi)))

    # ---------------- ConceptBank cost, from the run logs in results/cb_equal
    import glob
    txt = ''.join(open(f_).read() for f_ in sorted(glob.glob(os.path.join(ROOT, 'results/cb_equal/*_n*.txt'))))
    mins = [float(x) for x in re.findall(r'Total ([0-9.]+)m', txt)]
    sec = [float(x) for x in re.findall(r'PREDICT \w+ d\d: 300 tiles, ([0-9.]+) s/tile', txt)]
    gb = [float(x) for x in re.findall(r'PREDICT \w+ d\d: 300 tiles, [0-9.]+ s/tile, peak ([0-9.]+) GB', txt)]
    if len(mins) != 27 or len(sec) != 27:
        raise SystemExit('ConceptBank logs: %d build and %d predict lines, expected 27' % (len(mins), len(sec)))
    put('tgCbMinLo', '%.0f' % min(mins))
    put('tgCbMinHi', '%.0f' % max(mins))
    put('tgCbSecLo', '%.2f' % min(sec))
    put('tgCbSecHi', '%.2f' % max(sec))
    put('tgCbGB', '%.1f' % max(gb))

    # ---------------- headline: is the best use of the labels an adapted SAM 3 on every dataset at every budget?
    B, cur = {}, None
    for line in open(os.path.join(ROOT, 'benchmark/BASELINES.md')):
        m_ = re.match(r'## (\d+) labelled tiles', line)
        if m_:
            cur = m_.group(1)
        elif cur and line.startswith('| ') and not line.startswith('| arm'):
            c_ = [x.strip() for x in line.strip().strip('|').split('|')]
            B[(cur, c_[0])] = c_[2:]
    ADAPT = ('FT', 'FTE', 'FTS', 'FTES', 'LR', 'LRS')
    FROZEN = ('P_C', 'SS', 'FS', 'L_B', 'FSA', 'CB')
    ti = {}
    eq = open(os.path.join(ROOT, 'paper_equal/numbers_equal.tex')).read()
    for b_, tb in (('5', 'V'), ('25', 'XXV')):
        for i_, t_ in enumerate(('Love', 'Pots', 'Vaih')):
            v_ = re.search(r'\\newcommand\{\\eqTI%s%s\}\{([^}]*)\}' % (tb, t_), eq).group(1)
            ti[(b_, i_)] = float(v_.replace('\\(-\\)', '-').replace('$-$', '-'))
    val = lambda b_, arm, i_: (float(B[(b_, arm)][i_]) if (b_, arm) in B and B[(b_, arm)][i_] not in ('—', '') else None)  # noqa: E731
    wins = cells_ = 0
    lost = []
    for b_, tb in (('5', 'V'), ('25', 'XXV'), ('200', 'CC')):
        g_ = []
        for i_ in range(5):
            pa_ = val(b_, 'P_A', i_)
            ad = max(val(b_, a_, i_) - pa_ for a_ in ADAPT if val(b_, a_, i_) is not None)
            fr = [val(b_, a_, i_) - pa_ for a_ in FROZEN if val(b_, a_, i_) is not None] + ([ti[(b_, i_)]] if (b_, i_) in ti else [])
            wins += ad > max(fr)
            if ad <= max(fr):
                lost.append((b_, i_, ad, max(fr)))
            cells_ += 1
            g_.append(ad)
        put('tgBestGain%sLo' % tb, sg(min(g_)))
        put('tgBestGain%sHi' % tb, sg(max(g_)))
    # the text says: 14 of 15; in the remaining cell (LoveDA, 5 tiles) no use of the labels beats the zero-label model
    if len(lost) != 1 or lost[0][:2] != ('5', 0) or lost[0][3] >= 0:
        raise SystemExit('headline changed: cells not won by an adapted arm: %s' % lost)
    put('tgBestWins', str(wins))
    put('tgBestCells', str(cells_))
    hl = load('results/headline_ci/headline_ci.json')           # scripts/headline_ci.py: against every other use, each 95% interval above zero
    if sum(r['mean'] for r in hl.values()) != wins or [k for k, r in hl.items() if r['mean'] and not r['clear']] != ['potsdam/5']:
        raise SystemExit('the text names Potsdam with 5 tiles as the one win that is not clear')
    clear = {k for k, r in hl.items() if r['clear']}
    if {k for k, r in hl.items() if r['nested'][1] > 0} != clear or not {k for k in hl if not k.endswith('/5')} <= clear:
        raise SystemExit('the text says: the same cells when the choice is repeated in every resample, and all ten at 25 and 200 tiles')
    if not all(hl[ds + '/25']['one']['LR']['clear'] for ds, _ in DS):
        raise SystemExit('the text says that LoRA alone is clear on all five datasets at 25 tiles')
    put('tgLRMeanN', str(sum(r['one']['LR']['mean'] for r in hl.values())))
    put('tgLRClearN', str(sum(r['one']['LR']['clear'] for r in hl.values())))
    put('tgFTMeanN', str(sum(r['one']['FT']['mean'] for r in hl.values())))
    put('tgFTClearN', str(sum(r['one']['FT']['clear'] for r in hl.values())))
    what = dict(loveda='urban, rural; 0.3\\,m', potsdam='city, 5\\,cm', vaihingen='city, 9\\,cm, infrared', uavid='oblique video', dlrsd='17 classes', openearthmap='many regions')
    rows_ = []
    for ds, nm in [(d, FULL[d]) for d, _ in DS] + [('openearthmap', 'OpenEarthMap')]:
        sp = json.load(open(os.path.join(ROOT, 'benchmark/splits/%s.json' % ds)))
        n = {(len(d['ev']), len(d['ev300'])) for d in sp['draws']}
        sc = sorted({len({d['scene'][t] for t in d['ev300']}) for d in sp['draws']})
        if len(n) != 1:
            raise SystemExit('evaluation sets differ in size between draws: ' + ds)
        (a_, b_), = n
        if sp['grid_stride'] != (4 if ds == 'uavid' else 2):
            raise SystemExit('the text says: every second pixel, every fourth on UAVid')
        rows_.append('%s & %d & %d & %s & %d & %s \\\\' % (nm, a_, b_, str(sc[0]) if len(sc) == 1 else '%d--%d' % (sc[0], sc[-1]), sp['grid_stride'], what[ds]))
    put('tgDataRows', '\n'.join(rows_))
    put('tgBestClear', str(sum(r['clear'] for r in hl.values())))
    v = hl['potsdam/5']['vs']['TI']
    if hl['potsdam/5']['rival'] != 'TI':
        raise SystemExit('the text names textual inversion as the closest use there')
    put('tgBestUnclear', sg(v[0]))
    put('tgBestUnclearCI', '[%s, %s]' % (sg(v[1]), sg(v[2])))
    lead = [r['vs'][r['rival']][0] for k, r in hl.items() if not k.endswith('/5')]
    put('tgLeadLo', '%.1f' % min(lead))
    put('tgLeadHi', '%.1f' % max(lead))
    dl = [r['DLR_P_U'][0] for r in rows]
    put('tgHeldDLRKeepN', str(sum(x >= -1.0 for x in dl)))
    return M


def tables():
    """Supplement tables, each cell from a results file."""
    cell = lambda v: '%s %s' % (sg(v[0]), ci(v))  # noqa: E731
    T = {}

    def tab(name, cap, label, cols, head, body, wide=False):
        op, cl = ('\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{', '}') if wide else ('', '')
        T[name] = '\n'.join(['% generated by scripts/make_tgrs_macros.py; do not edit', '\\begin{table*}[t]\\centering\\footnotesize',
                             '\\caption{%s}' % cap, '\\label{%s}' % label, op + '\\begin{tabular}{%s}' % cols, '\\toprule',
                             ' & '.join(head) + ' \\\\', '\\midrule'] + [' & '.join(r) + ' \\\\' for r in body] +
                            ['\\bottomrule', '\\end{tabular}' + cl, '\\end{table*}', ''])
    s = load('results/seeds3/seeds3.json')['per']
    tab('seed', 'Three training seeds on three draws, 25 tiles: land-cover mIoU (mean of nine runs), each adapted arm minus '
        'the frozen fused model (FS), 95\\% intervals over scenes and seeds. The deeper fine-tune alone (FTE) and fused LoRA (LRS) were not retrained.', 'tab:s_seed3', 'lccccccccc',
        ['dataset', 'FS', 'FT', 'LR', 'FTS', 'FTES', 'FT \\(-\\) FS', 'LR \\(-\\) FS', 'FTS \\(-\\) FS', 'FTES \\(-\\) FS'],
        [[FULL[ds]] + ['%.2f' % s[ds]['mean']['land'][a] for a in ('FS', 'FT', 'LR', 'FTS', 'FTES')] +
         [cell(s[ds]['each_FS'][a]) for a in ('FT', 'LR', 'FTS', 'FTES')] for ds, _ in DS], True)
    c = load('results/cb_equal/cb_equal.json')['per']
    tab('cb', 'ConceptBank (CB) given only a budget\'s labelled tiles: land-cover mIoU and differences, mean of three draws, '
        '95\\% scene intervals. PA: zero-label model; PC: tuned; FS: frozen fused; FT: fine-tuned; LR: LoRA; FTS: fused '
        'fine-tune (not run at 5 tiles).', 'tab:s_cb', 'lcccccccc',
        ['dataset', '\\(n\\)', 'CB', 'CB \\(-\\) PA', 'PC \\(-\\) CB', 'FS \\(-\\) CB', 'FT \\(-\\) CB', 'LR \\(-\\) CB', 'FTS \\(-\\) CB'],
        [[FULL[ds], b[1:], '%.2f' % c[ds][b]['land']['CB'], cell(flip(c[ds][b]['P_A_CB']))] +
         [cell(c[ds][b][a + '_CB']) if a + '_CB' in c[ds][b] else '---' for a in ('P_C', 'FS', 'FT', 'LR', 'FTS')]
         for ds, _ in DS3 for b in ('n5', 'n25', 'n200')], True)
    f = load('results/fss_controls/fss_controls.json')['per']
    e = load('results/fss_controls/support_d0.json')['per']
    tab('fss', 'What the FSS-SAM3 canvas costs and what its example adds, land-cover mIoU with 95\\% scene intervals. '
        '``Resolution\'\': the query alone resized to the canvas strip, minus the zero-label model. ``Example\'\': FSS-SAM3 minus '
        'that control. Right, first draw only and descriptive: a black example on the same canvas minus the zero-label '
        'model (``layout\'\'), and FSS-SAM3 minus the black example (``content\'\').', 'tab:s_fssc', 'lccccc',
        ['dataset', 'tile', 'resolution', 'example', 'layout (draw 0)', 'content (draw 0)'],
        [[FULL[ds], '%d\\(\\times\\)%d' % tuple(f[ds]['tile_wh']), cell(f[ds]['FSM_PA']), cell(f[ds]['FSA_FSM']),
          cell(e[ds]['FSE_PA']), cell(e[ds]['FSA_FSE'])] for ds, _ in DS])
    hl = load('results/headline_ci/headline_ci.json')
    use = dict(P_C='tuned rule', L_B='learned words', TI='textual inversion', CB='ConceptBank', FSA='example image', SS='network', FS='frozen fusion', FT='fine-tune',
               FTE='deep fine-tune', FTS='fine-tune + network', FTES='deep fine-tune + network', LR='LoRA', LRS='LoRA + network')
    tab('headline', 'Is adaptation clearly ahead? The adapted model with the best mean minus the closest use of the labels that does not adapt SAM~3, and minus the zero-label model: '
        'land-cover mIoU, mean of three draws, 95\\% scene intervals. Last column: every such difference, over all these uses, has its interval above zero.', 'tab:s_headline', 'lrllccc',
        ['dataset', '\\(n\\)', 'best adapted', 'closest other use', 'difference', '\\(-\\) zero-label', 'clear'],
        [[FULL[ds], n, use[r['best']], use[r['rival']], cell(r['vs'][r['rival']]), cell(r['vs']['P_A']), 'yes' if r['clear'] else 'no']
         for ds, _ in DS for n in ('5', '25', '200') for r in [hl[ds + '/' + n]]])
    h = load('results/held/held.json')['per']
    body = []
    for ds, _ in DS:
        cl = json.load(open(os.path.join(ROOT, 'benchmark/splits/%s.json' % ds)))['classes']
        for pt in ('0', '1', '2'):
            r = h[ds][pt]
            nm = ', '.join(cl[u] for u in r['U'])
            body.append([FULL[ds], '\\parbox[t]{44mm}{\\raggedright %s}' % nm] +
                        [cell(r[k]) for k in ('FT_P_U', 'LR_FT_U', 'DFT_P_U', 'DLR_P_U', 'DFT_FT_H')])
    tab('held', 'Three choices of the never-labelled classes at 25 tiles (every class is left out once; first draw, three '
        'training runs, 95\\% intervals over scenes and runs). U: mean IoU of the never-labelled classes; H: harmonic mean of '
        'U and the labelled classes\' mean IoU. ``+ d\'\': with deferral to the zero-label model P.', 'tab:s_held', 'llccccc',
        ['dataset', 'never labelled', 'FT \\(-\\) P, U', 'LoRA \\(-\\) FT, U', 'FT + d \\(-\\) P, U', 'LoRA + d \\(-\\) P, U',
         'FT + d \\(-\\) FT, H'], body, True)
    sp = load('results/spec_ft/spec_ft.json')['per']
    lab = dict(uavid='UAVid, written definitions')
    body = []
    for k, v in sp.items():
        n = lab.get(k) or '%s, \\cls{%s}' % (FULL[v['ds']], k.split('__')[1].replace('built_up', 'built-up').replace('_', ' '))
        body.append([n, cell(v['ci']['gap_zero']), cell(v['ci']['gap_25'])])
    tab('spec', 'What a specification adds before and after fine-tuning: the definition minus the bare name, land-cover mIoU, '
        'mean of three draws, 95\\% scene intervals. The two models differ only in the query words.', 'tab:s_specft', 'lcc',
        ['cell', 'no labels', 'after fine-tuning on 25 tiles'], body)
    return T


def write(M):
    L = ['% generated by scripts/make_tgrs_macros.py; do not edit']
    L += ['\\newcommand{\\%s}{%s}' % (k, v) for k, v in sorted(M.items())]
    out = os.path.join(ROOT, 'paper_equal', 'numbers_tgrs.tex')
    open(out, 'w').write('\n'.join(L) + '\n')
    for k, v in tables().items():
        open(os.path.join(ROOT, 'paper_equal', 'tab_tgrs_%s.tex' % k), 'w').write(v)
    print('wrote %s (%d macros) and %d tables' % (out, len(M), len(tables())))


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
    chk(M['tgHeldRho'] == '\\(-\\)0.94' and M['tgHeldFTHarmN'] == '13' and M['tgHeldFTNegN'] == '14' and M['tgHeldDFTKeepN'] == '15',
        'held: rho, harmed cells, deferral within 1.0 on all cells')
    da = open(os.path.join(ROOT, 'results/defer_added/SUMMARY.md')).read()
    chk('| dlrsd | ship | 12639 | 11694 | 0.925 | 0.3049 | +4.58 |' in da and M['tgDefShipIoU'] == '+4.58' and
        M['tgDefSmallShareN'] == '12' and M['tgDefCells'] == '14', 'deferral-added: ship row and share count')
    chk(M['tgSeedOverlapN'] == '2' and '+0.90 [-0.13, +1.84]' in card and '+1.55 [-0.18, +3.71]' in card,
        'seed: two cells contain zero (fused fine-tune on Potsdam, DLRSD), as in the card')
    sc_ = open(os.path.join(ROOT, 'results/spec_ft/SCORECARD.md')).read()
    chk('-10.07 [-11.13, -8.39]' in sc_ and M['tgSpecNever'] == '\\(-\\)10.07' and M['tgSpecNullN'] == M['tgSpecCells'] == '7'
        and M['tgSpecGapHi'] == '+0.38' and M['tgSpecZeroHi'] == '+22.13', 'specification after fine-tuning: seven gaps contain zero')
    pc_ = open(os.path.join(ROOT, 'docs/DECISIONS.md')).read()
    chk('PI − DLR on H −0.12 to +0.31' in pc_ and M['tgPairLo'] == '\\(-\\)0.12' and M['tgPairHi'] == '+0.31', 'pair isolation range')
    TT = tables()
    chk('\\(-\\)15.87 [\\(-\\)19.87, \\(-\\)12.14]' in TT['held'] and TT['held'].count('LoveDA') == 3 and
        '+5.85 [+4.59, +7.07]' in TT['cb'] and '+3.89 [+3.06, +4.74]' in TT['fss'], 'tables: cells equal the scorecards')
    chk(all(re.fullmatch('[A-Za-z]+', k) for k in M), 'macro names are letters only')
    print('TGRS-MACROS-CHECK', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


if __name__ == '__main__':
    if '--check' in sys.argv:
        sys.exit(0 if check() else 1)
    write(build())
