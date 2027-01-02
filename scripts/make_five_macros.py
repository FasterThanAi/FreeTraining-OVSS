#!/usr/bin/env python
r"""paper_equal/numbers_five.tex and tab_five.tex: SAM 3 adapted with 5 tiles on seven further draws (prereg/predict_five_draws.md).
Read from results/five_draws/*.json; the build stops where a number would contradict a sentence of the paper.
  python scripts/make_five_macros.py [--check]"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tgrs_macros import DS, FULL, ROOT, load, sg   # noqa: E402

J, K = load('results/five_draws/five_draws.json'), load('results/five_draws/cause.json')
R, V = J['results'], {v['id']: v['ok'] for v in J['verdicts']}
UP, DOWN = ('potsdam', 'vaihingen', 'uavid'), ('loveda', 'dlrsd')


def need(ok, text):
    if not ok:
        raise SystemExit('the text says: ' + text)


def iv(v, k='two'):
    return '[%s, %s]' % tuple(sg(x) for x in v[k])


def build():
    M, n = {}, lambda d, p, t='new': R[d][t][p]   # noqa: E731
    need({k: v for k, v in V.items() if v is not None} == dict(V1=True, V2=True, V3=False, V5=False, V6=False, V7=True) and V['V4'] is None, 'V1, V2, V7 held; V3, V5, V6 failed; V4 not tested')
    for a in ('FT', 'LR'):
        need(all(n(d, a + '-' + b)['two'][0] > 0 for d in UP for b in ('P_A', 'P_C', 'MEM')), 'both clearly above zero-label, tuned rule and memory on Potsdam, Vaihingen and UAVid')
        need(all(n(d, a + '-P_A')['pos'] == 7 for d in UP), 'a gain on all seven draws on three datasets')
        need(all(n(d, a + '-P_A')['two'][1] < 0 for d in DOWN), 'a clear loss on LoveDA and DLRSD')
        for d, s in DS:
            v = n(d, a + '-P_A')
            M['fv%s%s' % (a, s)], M['fv%s%sCI' % (a, s)], M['fv%s%sPos' % (a, s)] = sg(v['est']), iv(v), str(v['pos'])
            M['fvOld%s%s' % (a, s)], M['fvOld%s%sCI' % (a, s)] = sg(n(d, a + '-P_A', 'old')['est']), iv(n(d, a + '-P_A', 'old'), 'scene')
    g = [n(d, a + '-P_A')['est'] for d in UP for a in ('FT', 'LR')]
    l = [n(d, a + '-P_A')['est'] for d in DOWN for a in ('FT', 'LR')]   # noqa: E741
    M['fvGainLo'], M['fvGainHi'], M['fvLossLo'], M['fvLossHi'] = sg(min(g)), sg(max(g)), sg(max(l)), sg(min(l))
    c = [r['absent'] for r in K['dlrsd']]
    need(all(r['absent'] == 0 for d in K if d != 'dlrsd' for r in K[d]), 'only DLRSD has classes missing from the five tiles')
    M['fvAbsLo'], M['fvAbsHi'], M['fvDlrClasses'] = str(min(c)), str(max(c)), str(K['dlrsd'][0]['classes'])
    for a in ('FT', 'LR'):
        m = {k: float(np.mean([r[a][k] for r in K['dlrsd'][3:]])) for k in ('absent', 'rare', 'rest')}
        need(m['absent'] < n('dlrsd', a + '-P_A')['est'] and m['rare'] + m['rest'] > 0, 'on DLRSD the missing classes cost more than the whole loss')
        M['fv%sDlrAbs' % a], M['fv%sDlrLab' % a] = sg(m['absent']), sg(m['rare'] + m['rest'])
    b = [r for r in K['loveda'][3:] if r['FT']['diou']['barren'] < -20]
    o = [r['FT']['diou']['barren'] for r in K['loveda'][3:] if r not in b]
    M['fvBarN'], M['fvBarLo'], M['fvBarHi'] = str(len(b)), sg(max(r['FT']['diou']['barren'] for r in b), 1), sg(min(r['FT']['diou']['barren'] for r in b), 1)
    M['fvBarLoR'], M['fvBarHiR'] = ('%.0f' % -x for x in (max(r['FT']['diou']['barren'] for r in b), min(r['FT']['diou']['barren'] for r in b)))
    need(max(r['share']['barren'] for r in b) < 4, 'under 4% of the labelled pixels')
    M['fvBarShare'] = '%.1f' % max(r['share']['barren'] for r in b)
    need(min(o) > -10, 'barren loses less than 10 IoU points in the other draws')
    w = [(x, d, i) for d, _ in DS for i, x in enumerate(n(d, 'FT-P_A')['each'])]
    M['fvWorst'] = sg(min(w)[0], 1)
    need(min(w)[1] == 'loveda', 'the worst fine-tune draw is on LoveDA')
    M['fvVfive'] = str(sum(n(d, 'FT-P_C')['two'][0] > 0 for d, _ in DS))
    M['fvVsix'] = str(sum(abs(n(d, 'FT-P_A')['est'] - n(d, 'FT-P_A', 'old')['est']) <= 2 for d, _ in DS))
    # deferral on the classes missing from the five DLRSD tiles (prereg/predict_five_defer.md)
    F, Y = load('results/five_defer/five_defer.json'), load('results/five_defer/why.json')
    need({v['id']: v['ok'] for v in F['verdicts']} == dict(D1=True, D2=False, D3=False, D4=False, D5=True, D6=True), 'D1, D5, D6 held; D2, D3, D4 failed')
    for a in ('FT', 'LR'):
        q = F['results'][a]
        for p, s in (('D-X', 'Rep'), ('D-A', 'Net')):
            M['fd%s%s' % (a, s)], M['fd%s%sCI' % (a, s)] = sg(q[p]['all']['est']), iv(q[p]['all'])
        M['fd%sLab' % a], M['fd%sLabCI' % a], M['fd%sMiss' % a] = sg(q['D-X']['lab']['est']), iv(q['D-X']['lab']), sg(q['D-A']['miss']['est'])
        need(q['D-X']['all']['two'][0] > 0 and q['D-X']['all']['pos'] == 7, 'deferral repairs on every draw')
        need(q['D-A']['all']['est'] < 0 and q['D-A']['all']['two'][1] > 0, 'no gain over the zero-label model, interval contains zero')
        for k, s in (('adapt', 'Adapt'), ('keep', 'Keep')):
            M['fd%sPart%s' % (a, s)] = sg(Y[a]['parts'][k])
    need(Y['FT']['parts']['threshold'] == Y['LR']['parts']['threshold'], 'the threshold part is shared')
    M['fdPartThr'], M['fdFalse'] = sg(Y['FT']['parts']['threshold']), '%.0f' % Y['FT']['lab_to_missing']['A']
    M['fdLRrepMax'] = '%.1f' % max(abs(x) for x in F['rep']['LR'])
    M['fdLRNetB'], M['fdLRRepB'] = (sg(Y['LR']['without_first_draw'][k]) for k in ('D-A', 'D-X'))
    return M


def table():
    body = []
    for d, _ in DS:
        for i, (a, name) in enumerate((('FT', 'fine-tune'), ('LR', 'LoRA'))):
            o, v = R[d]['old'][a + '-P_A'], R[d]['new'][a + '-P_A']
            body.append([FULL[d] if i == 0 else '', name, '%s %s' % (sg(o['est']), iv(o, 'scene')), '%s %s' % (sg(v['est']), iv(v)), '%d' % v['pos'], ' & '.join(sg(x, 1) for x in v['each'])] + ['%s %s' % (sg(R[d]['new'][a + k]['est']), iv(R[d]['new'][a + k])) for k in ('-P_C', '-MEM')])
    return ('%% generated by scripts/make_five_macros.py; do not edit\n\\begin{table*}[t]\\centering\\small\n\\caption{Adapting SAM~3 with 5 tiles on ten draws. Difference in land-cover mIoU to the zero-label model; on draws 4--10 also to the tuned rule and the frozen memory. '
            'Intervals: scenes only on draws 1--3 (as in the main comparison), draws and scenes on draws 4--10. ``Pos.\'\': draws of seven with a gain.}\n\\label{tab:s_five}\n\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{\\begin{tabular}{ll|c|cc|rrrrrrr|cc}\n\\toprule\n'
            ' & & draws 1--3 & \\multicolumn{2}{c|}{draws 4--10} & \\multicolumn{7}{c|}{each of draws 4--10} & \\multicolumn{2}{c}{draws 4--10} \\\\\ndataset & use & \\(-\\) zero-label & \\(-\\) zero-label & pos. & 4 & 5 & 6 & 7 & 8 & 9 & 10 & \\(-\\) tuned rule & \\(-\\) frozen memory \\\\\n\\midrule\n'
            + '\n'.join(' & '.join(r) + ' \\\\' for r in body) + '\n\\bottomrule\n\\end{tabular}}\n\\end{table*}\n')


if __name__ == '__main__':
    M, P = build(), os.path.join(ROOT, 'paper_equal')
    out = {'numbers_five.tex': '% generated by scripts/make_five_macros.py; do not edit\n' + ''.join('\\newcommand{\\%s}{%s}\n' % x for x in sorted(M.items())), 'tab_five.tex': table()}
    if '--check' in sys.argv:
        s = open(os.path.join(ROOT, 'results/five_draws/SCORECARD.md')).read()
        plain = lambda v: v.replace('\\(-\\)', '-')   # noqa: E731
        ok = all('%s %s, %s of 7 draws' % (plain(M['fv%s%s' % (a, t)]), plain(M['fv%s%sCI' % (a, t)]), M['fv%s%sPos' % (a, t)]) in s for a in ('FT', 'LR') for _, t in DS)
        ok &= all(open(os.path.join(P, k)).read() == v for k, v in out.items())
        print('FIVE-MACROS-CHECK', 'PASS' if ok else 'FAIL', '(%d macros)' % len(M))
        sys.exit(not ok)
    for k, v in out.items():
        open(os.path.join(P, k), 'w').write(v)
    print('written', len(M))
