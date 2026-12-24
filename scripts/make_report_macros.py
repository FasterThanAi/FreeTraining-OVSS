"""
Macros for the end-semester report (report_end/main.tex) that the equal-label paper's macro files do not yet hold:
the final label curve (G1), ten annotation draws, LoveDA regions, textual inversion over support draws, and the
CPR-SAM3 audit. Every number is read from a results JSON; nothing is typed by hand.

    python scripts/make_report_macros.py            # writes report_end/numbers_report.tex
    python scripts/make_report_macros.py --check    # CPU self-test
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LC = REPO / 'results' / 'label_curve' / 'label_curve.json'
AW = REPO / 'results' / 'audit_wave2'
OUT = REPO / 'report_end' / 'numbers_report.tex'
DS = [('loveda', 'Love'), ('potsdam', 'Pots'), ('vaihingen', 'Vaih'), ('uavid', 'Uav'), ('dlrsd', 'Dlr')]
CPR_DS = [('vaihingen', 'Vaih'), ('potsdam', 'Pots'), ('loveda', 'Love')]
BUDGETS = [5, 10, 15, 25, 50, 100, 200]
NUM = {5: 'V', 10: 'X', 15: 'XV', 25: 'XXV', 50: 'L', 100: 'C', 200: 'CC'}


def sg(x, nd=2):
    s = f'{x:+.{nd}f}'
    return s.replace('-', r'\(-\)')


def ci(c, nd=2):
    return f"{sg(c['est'], nd)} [{sg(c['lo'], nd)}, {sg(c['hi'], nd)}]"


def macros(lc, aw):
    m = []
    add = lambda k, v, src: m.append((k, v, src))
    R = lc['results']
    for ds, t in DS:
        cells = R[ds]['cells']
        pts = ' '.join(f"({n},{cells['fused - tuned|%d' % n]['est']:.2f})" for n in BUDGETS)
        add('rpCurve' + t, pts, 'label_curve fused - tuned est per budget')
        for n in (5, 25, 200):
            add(f'rpFT{NUM[n]}{t}', ci(cells['fused - tuned|%d' % n]), f'label_curve fused - tuned|{n}')
            add(f'rpFused{NUM[n]}{t}', ci(cells['fused|%d' % n]), f'label_curve fused|{n} (gain over zero labels)')
        add('rpFDFS' + t, ci(cells['full-pool - fused|200']), 'label_curve full-pool - fused|200 (L4)')
        cs = [x for x in R[ds].get('cost', {}).get('25', []) if x]
        if cs:
            mins = [v for x in cs for v in x['minutes']]
            add('rpCostMin' + t, f'{sum(mins) / len(mins):.0f}', 'label_curve cost|25: mean minutes per network')
            add('rpCostGB' + t, f"{max(x['peak_mb'] for x in cs) / 1024:.1f}", 'label_curve cost|25: peak GB')
            add('rpCostS' + t, f"{sum(x['s_per_tile'] for x in cs) / len(cs):.2f}",
                'label_curve cost|25: s per tile, three networks')
        dr = R['draws'][ds]
        add('rpTenDraw' + t, f"{sg(dr['est'])} [{sg(dr['hlo'])}, {sg(dr['hhi'])}]",
            'label_curve draws: 10-draw mean, two-level interval')
    n15 = sum(R[ds]['cells']['fused - tuned|15']['lo'] > 0 for ds, _ in DS)
    add('rpFTposXV', str(n15), 'datasets with fused - tuned|15 interval above 0')
    n25 = sum(R[ds]['cells']['fused - tuned|25']['lo'] > 0 for ds, _ in DS)
    add('rpFTposXXV', str(n25), 'datasets with fused - tuned|25 interval above 0')
    rc = R['region']['cells']
    add('rpRegFT', ci(rc['fused - tuned|25']), 'label_curve region fused - tuned|25')
    add('rpRegFused', ci(rc['fused|25']), 'label_curve region fused|25 (gain over zero labels)')
    for ds, t in CPR_DS:
        ti = R['ti'][ds]
        add('rpTIgain' + t, ci(ti['avg']), 'label_curve ti avg: TI gain over zero-shot, 3 support draws')
        add('rpTIvsFS' + t, ci(ti['d1']), 'label_curve ti d1: fused gain - TI gain')
        add('rpTItenVsFS' + t, ci(ti['d1_k10']), 'label_curve ti d1_k10: fused gain - TI gain, 10 support tiles (T4)')
        add('rpTItenFive' + t, ci(ti['k10_minus_k5']), 'label_curve ti k10_minus_k5: TI 10 - 5 support tiles, seed 0 (T3)')
        e, c = aw['equal'][ds], aw['cpr'][ds]
        add('rpCPRpubA' + t, f"{sg(c['pairs']['pub_A']['d'])} [{sg(c['pairs']['pub_A']['ci'][0])}, "
            f"{sg(c['pairs']['pub_A']['ci'][1])}]", f'{ds}_cpr.json pub_A')
        add('rpCPRpubC' + t, f"{sg(c['pairs']['cal_C']['d'])} [{sg(c['pairs']['cal_C']['ci'][0])}, "
            f"{sg(c['pairs']['cal_C']['ci'][1])}]", f'{ds}_cpr.json cal_C (CPR family chosen on the same 200 tiles that tune the baseline)')
        add('rpCPRfsV' + t, ci(e['pairs']['FS5-CPR']), 'equal.json FS5-CPR')
        add('rpCPRfsXXV' + t, ci(e['pairs']['FS25-CPR']), 'equal.json FS25-CPR')
        add('rpCPRprice' + t, str(e['price']) if e['price'] is not None else '> 200', 'equal.json price')
    runs = [(int(a), float(b)) for a, b in re.findall(r'_k10: trained in (\d+) s, peak ([\d.]+) GB', aw.get('t10log', ''))]
    if runs:
        add('rpTItenMinLo', f"{min(a for a, _ in runs) / 60:.0f}", 't10_ten_log: min training minutes, ten-tile cells')
        add('rpTItenMinHi', f"{max(a for a, _ in runs) / 60:.0f}", 't10_ten_log: max training minutes, ten-tile cells')
        add('rpTItenGB', f"{max(b for _, b in runs):.1f}", 't10_ten_log: peak GB, ten-tile cells')
    g = aw.get('g1diag')
    if g:
        fa = {float(k): v for k, v in g['fused_by_alpha'].items()}
        near = [fa[x] for x in (0.25, 0.5, 1.0)]
        add('rpAlphaLo', f'{min(near):.1f}', 'g1_rep_diag fused at alpha 0.25-1, LoveDA d1 n25: min')
        add('rpAlphaHi', f'{max(near):.1f}', 'g1_rep_diag fused at alpha 0.25-1, LoveDA d1 n25: max')
    return m


def render(m):
    L = ['% GENERATED by scripts/make_report_macros.py. Do not edit; rerun the script.', '']
    L += [r'\newcommand{\%s}{%s}  %% %s' % (k, v, s) for k, v, s in m]
    return '\n'.join(L) + '\n'


def load():
    lc = json.loads(LC.read_text())
    aw = dict(equal=json.loads((AW / 'equal.json').read_text()),
              cpr={ds: json.loads((AW / f'{ds}_cpr.json').read_text()) for ds, _ in CPR_DS},
              g1diag=json.loads((LC.parent / 'g1_rep_diag.json').read_text()),
              t10log=(LC.parent / 't10_ten_log.txt').read_text(errors='replace'))
    return lc, aw


def check():
    cell = lambda e, lo, hi: dict(est=e, lo=lo, hi=hi)
    cells = {}
    for n in BUDGETS:
        cells['fused - tuned|%d' % n] = cell(n / 10, n / 10 - 1, n / 10 + 1)
        cells['fused|%d' % n] = cell(-1.5, -2, -1)
        cells['full-pool - fused|%d' % n] = cell(0.1, -0.1, 0.3)
    R = {ds: dict(cells=cells) for ds, _ in DS}
    R['draws'] = {ds: dict(est=4.0, hlo=2.0, hhi=6.0) for ds, _ in DS}
    R['region'] = dict(cells={'fused - tuned|25': cell(-1.8, -2.7, -0.9), 'fused|25': cell(-3.4, -4.5, -2.3)})
    R['ti'] = {ds: dict(avg=cell(1, 0, 2), d1=cell(5, 4, 6), d1_k10=cell(4, 3, 5), k10_minus_k5=cell(0.6, 0.1, 1.2))
               for ds, _ in CPR_DS}
    pr = dict(d=2.5, ci=[1.5, 3.5])
    aw = dict(equal={ds: dict(pairs={'FS5-CPR': cell(1, 0, 2), 'FS25-CPR': cell(5, 4, 6)}, price=5) for ds, _ in CPR_DS},
              cpr={ds: dict(pairs=dict(pub_A=pr, cal_C=dict(d=-0.9, ci=[-2.4, 0.6]))) for ds, _ in CPR_DS},
              t10log='  d0_n25_k10: trained in 3528 s, peak 12.5 GB, x\n  d1_n25_s1_k10: trained in 2488 s, peak 12.8 GB, x\n')
    d = dict((k, v) for k, v, _ in macros(dict(results=R), aw))
    ok = (d['rpCurveLove'].startswith('(5,0.50) (10,1.00)') and d['rpFTXXVLove'] == '+2.50 [+1.50, +3.50]'
          and d['rpFTposXV'] == '5' and d['rpFTposXXV'] == '5' and d['rpCPRpubCVaih'] == r'\(-\)0.90 [\(-\)2.40, +0.60]'
          and d['rpRegFT'] == r'\(-\)1.80 [\(-\)2.70, \(-\)0.90]' and d['rpCPRpriceLove'] == '5'
          and d['rpTItenVsFSVaih'] == '+4.00 [+3.00, +5.00]' and d['rpTItenMinLo'] == '41' and d['rpTItenMinHi'] == '59'
          and d['rpTItenGB'] == '12.8'
          and len(set(d)) == len(d) and all(k.isalpha() for k in d))
    print('REPORT-MACROS-SELFTEST', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    m = macros(*load())
    OUT.write_text(render(m))
    print(f'wrote {len(m)} macros -> {OUT}')


if __name__ == '__main__':
    main()
