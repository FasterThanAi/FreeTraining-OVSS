#!/usr/bin/env python
"""Write paper_equal/numbers_clip.tex and tab_clip_*.tex: the second base model (prereg/predict_clip_base.md). Every number is read
from results/clip_base/*.json, except the zero-label SAM 3 scores, which come from Stage C's recorded confusions.
  python scripts/make_clip_macros.py [--check]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tgrs_macros import DS, FULL, ROOT, ci, load, sg   # noqa: E402
import prompt_stageb as sb   # noqa: E402

J = load('results/clip_base/clip_base.json')
C3 = load('results/clip_base/c3_cause.json')
G2 = load('results/clip_base/gtuned_diag2_dlrsd_d1.json')
ORD = [d for d, _ in DS]
L, D = J['land'], J['diff']
KEYS25 = ['P_C_25', 'LW_25', 'SS_25', 'FS', 'FT_25', 'FTS', 'LR_25', 'LRS']


def sam_zero(ds):
    out = []
    for d in range(3):
        z = np.load(Path('~/outputs/promptb').expanduser() / ('pub_%s_d%d.npz' % (ds, d)))
        real = json.loads(str(z['meta']))['real']
        out.append(sb.land_of(z['P_A'].sum(0), real))
    return float(np.mean(out))


def build():
    M = {}
    lohi = lambda n, v: M.update({n + 'Lo': sg(min(v)), n + 'Hi': sg(max(v))})  # noqa: E731
    pos = lambda k: [d for d in ORD if D[k][d][1] > 0]  # noqa: E731
    M['clNpass'] = str(sum(v[3] is True for v in J['verdicts']))
    M['clNpred'] = str(len(J['verdicts']))
    gap = [sam_zero(d) - L['P_A'][d] for d in ORD]
    if min(gap) <= 0:
        raise SystemExit('the text says that zero-label CLIP is below zero-label SAM 3 on every dataset')
    lohi('clZeroGap', gap)
    for n, t in ((5, 'V'), (25, 'XXV'), (200, 'CC')):
        v = [D['%s_%d-P_C_%d' % (k, n, n)][d] for k in ('FT', 'LR') for d in ORD]
        lohi('clAdPC' + t, [x[0] for x in v])
        M['clAdPCres' + t] = str(sum(x[1] > 0 for x in v))
    for k in ('FT', 'LR'):
        M['cl%sPCVN' % k] = str(len(pos('%s_5-P_C_5' % k)))
        M['cl%sNetXXVwin' % k] = str(len(pos('%s_25-SS_25' % k)))
        M['cl%sNetXXVlose' % k] = str(sum(D['%s_25-SS_25' % k][d][2] < 0 for d in ORD))
        M['cl%sNetCClose' % k] = str(sum(D['%s_200-SS_200' % k][d][2] < 0 for d in ORD))
    a, b = pos('FTS-FS'), pos('LRS-FS')
    if a != b:
        raise SystemExit('the text says that both fused models beat frozen fusion on the same datasets')
    M['clFuseN'] = str(len(a))
    lohi('clFuse', [D[k][d][0] for k in ('FTS-FS', 'LRS-FS') for d in a])
    best = {d: max(KEYS25, key=lambda k: L[k][d]) for d in ORD}
    M['clBestAdN'] = str(sum(best[d] in ('FT_25', 'LR_25', 'FTS', 'LRS') for d in ORD))
    if best['uavid'] != 'SS_25' or best['dlrsd'] != 'LR_25':
        raise SystemExit('the text names the best use on UAVid and DLRSD: %s' % best)
    lohi('clNetCC', [-max(D['FT_200-SS_200'][d][0], D['LR_200-SS_200'][d][0]) for d in ORD])
    M['clLRSLRDlr'] = sg(D['LRS-LR_25']['dlrsd'][0])
    M['clLRNetDlr'] = sg(D['LR_25-SS_25']['dlrsd'][0])
    car = []
    for d in ('potsdam', 'vaihingen', 'uavid'):
        i = J['info'][d]['classes'].index('car')
        car.append(J['per_class'][d]['FT_25'][i] - J['per_class'][d]['SS_25'][i])
    lohi('clCar', [-x for x in car])
    M['clNoCarFTPots'], M['clNoCarLRPots'] = (sg(C3['potsdam_%s_25' % k]['without_small'][0]) for k in ('FT', 'LR'))
    for d, t in (('vaihingen', 'Vaih'), ('uavid', 'Uav')):
        for k in ('FT', 'LR'):
            r = C3['%s_%s_25' % (d, k)]
            M['clNoCar%s%s' % (k, t)] = sg(r['without_small'][0])
            M['clAllCar%s%s' % (k, t)] = sg(r['all'][0])
    if not all(C3['potsdam_%s_25' % k]['without_small'][1] > 0 for k in ('FT', 'LR')):
        raise SystemExit('the text says that without cars adapted CLIP beats the network on Potsdam')
    U = J['U_change']
    UC = load('results/clip_base/unlabelled_ci.json')
    M['clCells'] = str(len(U['FT_X']))
    for k in ('FT', 'LR'):
        M['cl%sHarmN' % k] = str(sum(v < 0 for v in U[k + '_X'].values()))          # mean below zero
        M['cl%sHarmCIN' % k] = str(sum(v[2] < 0 for v in UC[k + '_X'].values()))    # interval below zero
        if any(abs(UC[k + '_X'][c][0] - v) > 0.005 for c, v in U[k + '_X'].items()):
            raise SystemExit('unlabelled_ci.json and clip_base.json disagree')
        M['cl%sDefN' % k] = str(sum(v >= -1 for v in U[k + '_DX'].values()))
        lohi('cl%sDefU' % k, list(U[k + '_DX'].values()))
    M['clHarmWorst'] = sg(min(v for k in ('FT', 'LR') for v in U[k + '_X'].values()))
    for k, t in (('P_C', 'PC'), ('FT', 'FT'), ('LR', 'LR'), ('LW', 'LW'), ('SS', 'SS')):
        M['clReg' + t], M['clReg' + t + 'CI'] = sg(J['region'][k][0]), ci(J['region'][k])
    e = lambda x: '\\(%s\\times 10^{%d}\\)' % (('%e' % x).split('e')[0].rstrip('0').rstrip('.'), int(('%e' % x).split('e')[1]))  # noqa: E731
    import re
    M['clDevTiles'] = re.search(r'^N_DEV = (\d+)$', open(os.path.join(ROOT, 'scripts/clip_adapt.py')).read(), re.M).group(1)
    # how much the rate matters on the development tiles: chosen minus worst tried rate (mean of five datasets), diverged rates apart
    for k in ('FT', 'LR', 'LW'):
        m = {r: v for r, v in J['lr']['mean'][k].items() if v > 0}
        if (k == 'LR') != (len(m) < len(J['lr']['mean'][k])):
            raise SystemExit('the text says that only LoRA diverged, at one rate')
        M['clRateSpread' + k] = '%.1f' % (max(m.values()) - min(m.values()))
    for k in ('FT', 'LR', 'LW'):
        M['clRate' + k] = e(J['lr']['chosen'][k])
    M['clShipLo'], M['clShipHi'] = '%.2f' % min(G2['land'][1:]), '%.2f' % max(G2['land'][1:])
    M['clShipObj'] = '%.1f' % (max(G2['objective']) - min(G2['objective']))
    M['clFTNetXXVUav'] = sg(D['FT_25-SS_25']['uavid'][0])
    mx = max(m[1] for i in J['info'].values() for s in ('moved1', 'moved2') for m in i.get(s, []))
    M['clMovedMax'] = '%.1f' % (100 * mx)
    M['clRecMax'] = '%.2f' % max(abs(g['G-rec'][0] - g['G-rec'][1]) for i in J['info'].values() for s in ('gates1', 'gates2') for g in i.get(s, []))
    return M


def table(cap, lab, spec, head, body, star=False, extra=''):
    env = 'table*' if star else 'table'
    return ('%% generated by scripts/make_clip_macros.py; do not edit\n\\begin{%s}[t]\\centering\\small\n\\caption{%s}\n\\label{%s}\n'
            '\\setlength{\\tabcolsep}{3pt}\\resizebox{%s}{!}{\\begin{tabular}{%s}\n\\toprule\n%s%s \\\\\n\\midrule\n%s\n\\bottomrule\n'
            '\\end{tabular}}\n\\end{%s}\n') % (env, cap, lab, '\\textwidth' if star else '\\columnwidth', spec, extra, ' & '.join(head),
                                                '\n'.join(' & '.join(r) + ' \\\\' for r in body), env)


def tables():
    T, body = {}, []
    for d in ORD:
        v = [L[k][d] - L['P_A'][d] for k in KEYS25]
        body.append([FULL[d], '%.1f' % L['P_A'][d]] + [('\\best{%s}' if x == max(v) else '%s') % sg(x, 1) for x in v])
    sh = lambda a, b: '\\shortstack[r]{%s\\\\%s}' % (a, b)  # noqa: E731
    T['main'] = table('The comparison repeated on CLIP with 25 tiles. Gain in land-cover mIoU over the zero-label model, mean of three draws; '
                      'bold marks the best mean in a row.', 'tab:clip', 'lr|rr|rr|rrrr',
                      ['dataset', sh('zero-', 'label'), sh('tuned', 'rule'), sh('learned', 'words'), sh('net-', 'work'), sh('frozen', 'fusion'),
                       sh('fine-', 'tune'), sh('+ net-', 'work'), 'LoRA', sh('+ net-', 'work')], body)
    body = []
    for n in (5, 25, 200):
        for t, k in (('tuned rule', 'P_C_%d'), ('learned words', 'LW_%d'), ('network', 'SS_%d'), ('fine-tune', 'FT_%d'), ('LoRA', 'LR_%d')):
            body.append([str(n), t] + ['%.2f' % L[k % n][d] for d in ORD] + ['%.2f' % J['full'][k % n][d] for d in ORD])
        if n == 25:
            for t, k in (('frozen fusion', 'FS'), ('fine-tune + network', 'FTS'), ('LoRA + network', 'LRS')):
                body.append(['25', t] + ['%.2f' % L[k][d] for d in ORD] + ['%.2f' % J['full'][k][d] for d in ORD])
    body.insert(0, ['0', 'zero-label'] + ['%.2f' % L['P_A'][d] for d in ORD] + ['%.2f' % J['full']['P_A'][d] for d in ORD])
    names = [FULL[d] for d in ORD]
    T['levels'] = table('CLIP as the base model: land-cover mIoU (left) and all-class mIoU (right), mean of three draws.', 'tab:s_cliplv',
                        'llrrrrr|rrrrr', ['\\(n\\)', 'use'] + names + names, body, True)
    show = [('FT_5-P_C_5', 'fine-tune \\(-\\) tuned rule, 5'), ('LR_5-P_C_5', 'LoRA \\(-\\) tuned rule, 5'),
            ('FT_25-P_C_25', 'fine-tune \\(-\\) tuned rule, 25'), ('LR_25-P_C_25', 'LoRA \\(-\\) tuned rule, 25'),
            ('FTS-FS', 'fine-tune + network \\(-\\) frozen fusion, 25'), ('LRS-FS', 'LoRA + network \\(-\\) frozen fusion, 25'),
            ('FT_25-SS_25', 'fine-tune \\(-\\) network, 25'), ('LR_25-SS_25', 'LoRA \\(-\\) network, 25'),
            ('FTS-SS_25', 'fine-tune + network \\(-\\) network, 25'), ('LRS-SS_25', 'LoRA + network \\(-\\) network, 25'),
            ('FTS-FT_25', 'fine-tune + network \\(-\\) fine-tune, 25'), ('LRS-LR_25', 'LoRA + network \\(-\\) LoRA, 25'),
            ('FT_200-P_C_200', 'fine-tune \\(-\\) tuned rule, 200'), ('LR_200-P_C_200', 'LoRA \\(-\\) tuned rule, 200'),
            ('FT_200-SS_200', 'fine-tune \\(-\\) network, 200'), ('LR_200-SS_200', 'LoRA \\(-\\) network, 200')]
    T['diffs'] = table('CLIP as the base model: paired differences in land-cover mIoU, mean of three draws, with 95\\% scene intervals.', 'tab:s_clipdf',
                       'lccccc', ['difference, tiles'] + names, [[t] + ['%s %s' % (sg(D[k][d][0]), ci(D[k][d])) for d in ORD] for k, t in show], True)
    body = []
    for c in J['U']['P']:
        d, p = c.split('|')
        cl, real = J['info'][d]['classes'], None
        z = np.load(Path('~/fable_outputs/clip_base').expanduser() / ('D_%s_d0.npz' % d))
        part = json.loads(str(z['meta']))['parts'][p]
        nm = ', '.join('\\cls{%s}' % cl[i] for i in part)
        body.append([FULL[d], '\\parbox[t]{82mm}{\\raggedright %s}' % nm] + ['%.1f / %.1f' % (J['U'][k][c]['U'], J['U'][k][c]['Lab'])
                                                                          for k in ('P', 'FT_X', 'FT_DX', 'LR_X', 'LR_DX')])
    T['held'] = table('CLIP as the base model, 25 tiles, a third of the classes never labelled: mean IoU of the never-labelled / the labelled classes, '
                      'mean of three draws. ``+ d\'\': with deferral to the zero-label model.', 'tab:s_clipun', 'llccccc',
                      ['dataset', 'never labelled', 'zero-label', 'fine-tune', 'fine-tune + d', 'LoRA', 'LoRA + d'], body, True)
    return T


if __name__ == '__main__':
    M = build()
    if '--check' in sys.argv:
        card = open(os.path.join(ROOT, 'results/clip_base/SCORECARD.md')).read()
        ok = ['+4.91 [+3.97, +5.69]' in card and M['clAdPCXXVLo'] == '+4.91', '| ✅ |' in card and M['clNpass'] == str(card.count('| ✅ |')),
              'FT 13 of 15, LoRA 15 of 15' in card and (M['clFTHarmN'], M['clLRHarmN'], M['clCells']) == ('13', '15', '15'),
              M['clRegPC'] == '+2.87', M['clFuseN'] == '4']
        print('CLIP-MACROS-CHECK', 'PASS' if all(ok) else 'FAIL %s' % ok)
        sys.exit(0 if all(ok) else 1)
    P = os.path.join(ROOT, 'paper_equal')
    open(os.path.join(P, 'numbers_clip.tex'), 'w').write('% generated by scripts/make_clip_macros.py; do not edit\n' + ''.join(
        '\\newcommand{\\%s}{%s}\n' % kv for kv in sorted(M.items())))
    for k, v in tables().items():
        open(os.path.join(P, 'tab_clip_%s.tex' % k), 'w').write(v)
    print('wrote numbers_clip.tex (%d macros) and 4 tables' % len(M))
