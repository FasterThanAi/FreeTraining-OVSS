#!/usr/bin/env python3
"""Write paper_equal/numbers_submission.tex: the results added for the submission (docs/SUBMISSION_PLAN.md).
No number is typed by hand; a source that is not scored yet writes no macro (LaTeX then fails loudly if one is used).

  python scripts/make_submission_macros.py           # writes paper_equal/numbers_submission.tex
  python scripts/make_submission_macros.py --check   # self-test against cells of the scorecards

Sources (results/):
  yan_sc/yan_sc.json              prereg/predict_yan_sc.md (Y1-Y4)
  sam3ft/sam3ft_ftes.json         prereg/predict_sam3ft_ftes.md (E1-E3), when scored
  sam3ft/sam3ft_lora.json         prereg/predict_sam3ft_lora.md (L1-L4), when scored
  fss_sam3/fss_sam3.json          prereg/predict_fss_sam3.md (V1-V3), when scored
  oem_equal/oem_equal.json        prereg/predict_oem_equal.md (O1-O5), when scored
  label_time/label_time.json      prereg/predict_label_time.md (T1-T3), when scored
  sam3ft/sam3ft_lrs.json          prereg/predict_sam3ft_lrs.md (R1-R3), when scored
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAG = dict(loveda='Love', potsdam='Pots', vaihingen='Vaih', uavid='Uav', dlrsd='Dlr', openearthmap='Oem')
SRC = dict(yan='yan_sc/yan_sc.json', ftes='sam3ft/sam3ft_ftes.json', lora='sam3ft/sam3ft_lora.json',
           fss='fss_sam3/fss_sam3.json', oem='oem_equal/oem_equal.json', time='label_time/label_time.json',
           lrs='sam3ft/sam3ft_lrs.json', gb='group_b/group_b.json', mix='lora_mix/lora_mix.json',
           t4='task4/task4.json')
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
WORD = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 0: 'none'}


def sg(x, d=2):
    return ('+' if x >= 0 else r'\(-\)') + f'{abs(x):.{d}f}'


def ci(v, d=2):
    return f'{sg(v[0], d)} [{sg(v[1], d)}, {sg(v[2], d)}]'


def load(k):
    f = os.path.join(ROOT, 'results', SRC[k])
    return json.load(open(f)) if os.path.isfile(f) else None


def preds(prefix, r, M):
    """\\<prefix><Id>ok = ✓/✗ text for every prediction of a card."""
    for p in r.get('predictions', []):
        i = p['id'].replace('1', 'one').replace('2', 'two').replace('3', 'three').replace('4', 'four').replace('5', 'five')
        M[prefix + i + 'ok'] = 'held' if p['ok'] else ('failed' if p['ok'] is False else 'pending')


def build():
    M, have = {}, []
    y = load('yan')
    if y:
        have.append('yan')
        s25, s200 = y['stats']['25'], y['stats']['200']
        M['yanRhoXXV'] = sg(s25['rho'])
        M['yanPXXV'] = f"{s25['p']:.2f}"
        M['yanRhoRawXXV'] = sg(s25['rho_raw'])
        M['yanRhoCC'] = sg(s200['rho'])
        M['yanPCC'] = f"{s200['p']:.2f}"
        M['yanThreeHits'] = WORD[sum(bool(v['ok']) for v in y['within'].values())]
        M['yanThreeOf'] = WORD[len(y['within'])]
        M['yanRhoDlrWithin'] = sg(y['rho_dlrsd_within'])
        M['yanNcls'] = str(len(y['rows']))
        preds('yan', y, M)
        rows = {(r_['ds'], r_['name']): r_ for r_ in y['rows']}
        for nm, tg in (('car', 'Car'), ('building', 'Bld')):
            M['yanVaih%sD' % tg] = sg(rows[('vaihingen', nm)]['d25'], 1)
            M['yanVaih%sS' % tg] = f"{rows[('vaihingen', nm)]['s']:.2f}"
        an = json.load(open(os.path.join(ROOT, 'results', 'sam3ft', 'sam3ft_anchor25.json')))
        for ds in ('loveda', 'uavid'):
            fl = an['per'][ds]['flow']
            M['yanToCatch' + TAG[ds]] = sg(fl['FT']['discarded'] - fl['P']['discarded'], 1)
            M['yanToLab' + TAG[ds]] = sg(fl['FT']['to_labelled'] - fl['P']['to_labelled'], 1)
    for k, pre in (('ftes', 'fe'), ('lora', 'lr'), ('fss', 'fs'), ('oem', 'oe'), ('time', 'lt'), ('lrs', 'rs')):
        r = load(k)
        if r is None:
            continue
        have.append(k)
        if 'predictions' in r and isinstance(r['predictions'], list):
            preds(pre, r, M)
        per = r.get('per', {})
        if k == 'ftes':
            for ds, v in per.items():
                M[pre + 'FTESFTS' + TAG[ds]] = ci(v['FTES_FTS'])
                M[pre + 'FTESFTE' + TAG[ds]] = ci(v['FTES_FTE'])
                M[pre + 'FTES' + TAG[ds]] = f"{v['land']['FTES']:.2f}"
            if r.get('recommendation'):
                M[pre + 'Rec'] = r['recommendation']
        if k == 'time':                  # timed labelling study (label_time.json); only datasets both annotators finished
            for tid, v in r.get('predictions', {}).items():
                if isinstance(v, dict) and 'ok' in v:
                    i = tid.replace('1', 'one').replace('2', 'two').replace('3', 'three')
                    M[pre + i + 'ok'] = 'held' if v['ok'] else ('failed' if v['ok'] is False else 'pending')
            done = {ds: v for ds, v in per.items() if v.get('complete')}
            for ds, v in done.items():
                tg = TAG[ds]
                M[pre + 'Min' + tg] = f"{v['min_per_tile']:.1f}"
                M[pre + 'MinA' + tg], M[pre + 'MinB' + tg] = (f"{v['min_per_tile_by'][x]:.1f}" for x in 'AB')
                M[pre + 'MinMpx' + tg] = f"{v['min_per_mpx']:.1f}"
                M[pre + 'AgreeA' + tg], M[pre + 'AgreeB' + tg] = (f"{v['agree_benchmark'][x]:.1f}" for x in 'AB')
                M[pre + 'Pair' + tg] = f"{v['agree_pair']:.1f}"
                for n_, w in (('5', 'V'), ('25', 'XXV'), ('200', 'CC')):
                    M[pre + 'Hours' + w + tg] = f"{v['hours'][n_]:.1f}"
                if v.get('complete_points'):
                    M[pre + 'SecPt' + tg] = f"{v['sec_per_point']:.1f}"
                    M[pre + 'PtAcc' + tg] = f"{v['point_acc']:.1f}"
            if done:
                mins = {ds: v['min_per_tile'] for ds, v in done.items()}
                M[pre + 'Ratio'] = f"{max(mins.values()) / min(mins.values()):.0f}"
                M[pre + 'Slowest'], M[pre + 'Fastest'] = (NAME[max(mins, key=mins.get)], NAME[min(mins, key=mins.get)])
                M[pre + 'Ndone'] = WORD[len(done)]
            ph = r.get('predictions', {}).get('points_hours', {})
            for n_, w in (('1000', 'M'), ('3000', 'MMM'), ('10000', 'X')):
                if n_ in ph:
                    M[pre + 'PtHours' + w] = f"{ph[n_]:.1f}"
        if k == 'lora':
            lands = {}
            for ds, v in per.items():
                n, u = v['n25'], v['u25']['mean']
                M[pre + 'LR' + TAG[ds]] = f"{n['land']['LR']:.2f}"
                M[pre + 'FTLR' + TAG[ds]] = ci(n['FT_LR'])
                M[pre + 'LRFS' + TAG[ds]] = ci(n['LR_FS'])
                lands[ds] = n['land']['LR'] - n['land']['FTE']
                for arm in ('P', 'FTU', 'LU', 'DLU'):
                    M[pre + 'U' + arm + TAG[ds]] = f"{u[arm]['U']:.2f}"
                    M[pre + 'H' + arm + TAG[ds]] = f"{u[arm]['H']:.2f}"
                M[pre + 'ULUFT' + TAG[ds]] = ci(v['u25']['U'])
            M[pre + 'Rec'] = r['recommendation_if_L1_fails']
            M[pre + 'WinsLR'] = WORD[r['wins']['LR']]
            M[pre + 'Weights'] = f"{per['loveda']['n25']['info'][0]['n_weights'] / 1e6:.1f}"
            M[pre + 'LRFTELo'], M[pre + 'LRFTEHi'] = sg(min(lands.values())), sg(max(lands.values()))
            above = [-v['n25']['FT_LR'][0] for v in per.values() if v['n25']['FT_LR'][2] < 0]
            M[pre + 'LRFTLo'], M[pre + 'LRFTHi'], M[pre + 'LRFTN'] = sg(min(above)), sg(max(above)), WORD[len(above)]
            M[pre + 'OrderN'] = WORD[sum(v['n25']['land']['FT'] < v['n25']['land']['FTE'] < v['n25']['land']['LR']
                                         for v in per.values())]
            M[pre + 'StepLo'] = f"{min(v['n25']['s_per_step'] for v in per.values()):.1f}"
            M[pre + 'StepHi'] = f"{max(v['n25']['s_per_step'] for v in per.values()):.1f}"
            M[pre + 'GB'] = f"{max(v['n25']['peak_mb'] for v in per.values()) / 1024:.1f}"
            M[pre + 'HindFourN'] = WORD[sum(v['n25']['hind']['L25lr4'] > v['n25']['hind']['LR'] for v in per.values())]
            lose = [v['u25']['U'][0] for v in per.values() if v['u25']['U'][2] < 0]
            M[pre + 'ULoseN'] = WORD[len(lose)]
            M[pre + 'ULoseLo'], M[pre + 'ULoseHi'] = sg(max(lose)), sg(min(lose))
        if k == 'lrs':
            for ds, v in per.items():
                la = v['land']
                M[pre + 'LRS' + TAG[ds]] = f"{la['LRS']:.2f}"
                M[pre + 'LRSLR' + TAG[ds]] = ci(v['LRS_LR'])
                M[pre + 'LRSFTES' + TAG[ds]] = ci(v['LRS_FTES'])
                M[pre + 'Halve' + TAG[ds]] = ci(v['LR_LRSh'])
                M[pre + 'Net' + TAG[ds]] = sg(la['LRS'] - la['LRSh'])
                best = max(('LR', 'FT', 'FTE', 'LRS', 'FTS', 'FTES'), key=lambda a_: la[a_])
                M[pre + 'Best' + TAG[ds]] = best
                M[pre + 'BestOverLR' + TAG[ds]] = sg(la[best] - la['LR'])
            M[pre + 'Rec'] = r['recommendation']
            M[pre + 'WinsRec'] = WORD[r['wins'][r['recommendation']]]
            M[pre + 'NetMax'] = sg(max(per[d]['land']['LRS'] - per[d]['land']['LRSh'] for d in per))
            M[pre + 'AddN'] = WORD[sum(per[d]['LRS_LR'][1] > 0 for d in per)]
            fu = json.load(open(os.path.join(ROOT, 'results', 'sam3ft', 'sam3ft_fuse.json')))['per']
            for ds in per:                     # what the network adds to the shallow fine-tune's halves (FTS - FTh)
                M[pre + 'NetFT' + TAG[ds]] = sg(fu[ds]['land']['FTS'] - fu[ds]['land']['FTh'])
        if k == 'fss':
            for ds, v in per.items():
                M[pre + 'FSA' + TAG[ds]] = f"{v['land']['FSA']:.2f}"
                M[pre + 'FSAPA' + TAG[ds]] = ci(v['FSA_PA'])
                M[pre + 'FTFSA' + TAG[ds]] = ci(v['FT_FSA'])
                M[pre + 'FSFSA' + TAG[ds]] = ci(v['FS_FSA'])
            ft4 = [v['FT_FSA'][0] for v in per.values() if v['FT_FSA'][1] > 0]
            M[pre + 'FTFSALo'], M[pre + 'FTFSAHi'] = sg(min(ft4)), sg(max(ft4))
            M[pre + 'FTFSAN'] = WORD[len(ft4)]
            M[pre + 'HelpN'] = WORD[sum(v['FSA_PA'][1] > 0 for v in per.values())]
            M[pre + 'FSFSAN'] = WORD[sum(v['FS_FSA'][1] > 0 for v in per.values())]
            M[pre + 'SecLo'] = f"{min(v['s_per_tile'] for v in per.values()):.1f}"
            M[pre + 'SecHi'] = f"{max(v['s_per_tile'] for v in per.values()):.1f}"
        if k == 'oem':
            for key in ('FT_PC', 'FTS_FS', 'FT_FS', 'FS_PC', 'FTS_FT'):
                M[pre + key.replace('_', '')] = ci(per[key])
            for arm, v in per['land'].items():
                M[pre + 'Land' + arm.replace('_', '')] = f'{v:.2f}'
            M[pre + 'Regions'] = str(min(per['regions']))
            # the benchmark table's row: evaluation tiles of draw 0 before sub-sampling, and their regions (scenes),
            # read from the run's own selection (needs the workstation's caches, as the run did)
            sys.path.insert(0, os.path.join(ROOT, 'scripts'))
            import oem_equal as oe_
            import prompt_ceiling as pc_
            oe_.register()
            S_ = pc_.selection(oe_.DS, draw=0)
            fr = json.load(open(os.path.join(ROOT, 'results', 'fair', 'openearthmap_SegEarth-OV3.json')))
            M[pre + 'Anchor'] = f"{fr['full_A_all_tiles']:.2f}"        # zero-label full mIoU, all 384 tiles
            M[pre + 'Ntiles'] = str(len(S_['ev']))
            M[pre + 'Nscenes'] = str(len(set(oe_.regions([str(x) for x in S_['ev']]))))
    rc = os.path.join(ROOT, 'results', 'rank_ci', 'rank_ci.json')
    if os.path.isfile(rc):                    # is the 25-tile winner resolved? (scripts/rank_ci.py, descriptive)
        R = json.load(open(rc))
        have.append('rank_ci')
        for ds, r in R.items():
            tg = TAG[ds]
            M['rcBest' + tg], M['rcSecond' + tg] = r['best'], r['second']
            M['rcGap' + tg] = ci(r['best_minus_second'])
            for b, v in r['rec_vs'].items():
                M['rcLRvs' + b + tg] = ci(v)
        M['rcResolvedN'] = WORD[sum(r['resolved'] for r in R.values())]
        M['rcTieN'] = WORD[sum(not r['resolved'] for r in R.values())]
        M['rcLRResolvedBestN'] = WORD[sum(r['best'] == 'LR' and r['resolved'] for r in R.values())]
        M['rcLRTiedBestN'] = WORD[sum((r['best'] == 'LR' and not r['resolved']) or
                                      (r['second'] == 'LR' and not r['resolved']) for r in R.values())]
        M['rcLRBehindN'] = WORD[sum(len(r['rec_resolved_losses']) > 0 for r in R.values())]
        rows = []
        for ds, r in R.items():
            rows.append('%s & %s %.2f & %s %.2f & %s & %s \\\\' % (
                NAME[ds], r['best'], r['land'][r['best']], r['second'], r['land'][r['second']],
                ci(r['best_minus_second']), 'yes' if r['resolved'] else 'tie'))
        M['subRankRows'] = '\n'.join(rows)
    g = load('gb')
    if g:
        have.append('gb')
        pl, se = g['place'], g['seed']
        a = [v['LR_LRA'][0] for v in pl.values()]
        b = [v['LRA_FT'][0] for v in pl.values()]
        M['gbLRLRALo'], M['gbLRLRAHi'] = sg(min(a)), sg(max(a))
        M['gbLRLRAN'] = WORD[sum(v['LR_LRA'][1] > 0 for v in pl.values())]
        M['gbLRAFTLo'], M['gbLRAFTHi'] = sg(max(b)), sg(min(b))      # least and most negative
        M['gbLRAFTBelowN'] = WORD[sum(v['LRA_FT'][2] < 0 for v in pl.values())]
        M['gbLRALove'] = f"{pl['loveda']['land']['LRA']:.2f}"
        M['gbFlipN'] = WORD[sum(v['win1'] != v['win2'] for v in se.values())]
        M['gbFlipNames'] = ' and '.join(NAME[d] for d, v in se.items() if v['win1'] != v['win2'])
        M['gbSeedMax'] = f"{max(abs(x[0]) for v in se.values() for x in v['diff'].values()):.2f}"
        rows = []
        for d, v in pl.items():
            la = v['land']
            rows.append('%s & %.2f & %.2f & %.2f & %s & %s \\\\' % (NAME[d], la['FT'], la['LRA'], la['LR'], ci(v['LR_LRA']), ci(v['LRA_FT'])))
        M['subPlaceRows'] = '\n'.join(rows)
        rows = []
        for d, v in se.items():
            s1, s2 = v['seed1'], v['seed2']
            rows.append('%s & %.2f / %.2f & %.2f / %.2f & %.2f / %.2f & %s / %s \\\\' % (
                NAME[d], s1['LR'], s2['LR'], s1['FTS'], s2['FTS'], s1['FTES'], s2['FTES'], v['win1'], v['win2']))
        M['subSeedRows'] = '\n'.join(rows)
        preds('gb', g, M)
    mx = load('mix')
    if mx:
        have.append('mix')
        U = mx['per']['U25']
        L = mx['per']['L25']
        gu = {d: U[d]['d'] for d in U}
        M['mixUN'] = WORD[sum(v[1] > 0 and v[0] >= 1.0 for v in gu.values())]
        M['mixULo'], M['mixUHi'] = sg(min(v[0] for v in gu.values())), sg(max(v[0] for v in gu.values()))
        for d in U:
            M['mixU' + TAG[d]] = ci(U[d]['d'])
            M['mixL' + TAG[d]] = ci(L[d]['d'])
        M['mixLLo'], M['mixLHi'] = sg(min(L[d]['d'][0] for d in L)), sg(max(L[d]['d'][0] for d in L))
        rows = []
        for d in U:
            m = U[d]['mean']
            rows.append('%s & %.2f & %.2f & %.2f & %.2f & %.2f & %s (%s) & %s \\\\' % (
                NAME[d], m['P'], m['LR'], m['DLR'], m['G'], m['PCS'], ci(U[d]['d']), U[d]['bar'], ci(L[d]['d'])))
        M['subMixRows'] = '\n'.join(rows)
        preds('mix', mx, M)
    t4 = load('t4')
    if t4:
        have.append('t4')
        bu, ru = t4['budgets'], t4['rule']
        b200 = {d: v['200'] for d, v in bu.items()}
        b5 = {d: v['5'] for d, v in bu.items()}
        M['tfLRFTCCN'] = WORD[sum(v['LR_FT'][1] > 0 for v in b200.values())]
        M['tfLRFTCCLo'] = sg(min(v['LR_FT'][0] for d, v in b200.items() if v['LR_FT'][1] > 0))
        M['tfLRFTCCHi'] = sg(max(v['LR_FT'][0] for v in b200.values()))
        M['tfFTSLRN'] = WORD[sum(v['FTS_LR'][1] > 0 for v in b200.values())]
        M['tfLRFTSN'] = WORD[sum(v['FTS_LR'][2] < 0 for v in b200.values())]
        M['tfLRaboveVN'] = WORD[sum(v['LR_FT'][0] > 0 for v in b5.values())]
        for d in bu:
            M['tfLRFTCC' + TAG[d]] = ci(b200[d]['LR_FT'])
            M['tfFTSLRCC' + TAG[d]] = ci(b200[d]['FTS_LR'])
            M['tfLRFTV' + TAG[d]] = ci(b5[d]['LR_FT'])
        M['tfKDLRLo'] = sg(max(v['K_bar'][0] for v in ru.values()))
        M['tfKDLRHi'] = sg(min(v['K_bar'][0] for v in ru.values()))
        M['tfKLRDlr'] = sg(ru['dlrsd']['K_LR_land'])
        preds('tf', t4, M)
    table_rows(M, have)
    return M, have


NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')


def table_rows(M, have):
    """Table bodies for the supplement section on the added runs (one LaTeX row per dataset)."""
    ci1 = lambda v: ci(v, 2)  # noqa: E731
    if 'lora' in have and 'lrs' in have and 'ftes' in have:
        lo, rs, fe = load('lora')['per'], load('lrs')['per'], load('ftes')['per']
        L = []
        for ds in NAME:
            la = rs[ds]['land']
            L.append('%s & %.2f & %.2f & %.2f & %.2f & %.2f & %.2f & %s & %s & %s \\\\' % (
                NAME[ds], la['FT'], la['FTE'], la['LR'], la['FTS'], la['FTES'], la['LRS'], ci1(lo[ds]['n25']['FT_LR']),
                ci1(fe[ds]['FTES_FTS']), ci1(rs[ds]['LRS_LR'])))
        M['subAdaptRows'] = '\n'.join(L)
        L = []
        for ds in NAME:
            la = rs[ds]['land']
            L.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (
                NAME[ds], ci1(fe[ds]['FTE_FTEh']), sg(fe[ds]['land']['FTES'] - fe[ds]['land']['FTEh']),
                ci1(rs[ds]['LR_LRSh']), sg(la['LRS'] - la['LRSh']), ' / '.join(str(x) for x in fe[ds]['alphas']),
                ' / '.join(str(x) for x in rs[ds]['alphas'])))
        M['subHalfRows'] = '\n'.join(L)
        L = []
        for ds in NAME:
            m = lo[ds]['u25']['mean']
            f3 = lambda k: '%.1f / %.1f / %.1f' % (m[k]['U'], m[k]['Lab'], m[k]['H'])  # noqa: E731
            L.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (NAME[ds], f3('P'), f3('FTU'), f3('LU'), f3('SLU'), f3('DLU'),
                                                         ci1(lo[ds]['u25']['U'])))
        M['subUnlabRows'] = '\n'.join(L)
    if 'lrs' in have and 'ftes' in have:          # all-class mIoU of the adapted arms, and cost of the new ones
        rs, fe = load('lrs')['per'], load('ftes')['per']
        M['subFullRows'] = '\n'.join('%s & %s \\\\' % (NAME[ds], ' & '.join('%.2f' % rs[ds]['full'][k] for k in
                                      ('P_A', 'FS', 'FT', 'FTE', 'LR', 'FTS', 'FTES', 'LRS'))) for ds in NAME)
        for pre, src in (('fe', fe), ('rs', rs)):
            st = [x for v in src.values() for x in v['s_per_step']]
            pk = [x for v in src.values() for x in v['peak_mb']]
            M[pre + 'StepLo'], M[pre + 'StepHi'] = f'{min(st):.1f}', f'{max(st):.1f}'
            M[pre + 'GB'] = f'{max(pk) / 1024:.1f}'
    if 'fss' in have:
        fs = load('fss')['per']
        M['subFssRows'] = '\n'.join('%s & %.2f & %.2f & %s & %s & %s & %.1f \\\\' % (
            NAME[ds], v['land']['P_A'], v['land']['FSA'], ci1(v['FSA_PA']), ci1(v['FT_FSA']), ci1(v['FS_FSA']),
            v['s_per_tile']) for ds, v in fs.items())
    if 'oem' in have:
        la = load('oem')['per']['land']
        M['subOemRow'] = ', '.join('%.2f' % la[k] for k in ('P_A', 'P_C', 'L_B', 'SS', 'FS', 'FT', 'FTS'))


def write(M, have):
    L = ['% GENERATED by scripts/make_submission_macros.py -- do not edit by hand.',
         '% sources scored: ' + (', '.join(have) or 'none')]
    L += [r'\newcommand{\%s}{%s}' % (k, v) for k, v in sorted(M.items())]
    out = os.path.join(ROOT, 'paper_equal', 'numbers_submission.tex')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('wrote %s: %d macros from %s' % (out, len(M), ', '.join(have) or 'nothing'))


def check():
    M, have = build()
    ok = True
    card = open(os.path.join(ROOT, 'results', 'yan_sc', 'SCORECARD.md')).read() if 'yan' in have else ''

    def t(c, m):
        nonlocal ok
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok &= bool(c)
    if 'yan' in have:
        t('rho +0.25, p 0.723' in card and M['yanRhoXXV'] == '+0.25' and M['yanPXXV'] == '0.72',
          'Yan 25 tiles: macro %s, p %s; scorecard says "rho +0.25, p 0.723"' % (M['yanRhoXXV'], M['yanPXXV']))
        t('rho +0.10, p 0.668' in card and M['yanRhoCC'] == '+0.10', 'Yan 200 tiles: macro %s' % M['yanRhoCC'])
        t(M['yanYoneok'] == 'failed' and M['yanYfourok'] == 'held', 'Yan Y1 failed, Y4 held (as the scorecard)')
        t(M['yanThreeHits'] == 'one' and M['yanThreeOf'] == 'four', 'Yan Y3: one of four')
        cause = open(os.path.join(ROOT, 'results', 'yan_sc', 'FAIL_CAUSE.md')).read()
        t('| LoveDA | −12.0 | +19.0 |' in cause and M['yanToCatchLove'] == '+19.0' and M['yanToLabLove'] == r'\(-\)12.0'
          and M['yanToCatchUav'] == '+12.9', 'flow to the catch-all: LoveDA +19.0 / UAVid +12.9 (FAIL_CAUSE table)')
        t('`car` (s 0.40) loses 11.5' in cause and M['yanVaihCarD'] == r'\(-\)11.5' and M['yanVaihCarS'] == '0.40'
          and M['yanVaihBldD'] == r'\(-\)2.1', 'Vaihingen car / building (FAIL_CAUSE text)')
    if 'lrs' in have:
        c = open(os.path.join(ROOT, 'results', 'sam3ft', 'SCORECARD_lrs.md')).read()
        t('loveda -1.74 [-2.77, -0.66]' in c and M['rsLRSLRLove'] == r'\(-\)1.74 [\(-\)2.77, \(-\)0.66]'
          and M['rsRec'] == 'LR' and M['rsRoneok'] == 'failed', 'LRS: LoveDA LRS - LR, recommendation LR, R1 failed')
        t(M['rsBestLove'] == 'FTS' and M['rsBestUav'] == 'FTES' and M['rsBestOverLRUav'] == '+3.21', 'LRS: best arms')
    if 'lora' in have:
        c = open(os.path.join(ROOT, 'results', 'sam3ft', 'SCORECARD_lora.md')).read()
        t('| dlrsd | 38.01 | 38.30 | 41.66 | 43.51 | 49.05 | 52.97 |' in c and M['lrLRDlr'] == '52.97'
          and M['lrLoneok'] == 'failed' and M['lrLfourok'] == 'held', 'LoRA: DLRSD LR 52.97, L1 failed, L4 held')
        t(M['lrLRFTLo'] == '+1.29' and M['lrLRFTHi'] == '+9.47' and M['lrLRFTN'] == 'four' and M['lrOrderN'] == 'four',
          'LoRA above FT by +1.29 to +9.47 on four (scorecard L1 cells); FT < FTE < LR on four')
        t('28.62 / 59.20 / 38.33' in c and M['lrULULove'] == '28.62' and M['lrHDLULove'] == '50.13', 'LoRA: U/H table')
    if 'fss' in have:
        c = open(os.path.join(ROOT, 'results', 'fss_sam3', 'SCORECARD.md')).read()
        t('uavid +15.12 [+12.66, +16.98]' in c and M['fsFTFSAUav'] == '+15.12 [+12.66, +16.98]'
          and M['fsVtwook'] == 'held' and M['fsVoneok'] == 'failed', 'FSS: UAVid FT - FSA, V2 held, V1 failed')
    if 'oem' in have:
        c = open(os.path.join(ROOT, 'results', 'oem_equal', 'SCORECARD.md')).read()
        t(M['oeNtiles'] == '384' and M['oeNscenes'] == '75', 'OEM: 384 evaluation tiles, 75 regions (as the self-test)')
        t('+6.62 [+4.88, +8.44]' in c and M['oeFTPC'] == '+6.62 [+4.88, +8.44]' and M['oeOfiveok'] == 'failed',
          'OEM: FT - P_C, O5 failed')
    if 'rank_ci' in have:
        c = open(os.path.join(ROOT, 'results', 'rank_ci', 'SUMMARY.md')).read()
        t('| loveda | FTS 56.37 | LR 55.70 | +0.67 [-0.18, +1.48] | no (tie)' in c and M['rcBestLove'] == 'FTS'
          and M['rcResolvedN'] == 'three' and M['rcLRResolvedBestN'] == 'two' and M['rcLRTiedBestN'] == 'two'
          and M['rcLRBehindN'] == 'one', 'rank_ci: winner resolved on three; LR resolved best on two, tied on two, behind on one')
    t(all('\\' not in k for k in M), 'macro names are plain')
    print('SUBMISSION-MACROS-CHECK', 'PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    if '--check' in sys.argv:
        sys.exit(0 if check() else 1)
    write(*build())
