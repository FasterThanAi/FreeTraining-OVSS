#!/usr/bin/env python3
"""Write paper_equal/numbers_ft.tex: the fine-tuned SAM 3 arms of the equal-label paper. No number is typed by hand.

  python scripts/make_ft_macros.py            # writes paper_equal/numbers_ft.tex
  python scripts/make_ft_macros.py --check    # self-test: compares macros with cells copied from the scorecards

Sources (all under results/):
  sam3ft/sam3ft.json       prereg/predict_sam3_finetune.md (F1-F9; SCORECARD.md)
  sam3ft/sam3ft_fuse.json  amendment A1, n = 25 (SCORECARD_fuse.md)
  sam3ft/sam3ft_f200.json  prereg/predict_sam3ft_fuse200.md (SCORECARD_f200.md)
  sam3ft/sam3ft_ens.json   prereg/predict_sam3ft_ensemble.md (SCORECARD_ens.md)
  promptc/stagec.json, heo/heo.json   the frozen arms, as in make_equal_macros.py
Every difference is land-cover mIoU, mean of three draws, with its 95% scene interval (draw-paired) where the source
records one. Gains are over the zero-label model P_A on the same 300 evaluation tiles (UAVid: 70 frames).
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, 'results', p)))
DS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
TAG = dict(loveda='Love', potsdam='Pots', vaihingen='Vaih', uavid='Uav', dlrsd='Dlr')
NT = {'5': 'V', '25': 'XXV', '50': 'L', '100': 'C', '200': 'CC'}


WORDS = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}


def sg(x, d=2):
    s = f'{abs(x):.{d}f}'
    return ('+' if x >= 0 else r'\(-\)') + s


def ci(v, d=2):
    return f'{sg(v[0], d)} [{sg(v[1], d)}, {sg(v[2], d)}]'


def build():
    F = R('sam3ft/sam3ft.json')['per']
    A1 = R('sam3ft/sam3ft_fuse.json')['per']
    B = R('sam3ft/sam3ft_f200.json')['per']
    E = R('sam3ft/sam3ft_ens.json')['per']
    C = R('promptc/stagec.json')['per']
    H = R('heo/heo.json')['results']
    M = {}

    def put(name, val, src):
        assert name.isalpha(), name
        assert name not in M, name
        M[name] = (val, src)

    def rng(prefix, vals, src):
        put(prefix + 'Lo', sg(min(vals)), src + ' (min over datasets)')
        put(prefix + 'Hi', sg(max(vals)), src + ' (max over datasets)')

    def heo_gain(ds, n):
        cells = H[ds]['cells']
        g = [cells[d][f'H_A{n}']['land'] - cells[d]['Z_A']['land'] for d in sorted(cells)]
        return sum(g) / len(g)

    # gate: the fine-tune record and Stage C share the zero-label score and the frozen arms on the same tiles
    for ds in DS:
        for n in ['5', '25', '200']:
            a, c = F[ds]['curve'][n]['land'], C[ds][n]['land']
            for k in ('P_A', 'P_C', 'SS', 'FS'):
                assert abs(a[k] - c[k]) < 1e-6, (ds, n, k, a[k], c[k])
        assert abs(A1[ds]['land']['FS'] - C[ds]['25']['land']['FS']) < 1e-6, ds
        assert abs(B[ds]['land']['FS'] - C[ds]['200']['land']['FS']) < 1e-6, ds
        assert abs(B[ds]['land']['FT'] - F[ds]['curve']['200']['land']['FT']) < 1e-6, ds

    # ---------------- the ladder with the fine-tuned arms ----------------
    # at 25 tiles: the deeper fine-tune (FTE), LoRA (LR) and their fused arms (FTES, LRS) from the LRS card, which
    # carries every arm on the same tiles; gate: its shared arms equal the records used above
    X = R('sam3ft/sam3ft_lrs.json')['per']
    for ds in DS:
        a, l25 = F[ds]['curve']['25']['land'], X[ds]['land']
        for k in ('P_A', 'P_C', 'SS', 'FS', 'FT'):
            assert abs(a[k] - l25[k]) < 1e-6, (ds, k, a[k], l25[k])
        assert abs(A1[ds]['land']['FTS'] - l25['FTS']) < 1e-6, ds
    # LoRA at 5 and 200 tiles (task 4, prereg/predict_lora_budgets.md); gate: its FT and FTS equal the records above
    T4 = R('task4/task4.json')['budgets']
    for ds in DS:
        assert abs(T4[ds]['5']['land']['FT'] - F[ds]['curve']['5']['land']['FT']) < 1e-6, ds
        assert abs(T4[ds]['200']['land']['FT'] - F[ds]['curve']['200']['land']['FT']) < 1e-6, ds
        assert abs(T4[ds]['200']['land']['FTS'] - B[ds]['land']['FTS']) < 1e-6, ds
    CBJ = R('cb_equal/cb_equal.json')['per']            # ConceptBank at equal labels (three datasets)
    FSJ = R('fss_controls/fss_controls.json')['per']    # FSS-SAM3, 25 tiles (land: P_A, FSA)
    lad = {}
    for ds in DS:
        for n in ['5', '25', '200']:
            L = F[ds]['curve'][n]['land']
            fts = {'25': A1[ds]['land'].get('FTS'), '200': B[ds]['land'].get('FTS')}.get(n)
            lad[ds, n] = dict(base=L['P_A'], tuned=L['P_C'] - L['P_A'], words=L['L_B'] - L['P_A'],
                              ti=heo_gain(ds, n) if (ds in H and n in ('5', '25')) else None,
                              cb=(CBJ[ds]['n' + n]['land']['CB'] - L['P_A']) if ds in CBJ else None,
                              ex=(FSJ[ds]['land']['FSA'] - L['P_A']) if n == '25' else None,
                              student=L['SS'] - L['P_A'], fused=L['FS'] - L['P_A'], ft=L['FT'] - L['P_A'],
                              fts=None if fts is None else fts - L['P_A'],
                              **{k: (X[ds]['land'][K] - L['P_A'] if n == '25' else None)
                                 for k, K in (('fte', 'FTE'), ('ftes', 'FTES'), ('lr', 'LR'), ('lrs', 'LRS'))})
            if ds in CBJ:
                assert abs(CBJ[ds]['n' + n]['land']['P_A'] - L['P_A']) < 1e-6, (ds, n, 'CB run: other P_A')
            if n == '25':
                assert abs(FSJ[ds]['land']['P_A'] - L['P_A']) < 1e-6, (ds, 'FSS run: other P_A')
            if n in T4[ds]:
                lad[ds, n]['lr'] = T4[ds][n]['land']['LR'] - L['P_A']
            t = NT[n] + TAG[ds]
            put('ftGain' + t, sg(lad[ds, n]['ft']), 'sam3ft.json land FT - P_A')
            put('ftAbs' + t, f"{L['FT']:.2f}", 'sam3ft.json land FT')
            if fts is not None:
                put('ftsGain' + t, sg(lad[ds, n]['fts']), 'fuse/f200 land FTS - P_A')
                put('ftsAbs' + t, f'{fts:.2f}', 'fuse/f200 land FTS')
    keys = ['tuned', 'words', 'ti', 'cb', 'ex', 'student', 'fused', 'ft', 'fts', 'fte', 'ftes', 'lr', 'lrs']
    rows = []
    for ds in DS:
        for i, n in enumerate(['5', '25', '200']):
            r = lad[ds, n]
            best = max(r[k] for k in keys if r[k] is not None)
            cell = lambda k: ('---' if r[k] is None else (r'\textbf{' + sg(r[k]) + '}' if r[k] == best else sg(r[k])))
            lead = (r'\multirow{3}{*}{' + NAME[ds] + '}') if i == 0 else ''
            rows.append(f"{lead} & {n} & {r['base']:.2f} & " + ' & '.join(cell(k) for k in keys) + r' \\')
        rows.append(r'\midrule')
    # OpenEarthMap, the sixth dataset: 25 tiles (prereg/predict_oem_equal.md), with LoRA and the 5-tile runs added later
    # (prereg/predict_oem_confirm.md); gate: the later record repeats every use of the first one
    O, OC = R('oem_equal/oem_equal.json')['per']['land'], R('oem_confirm/oem_confirm.json')
    O25, O5 = OC['full']['land'], OC['five']['land']
    assert all(abs(O25[k] - v) < 1e-6 for k, v in O.items()) and abs(O5['P_A'] - O['P_A']) < 1e-6, 'OpenEarthMap records differ'
    names = dict(tuned='P_C', words='L_B', student='SS', fused='FS', ft='FT', fts='FTS', lr='LR')
    for i, (n, L) in enumerate((('5', O5), ('25', O25))):
        r = {k: (L[names[k]] - L['P_A'] if names.get(k) in L else None) for k in keys}
        best = max(v for v in r.values() if v is not None)
        cell = lambda k: ('---' if r[k] is None else (r'\textbf{' + sg(r[k]) + '}' if r[k] == best else sg(r[k])))  # noqa: E731
        rows.append((r'\multirow{2}{*}{OpenEarthMap}' if i == 0 else '') + f" & {n} & {L['P_A']:.2f} & " + ' & '.join(cell(k) for k in keys) + r' \\')
    put('ftLadderRows', '\n'.join(rows), 'sam3ft.json, sam3ft_fuse.json, sam3ft_f200.json, heo.json (gain over P_A)')
    for n in ['5', '25', '200']:
        bestk = [max((k for k in keys if lad[ds, n][k] is not None), key=lambda k: lad[ds, n][k]) for ds in DS]
        put('ftBestIsFT' + NT[n], str(sum(b in ('ft', 'fts') for b in bestk)), 'datasets where a fine-tuned arm is best')
        put('ftBestIsAdapt' + NT[n], WORDS[sum(b in ('ft', 'fts', 'fte', 'ftes', 'lr', 'lrs') for b in bestk)],
            'datasets where an arm that adapts SAM 3 is best')
        put('ftBestIsLR' + NT[n], WORDS[sum(b == 'lr' for b in bestk)], 'datasets where LoRA is the best arm')
        put('ftBestIsFTonly' + NT[n], WORDS[sum(b == 'ft' for b in bestk)], 'datasets where FT is the best arm')
        if n != '5':
            put('ftBestIsFTS' + NT[n], str(sum(b == 'fts' for b in bestk)), 'datasets where FTS is the best arm')
        rng('ftGainR' + NT[n], [lad[ds, n]['ft'] for ds in DS], 'FT - P_A')
        put('ftGainPos' + NT[n], str(sum(lad[ds, n]['ft'] > 0 for ds in DS)), 'datasets with FT > P_A')
        if n != '5':
            rng('ftsGainR' + NT[n], [lad[ds, n]['fts'] for ds in DS], 'FTS - P_A')
    # 5 tiles: FT - P_A with interval (F5)
    for ds in DS:
        put('ftPAciV' + TAG[ds], ci(F[ds]['curve']['5']['FT_PA']), 'sam3ft.json curve 5 FT_PA')
    put('ftPAaboveV', str(sum(F[ds]['curve']['5']['FT_PA'][1] > 0 for ds in DS)), 'FT - P_A interval above 0 at 5')

    # curves (gain over P_A) for the label-curve figure
    for ds in DS:
        cur = F[ds]['curve']
        put('ftCurveFT' + TAG[ds], ' '.join(f"({n},{cur[n]['land']['FT'] - cur[n]['land']['P_A']:.3f})"
                                           for n in ['5', '25', '50', '100', '200']), 'sam3ft.json FT - P_A')
        put('ftCurveFTS' + TAG[ds], ' '.join(f"({n},{v:.3f})" for n, v in
                                            [('25', lad[ds, '25']['fts']), ('200', lad[ds, '200']['fts'])]),
            'fuse/f200 FTS - P_A')

    # ---------------- the headline table: FTS - FS, FTS - FT, FT - FS at 25 and 200 ----------------
    def b(v):
        s = ci(v)
        return (r'\textbf{' + s + '}') if (v[1] > 0 or v[2] < 0) else s
    rows = []
    for ds in DS:
        fsft25 = F[ds]['curve']['25']['FS_FT']; fsft200 = F[ds]['curve']['200']['FS_FT']
        ftfs25 = [-fsft25[0], -fsft25[2], -fsft25[1]]; ftfs200 = [-fsft200[0], -fsft200[2], -fsft200[1]]
        rows.append(f"{NAME[ds]} & 25 & {b(ftfs25)} & {b(A1[ds]['FTS_FT'])} & {b(A1[ds]['FTS_FS'])} \\\\")
        rows.append(f" & 200 & {b(ftfs200)} & {b(B[ds]['FTS_FT'])} & {b(B[ds]['FTS_FS'])} \\\\")
        if ds != DS[-1]:
            rows.append(r'\addlinespace[2pt]')
        t = TAG[ds]
        put('ftFTFSciXXV' + t, ci(ftfs25), 'sam3ft.json curve 25 -(FS_FT)')
        put('ftFTFSciCC' + t, ci(ftfs200), 'sam3ft.json curve 200 -(FS_FT)')
        put('ftFTFSXXV' + t, sg(ftfs25[0]), 'FT - FS at 25')
        put('ftFTFSCC' + t, sg(ftfs200[0]), 'FT - FS at 200')
        put('ftsFSciXXV' + t, ci(A1[ds]['FTS_FS']), 'sam3ft_fuse.json FTS_FS')
        put('ftsFSciCC' + t, ci(B[ds]['FTS_FS']), 'sam3ft_f200.json FTS_FS')
        put('ftsFTciXXV' + t, ci(A1[ds]['FTS_FT']), 'sam3ft_fuse.json FTS_FT')
        put('ftsFTciCC' + t, ci(B[ds]['FTS_FT']), 'sam3ft_f200.json FTS_FT')
        put('ftsSSciCC' + t, ci(B[ds]['FTS_SS']), 'sam3ft_f200.json FTS_SS')
        put('ftsSSciXXV' + t, ci(A1[ds]['FTS_SS']), 'sam3ft_fuse.json FTS_SS')
        put('ftsFullFSXXV' + t, sg(A1[ds]['full_FTS_FS'][0]), 'fuse full FTS - FS')
        put('ftsFullFSCC' + t, sg(B[ds]['full_FTS_FS'][0]), 'f200 full FTS - FS')
        put('ftsFullFTXXV' + t, ci(A1[ds]['full_FTS_FT']), 'fuse full FTS - FT')
        put('ftsFullFTCC' + t, ci(B[ds]['full_FTS_FT']), 'f200 full FTS - FT')
        put('ftsAlphaXXV' + t, ' / '.join(f'{a:g}' for a in A1[ds]['alphas']), 'fuse alphas per draw')
        put('ftsAlphaCC' + t, ' / '.join(f'{a:g}' for a in B[ds]['alphas']), 'f200 alphas per draw')
    put('ftHeadRows', '\n'.join(rows), 'sam3ft.json FS_FT; sam3ft_fuse.json; sam3ft_f200.json')
    for n, S, key in [('25', A1, 'XXV'), ('200', B, 'CC')]:
        rng('ftsFS' + key, [S[ds]['FTS_FS'][0] for ds in DS], 'FTS - FS')
        put('ftsFSabove' + key, str(sum(S[ds]['FTS_FS'][1] > 0 for ds in DS)), 'FTS - FS interval above 0')
        rng('ftsFT' + key, [S[ds]['FTS_FT'][0] for ds in DS], 'FTS - FT')
        put('ftsFTabove' + key, str(sum(S[ds]['FTS_FT'][1] > 0 for ds in DS)), 'FTS - FT interval above 0')
        rng('ftsSS' + key, [S[ds]['FTS_SS'][0] for ds in DS], 'FTS - SS')
        put('ftsSSabove' + key, str(sum(S[ds]['FTS_SS'][1] > 0 for ds in DS)), 'FTS - SS interval above 0')
        rng('ftsFullFS' + key, [S[ds]['full_FTS_FS'][0] for ds in DS], 'full FTS - FS')
        ftfs = [-F[ds]['curve'][n]['FS_FT'][0] for ds in DS]
        rng('ftFTFS' + key, ftfs, 'FT - FS')
        put('ftFTFSabove' + key, str(sum(-F[ds]['curve'][n]['FS_FT'][2] > 0 for ds in DS)), 'FT - FS interval above 0')
        put('ftFTFSbelow' + key, str(sum(-F[ds]['curve'][n]['FS_FT'][1] < 0 for ds in DS)), 'FT - FS interval below 0')
    # FT against the frozen arms at 25 (F3, F4) and the network alone
    for k, nm in [('FT_PC', 'ftPC'), ('FT_LB', 'ftLB'), ('FT_SS', 'ftSS')]:
        for n in ['25', '200']:
            v = [F[ds]['curve'][n][k] for ds in DS]
            rng(nm + NT[n], [x[0] for x in v], 'sam3ft.json ' + k)
            put(nm + 'above' + NT[n], str(sum(x[1] > 0 for x in v)), k + ' interval above 0')
            for ds, x in zip(DS, v):
                put(nm + 'ci' + NT[n] + TAG[ds], ci(x), 'sam3ft.json ' + k)
    # FT against textual inversion at 25 (gains over each code's own base; not paired)
    put('ftVsTIXXV', ', '.join(f"{NAME[ds]} {sg(lad[ds, '25']['ft'])} against {sg(lad[ds, '25']['ti'])}"
                               for ds in DS if lad[ds, '25']['ti'] is not None), 'FT gain vs TI gain at 25')

    # supplement: every budget of the fine-tune (P1-P6), with intervals
    rows = []
    for ds in DS:
        for i, n in enumerate(['5', '25', '50', '100', '200']):
            c = F[ds]['curve'][n]
            fsft = c['FS_FT']; ftfs = [-fsft[0], -fsft[2], -fsft[1]]
            lead = (r'\multirow{5}{*}{' + NAME[ds] + '}') if i == 0 else ''
            rows.append(f"{lead} & {n} & {c['land']['FT']:.2f} & {ci(c['FT_PA'])} & {ci(c['FT_PC'])} & "
                        f"{ci(c['FT_LB'])} & {ci(ftfs)} \\\\")
        if ds != DS[-1]:
            rows.append(r'\midrule')
    put('ftCurveRows', '\n'.join(rows), 'sam3ft.json curve (FT, FT_PA, FT_PC, FT_LB, -FS_FT)')

    # ---------------- what carries the gain (descriptive, A1 reading and E-run) ----------------
    for ds in DS:
        t = TAG[ds]
        put('ftFTFThXXV' + t, ci(A1[ds]['FT_FTh']), 'fuse FT - FTh (halves cost)')
        put('ftFTFThCC' + t, ci(B[ds]['FT_FTh']), 'f200 FT - FTh')
        put('ftsFThCC' + t, ci(B[ds]['FTS_FTh']), 'f200 FTS - FTh')
        e = E[ds]
        put('ftEnsXXV' + t, ci(e['FTm_FT1']), 'ens FTm - FT1')
        put('ftScaleXXV' + t, ci(e['FT1C_FT1']), 'ens FT1C - FT1')
        put('ftSeedXXV' + t, f"{e['seed_spread']:.2f}" if isinstance(e['seed_spread'], (int, float))
            else f"{e['seed_spread'][0]:.2f}", 'ens mean |FT2 - FT1|')
        put('ftSeedFTTwo' + t, ci(e['FT2_FT1']), 'ens FT2 - FT1')
    # deeper fine-tune (F7, F8)
    for ds in DS:
        t = TAG[ds]; e25 = F[ds]['E25']
        put('fteFTci' + t, ci(e25['FTE_FT']), 'sam3ft.json E25 FTE_FT')
        put('fteAbs' + t, f"{e25['land']:.2f}", 'sam3ft.json E25 land')
        put('fteGain' + t, sg(e25['land'] - F[ds]['curve']['25']['land']['P_A']), 'FTE - P_A')
        put('fteMinusFTS' + t, sg(e25['land'] - A1[ds]['land']['FTS']), 'FTE - FTS (descriptive, not paired)')
    rng('fteFT', [F[ds]['E25']['FTE_FT'][0] for ds in DS], 'FTE - FT')
    put('fteFTSbeats', str(sum(F[ds]['E25']['land'] > A1[ds]['land']['FTS'] for ds in DS)), 'datasets FTE > FTS')
    # hindsight (F9)
    for ds in DS:
        h = F[ds]['H']
        put('ftHind' + TAG[ds], sg(h['FS_best']), 'sam3ft.json H FS_best (draw 0)')
    # classes never labelled (F6)
    for ds in DS:
        u = F[ds]['U']; t = TAG[ds]
        put('ftUnseen' + t, ci(u['FTU_PU_unseen']), 'sam3ft.json U FTU_PU_unseen')
        put('ftUnseenMean' + t, sg(u['FTU_PU_unseen'][0]), 'sam3ft.json U FTU_PU_unseen mean')
        put('ftSeen' + t, sg(u['FTU_PU_seen'][0]), 'sam3ft.json U FTU_PU_seen mean')
        put('ftWordsUnseen' + t, sg(u['LU_PU_unseen'][0]), 'sam3ft.json U LU_PU_unseen')
        put('ftUnseenCls' + t, ', '.join(r'\cls{' + c + '}' for c in u['classes']), 'sam3ft.json U classes')
    # where the never-labelled pixels go, published -> fine-tuned (descriptive; scripts/sam3ft_unseen_flow.py)
    UF = R('sam3ft/unseen_flow.json')
    rows = []
    for ds in DS:
        p, f = UF[ds]['P_U'], UF[ds]['FT_U']
        rows.append(f"{NAME[ds]} & {p['kept']:.1f} & {f['kept']:.1f} & {p['to_labelled']:.1f} & {f['to_labelled']:.1f} & "
                    f"{p['discarded']:.1f} & {f['discarded']:.1f} \\\\")
    put('ftFlowRows', '\n'.join(rows), 'sam3ft/unseen_flow.json P_U and FT_U shares (%)')
    put('ftUnseenLose', str(sum(F[ds]['U']['FTU_PU_unseen'][2] < 0 for ds in DS)), 'unseen interval below 0')
    rng('ftUnseenR', [F[ds]['U']['FTU_PU_unseen'][0] for ds in DS], 'FT_U - P_U unseen')
    # labels from one LoveDA region (prereg/predict_sam3ft_region.md, R1-R4)
    RG = R('sam3ft/sam3ft_region.json')['per']['cells']
    for key, nm in [('FT - zero labels', 'ftRegPA'), ('FT - fused', 'ftRegFS'), ('FT - tuned', 'ftRegPC')]:
        for n in ['25', '200']:
            c = RG[f'{key}|{n}']['land']
            put(nm + NT[n], ci([c['est'], c['lo'], c['hi']]), f'sam3ft_region.json {key}|{n} land')
            put(nm + 'Draws' + NT[n], ', '.join(sg(x) for x in c['per_draw']), f'sam3ft_region.json {key}|{n} per region')
    put('ftRegPAFullXXV', sg(RG['FT - zero labels|25']['full']['est']), 'region FT - P_A full, 25')

    # where fine-tuning's newly correct pixels come from (prereg/predict_sam3ft_pixels.md, X1-X3; descriptive)
    PX = R('sam3ft/sam3ft_pixels.json')['per']
    for n in ['5', '25']:
        for ds in DS:
            g = PX[ds]['n' + n]['gain']; t = TAG[ds]
            put('pxWC' + NT[n] + t, f"{g['wrong_to_correct']:.1f}", f'sam3ft_pixels.json {ds} n{n} wrong->correct (% of land-cover px)')
            put('pxDC' + NT[n] + t, f"{g['disc_to_correct']:.1f}", f'sam3ft_pixels.json {ds} n{n} discarded->correct (% of land-cover px)')
        put('pxWrongWins' + NT[n], str(sum(PX[ds]['n' + n]['gain']['wrong_to_correct'] > PX[ds]['n' + n]['gain']['disc_to_correct']
                                         for ds in DS)), f'datasets with wrong->correct > discarded->correct, n{n}')
    for ds in DS:
        put('pxOfDiscV' + TAG[ds], f"{PX[ds]['n5']['of_disc']['correct']:.1f}", f'sam3ft_pixels.json {ds} n5 of_disc correct (%)')
    put('pxDiscHalfV', str(sum(PX[ds]['n5']['of_disc']['correct'] < 50 for ds in DS)), 'n5 datasets with of_disc correct < 50%')
    keep = [PX[ds]['n25']['of_correct']['correct'] for ds in DS]
    put('pxKeepXXVLo', f'{min(keep):.1f}', 'n25 of published-correct, FT keeps (min %)')
    put('pxKeepXXVHi', f'{max(keep):.1f}', 'n25 of published-correct, FT keeps (max %)')

    # never-labelled classes after fine-tuning: known remedies, phase 0 (prereg/predict_sam3ft_scope.md, Z1-Z6)
    SC = R('sam3ft/sam3ft_scope.json')['per']
    lose = [ds for ds in DS if SC[ds]['recovered']['D'] is not None]       # FT loses never-labelled classes there
    put('scNLose', str(len(lose)), 'sam3ft_scope.json: datasets where FT loses never-labelled classes (recovered defined)')
    rng('scDefRec', [SC[ds]['recovered']['D'] for ds in lose], 'scope D (deferral) recovered share of FT loss')
    M['scDefRecLo'] = (f"{min(SC[ds]['recovered']['D'] for ds in lose):.2f}", M['scDefRecLo'][1])
    M['scDefRecHi'] = (f"{max(SC[ds]['recovered']['D'] for ds in lose):.2f}", M['scDefRecHi'][1])
    rng('scDefPLand', [SC[ds]['ci']['D_P_land'][0] for ds in DS], 'scope D - P land-cover')
    rng('scScopeRec', [SC[ds]['recovered']['S'] for ds in lose], 'scope S recovered share')
    M['scScopeRecLo'] = (f"{min(SC[ds]['recovered']['S'] for ds in lose):.2f}".replace('-', r'\(-\)'), M['scScopeRecLo'][1])
    M['scScopeRecHi'] = (f"{max(SC[ds]['recovered']['S'] for ds in lose):.2f}".replace('-', r'\(-\)'), M['scScopeRecHi'][1])
    rng('scOBH', [SC[ds]['ci']['O_B_H'][0] for ds in lose], 'scope O - B on H (anchor ceiling over best label-free arm)')
    for ds in DS:
        t = TAG[ds]
        put('scDefFTLab' + t, ci(SC[ds]['ci']['D_FT_Lab']), f'sam3ft_scope.json {ds} D - FT labelled')
        put('scDefFTU' + t, ci(SC[ds]['ci']['D_FT_U']), f'sam3ft_scope.json {ds} D - FT never-labelled')
        put('scDefPLand' + t, ci(SC[ds]['ci']['D_P_land']), f'sam3ft_scope.json {ds} D - P land-cover')
        put('scWKept' + t, f"{SC[ds]['kept']['W']:.2f}", f'sam3ft_scope.json {ds} WiSE-FT kept share')

    # never-labelled pixels as negatives (prereg/predict_sam3ft_neg.md, N1-N5)
    NG = R('sam3ft/sam3ft_neg.json')['per']
    for ds in DS:
        t = TAG[ds]
        for key, nm in [('N_FT_U', 'ngUFT'), ('N_P_U', 'ngUP'), ('N_FT_Lab', 'ngLabFT'), ('N_FT_land', 'ngLandFT')]:
            put(nm + t, ci(NG[ds][key]), f'sam3ft_neg.json {ds} {key}')
    put('ngHalved', str(sum(NG[ds]['N_FT_U'][0] >= 0.5 * -NG[ds]['FT_P_U'][0] and NG[ds]['N_FT_U'][1] > 0
                            and NG[ds]['N_FT_U'][0] > NG[ds]['noise']['U'] for ds in lose)),
        'N1: losing datasets where N recovers >= half of FT loss, interval > 0, beyond noise')

    # the anchor, phase 1 (prereg/predict_sam3ft_anchor.md, A1-A5; SCORECARD_anchor.md)
    AN = R('sam3ft/sam3ft_anchor.json')['per']
    LOSING = ['loveda', 'vaihingen', 'uavid', 'dlrsd']                    # fixed in the pre-registration
    for ds in DS:
        t = TAG[ds]
        for key, nm in [('SA_B_H', 'anSABH'), ('SA_N_H', 'anSANH'), ('SA_SEv_H', 'anSASEvH'), ('A_N_H', 'anANH'),
                        ('SA_FT_H', 'anSAFTH'), ('SA_P_land', 'anSAPLand')]:
            put(nm + t, ci(AN[ds]['ci'][key]), f'sam3ft_anchor.json {ds} {key}')
        put('anB' + t, AN[ds]['B'], f'sam3ft_anchor.json {ds} B (phase 0 best label-free arm)')
    put('anANLabUav', ci(AN['uavid']['ci']['A_N_Lab']), 'sam3ft_anchor.json uavid A_N_Lab (A4)')
    put('anAonePass', str(sum(AN[ds]['ci']['SA_B_H'][0] >= 1.0 and AN[ds]['ci']['SA_B_H'][1] > max(0, AN[ds]['nu_H'])
                              for ds in LOSING)), 'A1: losing datasets with SA - B on H >= +1.0, interval > 0 and > nu_H')
    put('anAtwoPass', str(sum(AN[ds]['ci']['SA_N_H'][0] > 0 and AN[ds]['ci']['SA_N_H'][1] > 0 for ds in LOSING)),
        'A2: losing datasets with SA - N on H > 0, interval > 0')
    put('anAfivePass', str(sum(AN[ds]['ci']['SA_SEv_H'][0] > 0 and AN[ds]['ci']['SA_SEv_H'][1] > 0 for ds in LOSING)),
        'A5: losing datasets with SA - SEv on H > 0, interval > 0')
    put('anANPos', str(sum(AN[ds]['ci']['A_N_H'][1] > 0 for ds in LOSING)),
        'descriptive: losing datasets with A - N on H interval above 0')
    kept = [AN[ds]['kept']['SA'] for ds in DS]
    put('anKeptLo', f'{min(kept):.2f}', 'kept(SA) min over datasets'); put('anKeptHi', f'{max(kept):.2f}', 'kept(SA) max')
    for ds, t in (('loveda', 'Love'),):
        for arm in ('A', 'SA', 'N'):
            put('anU' + arm + t, f"{AN[ds]['mean'][arm]['U']:.2f}", f'sam3ft_anchor.json {ds} mean {arm} U')
    put('anStepLo', f"{min(AN[ds]['cost']['A']['s_per_step'] for ds in DS):.2f}", 'anchor A s per step (min)')
    put('anStepHi', f"{max(AN[ds]['cost']['A']['s_per_step'] for ds in DS):.2f}", 'anchor A s per step (max)')

    # the anchor at 25 tiles (prereg/predict_sam3ft_anchor25.md + A1-A3, Q1-Q5; SCORECARD_anchor25.md). Prefix aq.
    AQ = R('sam3ft/sam3ft_anchor25.json')
    Q, L25 = AQ['per'], AQ['room']['L']
    ARMNAME = dict(N='negatives', CSf='calibrated stacking', E='geometric ensemble', DFT='deferral')
    for ds in DS:
        t, c = TAG[ds], Q[ds]['ci']
        for key, nm in [('FT|P|U', 'aqFTPU'), ('SA|FT|H', 'aqSAFTH'), ('SA|P|H', 'aqSAPH'), ('SA|maxNB|H', 'aqSAmaxH'),
                        ('SA|N|H', 'aqSANH'), ('SN|FT|H', 'aqSNFTH'), ('SA|FT|Lab', 'aqSAFTLab')]:
            put(nm + t, ci(c[key]), f'sam3ft_anchor25.json {ds} {key}')
        put('aqMax' + t, ARMNAME[Q[ds]['maxNB']], f'sam3ft_anchor25.json {ds} maxNB (by mean H)')
        k = Q[ds]['kept']['SA']
        put('aqKept' + t, f'{k:.2f}' if k is not None else '---', f'sam3ft_anchor25.json {ds} kept(SA), None = undefined')
        mn = Q[ds]['mean']
        put('aqDefFTH' + t, sg(mn['DFT']['H'] - mn['FT']['H']), f'sam3ft_anchor25.json {ds} mean H DFT - FT (no interval)')
        put('aqDefPH' + t, sg(mn['DFT']['H'] - mn['P']['H']), f'sam3ft_anchor25.json {ds} mean H DFT - P (no interval)')
        put('aqOFTH' + t, ci(c['OFT|FT|H']), f'sam3ft_anchor25.json {ds} OFT|FT|H (G-room bound)')
    put('aqLose', str(len(L25)), 'G-room losing set size (FT_U25 - P on U < -0.5)')
    put('aqQone', str(sum(Q[ds]['ci']['SA|FT|H'][0] >= 1.0 and Q[ds]['ci']['SA|FT|H'][1] > 0 for ds in L25)),
        'Q1: losing datasets with SA - FT on H >= +1.0, interval > 0')
    put('aqQtwo', str(sum(Q[ds]['ci']['SA|maxNB|H'][0] > 0 and Q[ds]['ci']['SA|maxNB|H'][1] > 0 for ds in L25)),
        'Q2: losing datasets with SA - max(N, B) on H > 0, interval > 0')
    put('aqQthree', str(sum(Q[ds]['kept']['SA'] is not None and Q[ds]['kept']['SA'] >= 0.9 for ds in DS)),
        'Q3: datasets with kept(SA) >= 0.9 (undefined = not kept)')
    put('aqQfour', str(sum(Q[ds]['ci']['SA|FT|H'][0] >= -0.5 and Q[ds]['ci']['SA|P|H'][0] >= 0 for ds in DS)),
        'Q4: datasets with SA - FT on H >= -0.5 and SA - P on H >= 0')
    put('aqQfive', str(sum((Q[ds]['ci']['SA|N|H'][0] > 0) == (AN[ds]['ci']['SA_N_H'][0] > 0) for ds in DS)),
        'Q5: datasets where the sign of SA - N on H equals the 200-tile sign (sam3ft_anchor.json)')
    put('aqDefAbove', str(sum(Q[ds]['mean']['DFT']['H'] > Q[ds]['mean']['FT']['H'] for ds in L25)),
        'descriptive: losing datasets with mean H DFT > FT')
    rec = [(Q[ds]['mean']['DFT']['U'] - Q[ds]['mean']['FT']['U']) / (Q[ds]['mean']['P']['U'] - Q[ds]['mean']['FT']['U'])
           for ds in L25]
    put('aqDefRecLo', f'{min(rec):.2f}', 'descriptive: deferral share of the never-labelled loss won back, (DFT-FT)/(P-FT) on U, min over losing')
    put('aqDefRecHi', f'{max(rec):.2f}', 'same, max over losing')
    put('aqSNpos', str(sum(Q[ds]['ci']['SN|FT|H'][1] > 0 for ds in DS)), 'descriptive: SN - FT on H interval above 0')
    cls = Q['dlrsd']['classes']
    for name, tag in (('water', 'Water'), ('ship', 'Ship')):
        i = cls.index(name)
        for arm in ('A', 'SA', 'P'):
            put('aq' + tag + arm + 'Dlr', f"{Q['dlrsd']['per_class'][arm][i]:.2f}", f'sam3ft_anchor25.json dlrsd per_class {arm} {name}')
    put('aqFTLabPDlr', sg(Q['dlrsd']['mean']['FT']['Lab'] - Q['dlrsd']['mean']['P']['Lab']), 'dlrsd mean Lab FT - P')
    put('aqStepLo', f"{min(Q[ds]['cost']['A']['s_per_step'] for ds in DS):.2f}", 'anchor25 A s per step (min)')
    put('aqStepHi', f"{max(Q[ds]['cost']['A']['s_per_step'] for ds in DS):.2f}", 'anchor25 A s per step (max)')

    # cost
    c = [F[ds]['curve']['25']['cost'] for ds in DS]
    put('ftParams', f"{c[0]['n_trained'] / 1e6:.1f}", 'sam3ft.json cost n_trained (millions)')
    put('fteParams', f"{F['loveda']['E25']['cost']['n_trained'] / 1e6:.1f}", 'E25 cost n_trained (millions)')
    put('ftStepLo', f"{min(x['s_per_step'] for x in c):.2f}", 's per step'); put('ftStepHi', f"{max(x['s_per_step'] for x in c):.2f}", 's per step')
    put('ftGB', f"{max(x['peak_mb'] for x in c) / 1024:.1f}", 'peak GB'); put('fteGB', f"{max(F[ds]['E25']['cost']['peak_mb'] for ds in DS) / 1024:.1f}", 'peak GB')
    put('ftMinLo', f"{250 * min(x['s_per_step'] for x in c) / 60:.0f}", '250 steps, minutes')
    put('ftMinHi', f"{250 * max(x['s_per_step'] for x in c) / 60:.0f}", '250 steps, minutes')
    return M


def write(M, path):
    out = ['% GENERATED by scripts/make_ft_macros.py -- do not edit by hand.']
    for k, (v, src) in M.items():
        out.append(f'% {src}')
        out.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    open(path, 'w').write('\n'.join(out) + '\n')


def check(M):
    """Cells copied by hand from the generated scorecards (SCORECARD*.md in results/sam3ft)."""
    exp = {
        'ftsFSciXXVLove': r'+3.92 [+3.10, +4.72]',         # SCORECARD_fuse A1-2
        'ftsFSciCCDlr': r'+4.97 [+3.70, +6.36]',           # SCORECARD_f200 B1
        'ftsFTciCCLove': r'+4.23 [+3.58, +4.90]',          # SCORECARD_f200 B2
        'ftFTFSciXXVLove': r'+1.96 [+0.84, +3.00]',        # SCORECARD F1 loveda -1.96 [-3.00, -0.84], negated
        'ftUnseenVaih': r'\(-\)18.41 [\(-\)21.27, \(-\)15.46]',  # SCORECARD F6
        'fteFTciDlr': r'+5.55 [+4.17, +6.77]',             # SCORECARD F7
        'ftHindDlr': r'\(-\)11.68',                         # SCORECARD F9
        'ftPAciVUav': r'+8.72 [+6.63, +10.56]',             # SCORECARD F5
        'ftAbsXXVLove': '54.42', 'ftsAbsXXVLove': '56.37', 'ftsAbsCCLove': '64.18',
        'ftParams': '40.5', 'fteParams': '151.8',
        'pxWCVLove': '2.6', 'pxDCVLove': '6.7', 'pxDCXXVLove': '12.6', 'pxWCXXVDlr': '12.8',   # SCORECARD_pixels X1, X2
        'pxOfDiscVVaih': '59.5', 'pxOfDiscVLove': '22.2',                                       # SCORECARD_pixels X3
        'scNLose': '4', 'scDefRecLo': '0.90', 'scDefRecHi': '1.06',                             # SCORECARD_scope Z4
        'scOBHLo': '+4.74', 'scOBHHi': '+13.54',                                                # SCORECARD_scope Z1
        'scScopeRecLo': r'\(-\)4.75', 'scScopeRecHi': r'\(-\)0.48',                            # SCORECARD_scope Z2
        'scDefPLandLove': r'+8.93 [+7.66, +10.14]',                                             # SCORECARD_scope loveda D - P
        'ngUFTVaih': r'+22.19 [+19.70, +24.46]', 'ngLabFTUav': r'\(-\)7.95 [\(-\)9.33, \(-\)6.11]',  # SCORECARD_neg
        'ngUPDlr': r'\(-\)6.13 [\(-\)8.52, \(-\)3.74]', 'ngHalved': '3',                       # SCORECARD_neg N4, N1
        'anSABHVaih': r'+2.09 [+1.53, +2.70]', 'anSABHLove': r'\(-\)0.30 [\(-\)0.91, +0.31]',  # SCORECARD_anchor A1
        'anSANHLove': r'\(-\)1.40 [\(-\)2.28, \(-\)0.52]', 'anSANHUav': r'+11.40 [+8.84, +13.48]',  # A2
        'anANLabUav': r'+3.35 [+2.67, +3.75]', 'anSASEvHUav': r'+4.37 [+2.83, +5.91]',          # A4, A5
        'anANHLove': r'+1.04 [+0.44, +1.72]', 'anKeptLo': '1.02', 'anKeptHi': '1.96',           # loveda table, A3
        'anAonePass': '3', 'anAtwoPass': '2', 'anAfivePass': '4', 'anANPos': '3',
        'anUALove': '46.53', 'anUSALove': '43.07', 'anBLove': 'CSf', 'anBUav': 'E',
        # SCORECARD_anchor25.md (Q1-Q5 and the per-dataset lines)
        'aqLose': '4', 'aqQone': '4', 'aqQtwo': '1', 'aqQthree': '4', 'aqQfour': '4', 'aqQfive': '3',
        'aqFTPULove': r'\(-\)4.16 [\(-\)5.63, \(-\)2.60]', 'aqFTPUPots': r'+0.23 [\(-\)0.94, +1.48]',
        'aqSAFTHLove': r'+3.72 [+2.51, +4.81]', 'aqSAFTHUav': r'+13.78 [+11.15, +16.44]',
        'aqSAmaxHUav': r'+5.21 [+3.62, +6.42]', 'aqSAmaxHDlr': r'\(-\)0.46 [\(-\)2.48, +1.65]',
        'aqSAPHDlr': r'\(-\)0.09 [\(-\)2.09, +2.06]', 'aqSANHLove': r'+0.60 [\(-\)0.43, +1.62]',
        'aqSNFTHPots': r'+0.64 [+0.02, +1.27]', 'aqKeptLove': '1.28', 'aqKeptDlr': '---',
        'aqMaxLove': 'calibrated stacking', 'aqMaxVaih': 'negatives', 'aqWaterADlr': '42.65', 'aqWaterSADlr': '35.00',
        'aqShipADlr': '24.63', 'aqShipSADlr': '7.91',
        'aqDefRecLo': '0.97', 'aqDefRecHi': '1.08',     # from the scorecard's U columns: (DFT - FT) / (P - FT)
    }
    bad = [(k, M[k][0], v) for k, v in exp.items() if M[k][0] != v]
    for b in bad:
        print('MISMATCH', b)
    print(f'{len(exp) - len(bad)} of {len(exp)} checked cells agree;', len(M), 'macros')
    return not bad


if __name__ == '__main__':
    M = build()
    if '--check' in sys.argv:
        sys.exit(0 if check(M) else 1)
    write(M, os.path.join(ROOT, 'paper_equal', 'numbers_ft.tex'))
    print('wrote paper_equal/numbers_ft.tex,', len(M), 'macros')
