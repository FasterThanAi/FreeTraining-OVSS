#!/usr/bin/env python3
"""Write paper_equal/numbers_revision.tex from the revision records. No number in the paper is typed by hand.

  python scripts/make_revision_macros.py            # writes paper_equal/numbers_revision.tex
  python scripts/make_revision_macros.py --check    # self-test against cells printed in the generated scorecards

Sources (results/): revision_cpu/revision_cpu.json, fusion_ext/fusion_ext.json, loveda_blocks/check.json,
fair/potsdam_SegEarth-OV3.json, label_curve/label_curve.json (when present).
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, 'results', p)))          # noqa: E731
HAS = lambda p: os.path.isfile(os.path.join(ROOT, 'results', p))          # noqa: E731
DS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
TAG = dict(loveda='Love', potsdam='Pots', vaihingen='Vaih', uavid='Uav', dlrsd='Dlr')
NT = {5: 'V', 10: 'X', 15: 'XV', 25: 'XXV', 50: 'L', 100: 'C', 200: 'CC'}


def sg(x, d=2):
    s = f'{abs(x):.{d}f}'
    return ('+' if x >= 0 else r'\(-\)') + s


def cid(r, d=2):
    return f"{sg(r['est'], d)} [{sg(r['lo'], d)}, {sg(r['hi'], d)}]"


def build():
    M = {}

    def put(k, v, src):
        if k in M:
            raise SystemExit('duplicate macro ' + k)
        M[k] = (v, src)
    V = R('revision_cpu/revision_cpu.json')
    P = {p['id'].split()[0]: p for p in V['predictions']}
    X = V['results']
    put('rvPassed', str(sum(p['ok'] for p in V['predictions'])), 'revision_cpu predictions passed')
    put('rvPreds', str(len(V['predictions'])), 'revision_cpu predictions')
    # ---- splits (W1)
    chk = R('loveda_blocks/check.json')
    put('rvLoveTouch', f"{100 * sum(d['border'] for d in chk['draws']) / len(chk['draws']):.0f}", 'loveda_blocks border share, mean of draws')
    how = R('fair/potsdam_SegEarth-OV3.json')['seeds'][0]['how']          # 'group-disjoint, calibration from 2 of 14 groups'
    a, b = how.split('from ')[1].split(' groups')[0].split(' of ')
    put('rvPotsCalScenes', a, 'fair potsdam how'); put('rvPotsScenes', b, 'fair potsdam how')
    # ---- R1 leakage
    L = X['loveda']['leak']
    put('rvPlaced', str(chk['placed']), 'loveda_blocks placed val tiles')
    put('rvUnplacedMax', str(max(len(x) for v in L['n_clean'].values() for x in v['unplaced_labelled'])),
        'most unplaced labelled tiles in a draw')
    put('rvUnplacedFree', ', '.join(n for n, v in L['n_clean'].items() if not any(v['unplaced_labelled'])),
        'budgets with no unplaced labelled tile')
    for n in (25, 200):
        c = L['cells'][f'fused - tuned|{n}']
        put(f'rvLeakAll{NT[n]}', cid(c['all']), 'R1 all tiles'); put(f'rvLeakClean{NT[n]}', cid(c['clean']), 'R1 clean')
        put(f'rvLeakBlock{NT[n]}', cid(c['block']), 'R1 block-clean')
        put(f'rvLeakCleanN{NT[n]}', f"{sum(L['n_clean'][str(n)]['clean']) / 3:.0f}", 'R1 clean tiles per draw (mean)')
        ss = L['cells'][f'network alone|{n}']
        put(f'rvLeakSSdrop{NT[n]}', sg(ss['all']['est'] - ss['clean']['est']), 'R1 network alone all - clean')
        tu = L['cells'][f'tuned|{n}']
        put(f'rvLeakPCdrop{NT[n]}', sg(tu['all']['est'] - tu['clean']['est']), 'R1 tuned all - clean')
    # ---- R2 abstention
    for ds in DS:
        t, r = TAG[ds], X[ds]
        cf = sum(r['coverage']['FS_25']) / 3
        cp = sum(r['coverage']['P_C_25']) / 3
        ca = sum(r['coverage']['P_A']) / 3
        put('rvCovFS' + t, f'{cf:.1f}', 'coverage FS_25'); put('rvCovPC' + t, f'{cp:.1f}', 'coverage P_C_25')
        put('rvCovPA' + t, f'{ca:.1f}', 'coverage P_A')
        put('rvMatched' + t, cid(r['matched_ci']['25']['land']), 'FS - P_C(delta*) at 25')
        put('rvMatchedFull' + t, cid(r['matched_ci']['25']['full']), 'all-class FS - P_C(delta*) at 25')
        put('rvHind' + t, sg(sum(x['fused'] - x['tuned_best'] for x in r['matched']['25']) / 3), 'FS - max_delta P_C at 25')
        z = r['curves']['zero']
        import numpy as np
        lz = np.mean([c_['land'] for c_ in z], 0)
        put('rvAbstain' + t, sg(float(np.nanmax(lz) - lz[0])), 'zero-label curve max - tau 0')
    me = [X[ds]['matched_ci']['25']['land'] for ds in DS]
    put('rvMatchedLo', sg(min(m['est'] for m in me)), 'matched range'); put('rvMatchedHi', sg(max(m['est'] for m in me)), 'matched range')
    put('rvMatchedAbove', str(sum(m['lo'] > 0 for m in me)), 'matched intervals above 0')
    hi_ = [sum(x['fused'] - x['tuned_best'] for x in X[ds]['matched']['25']) / 3 for ds in DS]
    put('rvHindLo', sg(min(hi_)), 'hindsight range'); put('rvHindHi', sg(max(hi_)), 'hindsight range')
    put('rvCovMore', str(sum(sum(X[ds]['coverage']['FS_25']) > sum(X[ds]['coverage']['P_C_25']) for ds in DS)),
        'datasets where fused labels more pixels than tuned at 25')
    import numpy as np
    for ds in DS:
        r, t = X[ds], TAG[ds]
        for key, mac in (('zero', 'rvRCzero'), ('tuned_25', 'rvRCtuned')):
            cv = np.mean([c_['cov'] for c_ in r['curves'][key]], 0)
            ld = np.mean([c_['land'] for c_ in r['curves'][key]], 0)
            keep = [i for i in range(0, len(cv), 2) if np.isfinite(cv[i]) and np.isfinite(ld[i])]
            put(mac + t, ' '.join(f'({cv[i]:.2f},{ld[i]:.2f})' for i in keep), 'risk-coverage curve, mean of draws')
        fs = [rc_ for rc_ in r['coverage']['FS_25']]
        lfs = np.mean([x['fused'] for x in r['matched']['25']])
        put('rvRCfused' + t, f'({np.mean(fs):.2f},{lfs:.2f})', 'fused at 25 (coverage, land)')
    # ---- R3 intervals
    for ds in DS:
        t, r = TAG[ds], X[ds]
        h = r['hier']['fused - tuned|25']
        put('rvHier' + t, f"[{sg(h['lo'])}, {sg(h['hi'])}]", 'two-level interval FS - P_C at 25')
        put('rvFullCI' + t, cid(r['table']['fused - tuned|25']['full']), 'all-class FS - P_C at 25')
        put('rvSD' + t, f"{r['table']['fused - tuned|25']['land']['sd']:.2f}", 'sd over draws FS - P_C at 25')
    signs = [x for ds in DS for x in X[ds]['signs']['25']]
    put('rvSignPos', str(sum(x > 0 for x in signs)), 'dataset-draws FS > P_C at 25'); put('rvSignN', str(len(signs)), 'dataset-draws')
    for ds in ('loveda', 'potsdam', 'vaihingen'):
        put('rvTIpaired' + TAG[ds], cid(X[ds]['table']['fused gain - TI gain|25']['land']), '(FS - P_A) - (H_A - Z_A) at 25')
    # supplement table: every Table II cell with interval, both metrics
    rows = []
    for ds in DS:
        for key, v in X[ds]['table'].items():
            name, n = key.split('|')
            if v['land'] is None:
                continue
            rows.append(f"{NAME[ds]} & {n} & {name} & {cid(v['land'])} & {v['land']['sd']:.2f} & {cid(v['full'])} \\\\")
    put('rvTableRows', '\n'.join(rows), 'revision_cpu table')
    # one source for the LoveDA 5-tile textual-inversion interval in both documents (review, 17 Dec): the paper's
    # standard Stage-B scene resamples, as every other interval (heo_audit drew its own resamples: [-7.01, -4.11])
    put('rvTIVLoveCI', cid(X['loveda']['table']['textual inversion|5']['land']), 'revision_cpu table TI|5 LoveDA')
    rows = []
    for ds in DS:
        r = X[ds]
        for n in (5, 25, 200):
            m = r['matched'][str(n)]
            rows.append(f"{NAME[ds]} & {n} & {sum(x['cov_fused'] for x in m) / 3:.1f} & {sum(x['cov_tuned'] for x in m) / 3:.1f} & "
                        f"{sg(r['table'][f'fused - tuned|{n}']['land']['est'])} & {cid(r['matched_ci'][str(n)]['land'])} & "
                        f"{sg(sum(x['fused'] - x['tuned_best'] for x in m) / 3)} \\\\")
    put('rvMatchedRows', '\n'.join(rows), 'revision_cpu matched coverage')
    rows = []
    for key, c in L['cells'].items():
        name, n = key.split('|')
        rows.append(f"{n} & {name} & {cid(c['all'])} & {cid(c['clean'])} & {cid(c['block'])} \\\\")
    put('rvLeakRows', '\n'.join(rows), 'revision_cpu leak')
    # ---- R4 effort
    rows = []
    for ds in DS:
        t = TAG[ds]
        e = X[ds]['effort']
        g = e['25']['grid']
        put('rvTilePx' + t, f"{g[0] * g[1] / 1e6:.2f}", 'pixels per tile (millions), label grid')
        put('rvPxXXV' + t, f"{e['25']['pixels'] / 1e6:.1f}", 'labelled pixels at 25 tiles (millions)')
        put('rvScenesXXV' + t, f"{e['25']['scenes']:.0f}", 'scenes at 25 tiles')
        put('rvClassesXXV' + t, f"{e['25']['classes']:.1f}", 'classes present at 25 tiles')
        put('rvNreal' + t, str(e['25']['n_real']), 'real classes')
        for n in ('5', '25', '50', '100', '200'):
            rows.append(f"{NAME[ds]} & {n} & {g[0]}\\(\\times\\){g[1]} & {e[n]['pixels'] / 1e6:.2f} & {100 * e[n]['share']:.1f} & "
                        f"{e[n]['scenes']:.1f} & {e[n]['classes']:.1f} / {e[n]['n_real']} & {e[n]['per_tile']:.2f} \\\\")
    put('rvEffortRows', '\n'.join(rows), 'revision_cpu effort')
    # ---- part U (classes never labelled)
    F = R('fusion_ext/fusion_ext.json')
    U = F['results']['U']
    rows = []
    for ds in DS:
        if ds not in U:
            continue
        u, t = U[ds], TAG[ds]
        ci3 = lambda v: f'{sg(v[0])} [{sg(v[1])}, {sg(v[2])}]'          # noqa: E731
        put('rvUkeep' + t, ci3(u['keep_unseen']), 'U keep - ref, unlabelled'); put('rvUnaive' + t, sg(u['naive_unseen'][0]), 'U naive - ref')
        put('rvUseen' + t, ci3(u['keep_seen']), 'U keep - ref, labelled'); put('rvUland' + t, ci3(u['keep_land']), 'U keep - ref, land')
        rows.append(f"{NAME[ds]} & {', '.join(u['classes'])} & {u['ref_unseen']:.1f} & {ci3(u['keep_unseen'])} & "
                    f"{sg(u['naive_unseen'][0])} & {ci3(u['keep_seen'])} & {ci3(u['keep_land'])} \\\\")
    put('rvURows', '\n'.join(rows), 'fusion_ext U')
    sv = [U[ds]['keep_seen'][0] for ds in DS if ds in U and U[ds]['keep_unseen'][0] >= -1.0]
    put('rvUseenLo', sg(min(sv)), 'U labelled gain, datasets passing U1'); put('rvUseenHi', sg(max(sv)), 'U labelled gain')
    put('rvUpass', str(sum(U[ds]['keep_unseen'][0] >= -1.0 for ds in DS if ds in U)), 'U1 count')
    nv = [U[ds]['naive_unseen'][0] for ds in DS if ds in U]
    put('rvUnaiveLo', sg(min(nv)), 'U naive min'); put('rvUnaiveHi', sg(max(nv)), 'U naive max')
    Dg = R('fusion_ext/u_diag.json')                                       # descriptive diagnosis (scripts/u_diag.py)
    for ds in ('uavid', 'dlrsd'):
        w, t = Dg[ds]['worst'], TAG[ds]
        put('rvUworstCls' + t, w['cls'], 'u_diag'); put('rvUworstTo' + t, w['to'], 'u_diag')
        put('rvUworstRef' + t, f"{w['iou_ref']:.1f}", 'u_diag'); put('rvUworstKeep' + t, f"{w['iou_keep']:.1f}", 'u_diag')
        put('rvUworstShare' + t, f"{w['share_keep']:.0f}", 'u_diag'); put('rvUworstShareRef' + t, f"{w['share_ref']:.0f}", 'u_diag')
    put('rvUnoLoss', str(sum(Dg[ds]['worst']['drop'] >= 0 for ds in DS)), 'datasets where no labelled class loses')
    # ---- part K (the same comparison on SegEarth-OV, a CLIP pipeline)
    K = F['results']['K']
    PK = {p['key']: p for p in F['predictions']}
    for k, w in (('K1', 'One'), ('K2', 'Two'), ('K3', 'Three'), ('K4', 'Four'), ('K5', 'Five')):
        put('rvKpass' + w, str(PK[k]['passed']), f'fusion_ext {k} datasets passing')
    rows = []
    ci3 = lambda v: f'{sg(v[0])} [{sg(v[1])}, {sg(v[2])}]'              # noqa: E731
    for ds in DS:
        k, t = K[ds], TAG[ds]
        put('rvKfc' + t, ci3(k['K_FS_C']), 'CLIP fused - tuned, land'); put('rvKfcFull' + t, ci3(k['K_FS_C_full']), 'CLIP fused - tuned, all')
        put('rvKsk' + t, ci3(k['S_K']), 'SAM 3 fused - CLIP fused'); put('rvKss' + t, ci3(k['K_SS']), 'CLIP fused - network alone')
        put('rvKsam' + t, ci3(k['S_FS_C']), 'SAM 3 fused - tuned, same students')
        put('rvKzero' + t, f"{k['K_A']:.1f}", 'CLIP no labels'); put('rvKtuned' + t, f"{k['K_C']:.1f}", 'CLIP tuned')
        put('rvKfused' + t, f"{k['K_FS']:.1f}", 'CLIP fused'); put('rvKnet' + t, f"{k['SS']:.1f}", 'network alone')
        put('rvKsamFused' + t, f"{k['S_FS']:.1f}", 'SAM 3 fused, retrained students')
        al = '/'.join(f"{x['K']:g}" for x in k['alphas'])
        rows.append(f"{NAME[ds]} & {k['K_A']:.1f} & {k['K_C']:.1f} & {k['K_FS']:.1f} & {k['SS']:.1f} & {ci3(k['K_FS_C'])} & "
                    f"{ci3(k['S_FS_C'])} & {ci3(k['S_K'])} & {ci3(k['K_SS'])} & {al} \\\\")
    put('rvKRows', '\n'.join(rows), 'fusion_ext K')
    fc = [K[ds]['K_FS_C'][0] for ds in DS]
    put('rvKfcLo', sg(min(fc)), 'K fused - tuned min'); put('rvKfcHi', sg(max(fc)), 'K fused - tuned max')
    sk = [K[ds]['S_K'][0] for ds in DS if K[ds]['S_K'][0] > 0]
    put('rvKskPosLo', sg(min(sk)), 'SAM 3 fused - CLIP fused, smallest positive'); put('rvKskPosHi', sg(max(sk)), 'largest')
    put('rvKskPosN', str(len(sk)), 'datasets where SAM 3 fused > CLIP fused')
    put('rvKskNeg', ', '.join(NAME[ds] for ds in DS if K[ds]['S_K'][0] < 0), 'datasets where CLIP fused > SAM 3 fused')
    rep = [abs(a_ - b_) for ds in DS for a_, b_ in K[ds]['rep']]
    put('rvKrepMax', f'{max(rep):.2f}', 'G-rep largest |retrained - recorded|')
    # ---- G3: LoveDA labels from one region (results/label_curve/label_curve.json), split by domain (descriptive)
    if HAS('label_curve/label_curve.json'):
        LC = R('label_curve/label_curve.json')
        PL = {p['id'].split()[0]: p for p in LC['predictions']}
        cells = LC['results']['region']['cells']
        if cells:
            for k in ('X1', 'X2', 'X3'):
                put('rvPred' + dict(X1='XOne', X2='XTwo', X3='XThree')[k], '\\(\\checkmark\\)' if PL[k].get('ok') else '\\(\\times\\)', f'label_curve {k} verdict')
            for n in (25, 200):
                for arm, tag in (('tuned', 'Tuned'), ('network alone', 'Net'), ('fused', 'Fused'),
                                 ('full-pool fused', 'FD'), ('fused - tuned', 'FT')):
                    put(f'rvReg{tag}{NT[n]}', cid(cells[f'{arm}|{n}']), f'G3 {arm} at {n}')
    if HAS('label_curve/region_domain.json'):
        RD = R('label_curve/region_domain.json')
        pools = [v['pool'] for k, v in RD['draws'].items() if k.startswith('25|')]
        put('rvRegRural', str(pools.count('rural')), 'G3 rural regions'); put('rvRegUrban', str(pools.count('urban')), 'urban')
        for n in (25, 200):
            m = RD['mean'][str(n)]
            put(f'rvRegSameFT{NT[n]}', sg(m['same']['fused_tuned']), 'G3 same-domain fused - tuned (descriptive)')
            put(f'rvRegOtherFT{NT[n]}', sg(m['other']['fused_tuned']), 'G3 other-domain fused - tuned (descriptive)')
            put(f'rvRegSameNet{NT[n]}', sg(m['same']['network']), 'G3 same-domain network alone (descriptive)')
        oth = [100 * v['other']['n'] / (v['other']['n'] + v['same']['n']) for k, v in RD['draws'].items() if k.startswith('25|')]
        put('rvRegOtherLo', f'{min(oth):.0f}', 'share of evaluation tiles from the other domain'); put('rvRegOtherHi', f'{max(oth):.0f}', '')
    # ---- part V: classes never labelled at 25 tiles (results/unseen25/unseen25.json; v_diag.json descriptive)
    if HAS('unseen25/unseen25.json'):
        U5 = R('unseen25/unseen25.json')
        PV = {p['id'].split()[0]: p for p in U5['predictions']}
        for k, w in (('V1', 'One'), ('V2', 'Two'), ('V3', 'Three'), ('V4', 'Four'), ('V5', 'Five'), ('V6', 'Six')):
            put('rvPredV' + w, '\\(\\checkmark\\)' if PV[k]['ok'] else '\\(\\times\\)', f'unseen25 {k} verdict')
        T3, SY, plan = U5['results']['third'], U5['results']['syn'], U5['plan']
        for ds in DS:
            t = TAG[ds]
            for arm, a_ in (('U_keep', 'Keep'), ('U_gate', 'Gate')):
                for m, m_ in (('unlabelled', 'Un'), ('labelled', 'Lab'), ('land', 'Land')):
                    put(f'rvV{a_}{m_}{t}', cid(T3[ds][arm][m]), f'V third {arm} - ref, {m}')
                    put(f'rvVs{a_}{m_}{t}', cid(SY[ds][arm][m]), f'V syn {arm} - ref, {m}')
                put(f'rvVs{a_}Part{t}', cid(SY[ds][arm]['partner']), f'V syn {arm} - ref, partner')
            put('rvVnaiveUn' + t, cid(T3[ds]['U_naive']['unlabelled']), 'V third plain - ref, unlabelled')
            put('rvVheld' + t, plan[ds]['held_name'], 'V syn held class'); put('rvVpartner' + t, plan[ds]['partner_name'], 'V syn partner')
            put('rvVshare' + t, f"{100 * plan[ds]['share']:.0f}", 'V syn share of partner pixels given to held (zero labels)')
        rows = []
        for unit, S_ in (('third', T3), ('syn', SY)):
            for ds in DS:
                cls = ', '.join(S_[ds]['classes']) if len(S_[ds]['classes']) <= 3 else '%d classes, as in Table~\\ref{tab:s_unlab}' % len(S_[ds]['classes'])
                for arm, nm in (('U_naive', 'plain'), ('U_keep', 'neutral'), ('U_gate', 'gated')):
                    v = S_[ds][arm]
                    pt = cid(v['partner']) if 'partner' in v else '--'
                    rows.append(f"{unit if unit == 'third' else 'near-syn.'} & {NAME[ds]} & {cls} & {nm} & {cid(v['unlabelled'])} & "
                                f"{cid(v['labelled'])} & {cid(v['land'])} & {pt} \\\\")
        put('rvVRows', '\n'.join(rows), 'unseen25 tables')
        gl = [T3[ds]['U_gate']['land'] for ds in DS]
        put('rvVgateAbove', str(sum(g['lo'] > 0 for g in gl)), 'third: gated land-cover interval above 0')
        put('rvVgateWithin', str(sum(g['lo'] <= 0 <= g['hi'] for g in gl)), 'third: gated land-cover interval contains 0')
        put('rvVgateBelow', str(sum(g['hi'] < 0 for g in gl)), 'third: gated land-cover interval below 0')
        sl = [SY[ds]['U_gate']['land'] for ds in DS]
        put('rvVsgateAbove', str(sum(g['lo'] > 0 for g in sl)), 'syn: gated land-cover interval above 0')
        put('rvVsgateLo', sg(min(g['est'] for g in sl)), 'syn gated land min'); put('rvVsgateHi', sg(max(g['est'] for g in sl)), 'max')
        if HAS('unseen25/v_diag.json'):
            VD = R('unseen25/v_diag.json')
            put('rvVazero', str(len(VD['alpha_zero'])), 'V draws with alpha 0'); put('rvVadraws', str(VD['n_draws']), 'V unit-dataset-draws')
            for ds in ('uavid', 'dlrsd'):                               # root cause of V2/V3 (descriptive)
                pairs = []
                for d in range(3):
                    for x in VD['draws'][f'third|{ds}|{d}'].get('losses', []):
                        to = max(x['to'], key=x['to'].get)
                        if to != x['cls'] and (x['cls'], to) not in pairs:
                            pairs.append((x['cls'], to))
                put('rvVlossPairs' + TAG[ds], ', '.join(f'\\cls{{{a_}}} \\(\\to\\) \\cls{{{b_}}}' for a_, b_ in pairs),
                    'V third: labelled class -> unlabelled class it loses to (> 3 IoU)')
            for ds in DS:
                dd = [VD['draws'][f'syn|{ds}|{d}'] for d in range(3)]
                for arm in ('ref', 'keep', 'gate'):
                    put(f'rvVpart{arm.capitalize()}{TAG[ds]}', f"{sum(x['partner_' + arm] for x in dd) / 3:.1f}", f'V syn partner IoU {arm}, mean of draws')
    # ---- G3 root cause (descriptive, scripts/g3_diag.py)
    if HAS('label_curve/g3_diag.json'):
        G = R('label_curve/g3_diag.json')
        d0 = G['draws']['0']
        put('rvGthreeBarShare', f"{d0['region_share']['barren']:.1f}", 'G3 draw 0 barren share of labelled pixels, region')
        put('rvGthreeBarShareRand', f"{d0['random_share']['barren']:.1f}", 'random 25 tiles')
        put('rvGthreeBarNet', f"{d0['region_net']['barren']:.1f}", 'G3 draw 0 network-alone barren IoU')
        put('rvGthreeBarNetRand', f"{d0['random_net']['barren']:.1f}", 'Stage C random draw')
        d1 = G['draws']['1']
        put('rvGthreeWatNet', f"{d1['region_net']['water']:.1f}", 'G3 draw 1 water IoU, region network')
        put('rvGthreeWatNetRand', f"{d1['random_net']['water']:.1f}", 'random network')
        put('rvGthreeWatShare', f"{d1['region_share']['water']:.1f}", 'G3 draw 1 water share, region')
        put('rvGthreeWatShareRand', f"{d1['random_share']['water']:.1f}", 'random')
        put('rvGthreeRho', f"{G['spearman_share_vs_region_net']:.2f}", 'rank correlation share vs network IoU')
    # ---- T10 gate G-off (stopped the part): lines printed by label_curve.py tigate into the run log
    if HAS('label_curve/run_log.txt'):
        g = re.findall(r'(\w+): textual inversion, five support tiles: recorded ([\d.]+), offloaded ([\d.]+)',
                       open(os.path.join(ROOT, 'results/label_curve/run_log.txt')).read())
        for ds, r_, o_ in g[-3:]:
            put('rvGoffDiff' + TAG[ds], sg(float(o_) - float(r_)), 'T10 gate: offloaded - recorded, five support tiles')
        if g:
            put('rvGoffWorst', NAME[max(g[-3:], key=lambda x: abs(float(x[2]) - float(x[1])))[0]], 'T10 gate: largest change')
    # ---- G1 label curve at seven budgets, full-pool network (L1-L6), ten draws (D1-D3), ten support tiles (T1-T5)
    if HAS('label_curve/label_curve.json'):
        LC = R('label_curve/label_curve.json')
        PL = {p['id'].split()[0] + (p['id'].split()[-1] if '(' in p['id'] else ''): p for p in LC['predictions']}
        ok = lambda k: '\\(\\checkmark\\)' if PL[k].get('ok') else '\\(\\times\\)'          # noqa: E731
        for k in ('L1(50)', 'L1(100)', 'L2', 'L3', 'L4', 'L5', 'L6', 'D1', 'D2', 'D3', 'T1', 'T2', 'T3', 'T4', 'T5'):
            if k in PL:
                W = dict(zip('123456', ('One', 'Two', 'Three', 'Four', 'Five', 'Six')))
                nm = k[0] + W[k[1]] + {'(50)': 'L', '(100)': 'C'}.get(k[2:], '')      # L1(50) -> LOneL, L4 -> LFour
                put('rvPred' + nm, ok(k), f'label_curve {k} verdict')
        res = LC['results']
        for n in (10, 15, 50, 100):
            ft = [res[ds]['cells'][f'fused - tuned|{n}'] for ds in DS]
            put(f'rvLFTpos{NT[n]}', str(sum(c['lo'] > 0 for c in ft)), f'G1 datasets with fused - tuned interval > 0 at {n}')
            put(f'rvLFTneg{NT[n]}', str(sum(c['hi'] < 0 for c in ft)), f'G1 datasets with fused - tuned interval < 0 at {n}')
            put(f'rvLFTlo{NT[n]}', sg(min(c['est'] for c in ft)), f'G1 fused - tuned min at {n}')
            put(f'rvLFThi{NT[n]}', sg(max(c['est'] for c in ft)), f'G1 fused - tuned max at {n}')
            for ds in DS:
                put(f'rvLFT{NT[n]}{TAG[ds]}', cid(res[ds]['cells'][f'fused - tuned|{n}']), f'G1 fused - tuned at {n}')
        for n in (25, 200):
            fd = [res[ds]['cells'][f'full-pool - fused|{n}'] for ds in DS]
            put(f'rvFDpos{NT[n]}', str(sum(c['lo'] > 0 for c in fd)), f'G1 full-pool - fused interval > 0 at {n}')
            put(f'rvFDlo{NT[n]}', sg(min(c['est'] for c in fd)), f'G1 full-pool - fused min at {n}')
            put(f'rvFDhi{NT[n]}', sg(max(c['est'] for c in fd)), f'G1 full-pool - fused max at {n}')
            for ds in DS:
                put(f'rvFD{NT[n]}{TAG[ds]}', cid(res[ds]['cells'][f'full-pool - fused|{n}']), f'G1 full-pool - fused at {n}')
        put('rvGoneFTXXVLove', cid(res['loveda']['cells']['fused - tuned|25']), 'G1 rerun fused - tuned at 25, LoveDA (alpha refitted)')
        rows = []
        for ds in DS:
            c = res[ds]['cells']
            for n in (5, 10, 15, 25, 50, 100, 200):
                al = '/'.join(f'{a:g}' for a in res[ds]['alpha'][str(n)])
                rows.append(f"{NAME[ds]} & {n} & {cid(c[f'tuned|{n}'])} & {cid(c[f'network alone|{n}'])} & {cid(c[f'fused|{n}'])} & "
                            f"{cid(c[f'fused - tuned|{n}'])} & {cid(c[f'full-pool - fused|{n}'])} & {al} \\\\")
        put('rvCurveRows', '\n'.join(rows), 'label_curve G1 cells (gain over zero labels)')
        if HAS('label_curve/g1_rep_diag.json'):
            G = R('label_curve/g1_rep_diag.json')
            fa = {float(k): v for k, v in G['fused_by_alpha'].items()}
            near = [fa[a] for a in (0.25, 0.5, 1.0)]
            put('rvAlphaLo', f'{min(near):.1f}', 'g1_rep_diag fused, alpha 0.25-1 (LoveDA d1 n25)')
            put('rvAlphaHi', f'{max(near):.1f}', 'g1_rep_diag fused, alpha 0.25-1 (LoveDA d1 n25)')
            put('rvAlphaTied', str(sum(m[-1] <= 0.05 for m in G['margins'])), 'G1 fits with best - runner-up margin <= 0.05')
            put('rvAlphaFits', str(len(G['margins'])), 'G1 fits')
        Dr = res['draws']
        pos = sum(x > 0 for ds in DS for x in Dr[ds]['per_draw'])
        put('rvTenPos', str(pos), 'dataset-draws with fused > tuned, 10 draws'); put('rvTenN', str(sum(len(Dr[ds]['per_draw']) for ds in DS)), '')
        put('rvTenAbove', str(sum(Dr[ds]['hlo'] > 0 for ds in DS)), '10 draws: two-level interval above 0')
        for ds in DS:
            d_ = Dr[ds]
            put('rvTenDraw' + TAG[ds], f"{sg(d_['est'])} [{sg(d_['hlo'])}, {sg(d_['hhi'])}]", '10-draw mean, two-level interval')
        ten = [Dr[ds]['est'] for ds in DS]
        put('rvTenLo', sg(min(ten)), '10-draw mean min'); put('rvTenHi', sg(max(ten)), '10-draw mean max')
        TI = res['ti']
        for ds in ('loveda', 'potsdam', 'vaihingen'):
            t = TAG[ds]
            put('rvTIseeds' + t, cid(TI[ds]['avg']), 'TI gain over own zero-shot, mean of 3 support draws (T1)')
            put('rvTIseedsFS' + t, cid(TI[ds]['d1']), 'fused gain - TI gain, 3 support draws (T2)')
            put('rvTIten' + t, cid(TI[ds]['k10_minus_k5']), 'TI 10 - 5 support tiles, support seed 0 (T3)')
            put('rvTItenFS' + t, cid(TI[ds]['d1_k10']), 'fused gain - TI gain, 10 support tiles, 3 support draws (T4)')
            put('rvTIfiveFS' + t, sg(TI[ds]['d1_k5_rec']), 'recorded fused gain - TI gain, 5 support tiles (T5 reference)')
        if HAS('label_curve/t10_ten_log.txt'):
            runs = sorted(set(re.findall(r'(\w+_k10): trained in (\d+) s, peak ([\d.]+) GB',
                                         open(os.path.join(ROOT, 'results/label_curve/t10_ten_log.txt'), errors='replace').read())))
            if runs:
                put('rvTItenMinLo', f"{min(int(a) for _, a, _ in runs) / 60:.0f}", 't10 ten-tile training minutes, min')
                put('rvTItenMinHi', f"{max(int(a) for _, a, _ in runs) / 60:.0f}", 't10 ten-tile training minutes, max')
                put('rvTItenGB', f"{max(float(b) for _, _, b in runs):.1f}", 't10 ten-tile peak GB')
        if HAS('label_curve/t10_diag.json'):
            gt = R('label_curve/t10_diag.json').get('gate') or {}
            if gt.get('passed') is not None:
                put('rvGoffNu', f"{gt['nu']:.2f}", "T10 gate G-off': rerun noise nu (largest |rerun - record|)")
                put('rvGoffPass', str(sum(gt['ok'].values())), "T10 gate G-off': datasets within max(0.5, nu)")
            cc = R('label_curve/t10_diag.json').get('chunk_cause') or {}
            if cc.get('rows'):
                rw = cc['rows']
                put('rvChunkBf', f"{100 * max(r_['bf16_chunked'] for r_ in rw):.0f}", 'G-chunk: bf16 chunked vs one batch, max rel. (%)')
                put('rvChunkFp', f"{max(r_['fp32_chunked'] for r_ in rw):.1e}".replace('e-0', 'e-'), 'G-chunk: true fp32 chunked vs one batch, max rel.')
                put('rvChunkTrueLo', f"{100 * min(r_['bf16_one_vs_true'] for r_ in rw):.1f}", 'their bf16 step vs true fp32, min (%)')
                put('rvChunkTrueHi', f"{100 * max(r_['bf16_one_vs_true'] for r_ in rw):.0f}", 'their bf16 step vs true fp32, max (%)')
                put('rvChunkClasses', str(len(rw)), 'G-chunk classes checked')
    # ---- CPR-SAM3 (audit wave 2, arm E and K-pairs; results/audit_wave2)
    if HAS('audit_wave2/equal.json'):
        E = R('audit_wave2/equal.json')
        for ds in ('vaihingen', 'potsdam', 'loveda'):
            e, t = E[ds], TAG[ds]
            cp = R(f'audit_wave2/{ds}_cpr.json')['pairs']
            put('rvCPRpa' + t, cid(e['pairs']['CPR-P_A']), 'CPR-pub - P_A, Stage B tiles')
            put('rvCPRpc' + t, f"{sg(cp['pub_C']['d'])} [{sg(cp['pub_C']['ci'][0])}, {sg(cp['pub_C']['ci'][1])}]",
                'CPR-pub - tuned SegEarth-OV3 (equal calibration, audit tiles)')
            put('rvCPRcc' + t, f"{sg(cp['cal_C']['d'])} [{sg(cp['cal_C']['ci'][0])}, {sg(cp['cal_C']['ci'][1])}]",
                'CPR-cal (family chosen on 200 tiles) - tuned SegEarth-OV3 (same 200 tiles), audit tiles')
            put('rvCPRfsV' + t, cid(e['pairs']['FS5-CPR']), 'FS(5) - CPR-pub')
            put('rvCPRfsXXV' + t, cid(e['pairs']['FS25-CPR']), 'FS(25) - CPR-pub')
            put('rvCPRprice' + t, str(e['price']) if e['price'] is not None else '> 200', 'price of CPR-SAM3 in labelled tiles')
        put('rvCPRsurv', str(sum(R(f'audit_wave2/{ds}_cpr.json')['pairs']['cal_C']['survives'] for ds in ('vaihingen', 'potsdam', 'loveda'))),
            'CPR leads surviving equal calibration (cal - C)')
        rows = []
        for ds in ('vaihingen', 'potsdam', 'loveda'):
            e, cp = E[ds], R(f'audit_wave2/{ds}_cpr.json')['pairs']
            rows.append(f"{NAME[ds]} & {e['land']['P_A']:.2f} & {e['land']['CPR']:.2f} & {cid(e['pairs']['CPR-P_A'])} & "
                        f"{cid(e['pairs']['FS5-CPR'])} & {cid(e['pairs']['FS25-CPR'])} & {e['price']} \\\\")
        put('rvCPRRows', '\n'.join(rows), 'audit_wave2 equal.json arm E')
    # ---- fine-tuned SAM 3 at equal labels (results/sam3ft/sam3ft.json; prereg/predict_sam3_finetune.md)
    if HAS('sam3ft/sam3ft.json'):
        F = R('sam3ft/sam3ft.json')
        Pf = {p['id']: p for p in F['predictions']}
        for k, w in (('F1', 'One'), ('F2', 'Two'), ('F3', 'Three'), ('F4', 'Four'), ('F5', 'Five'), ('F6', 'Six'),
                     ('F7', 'Seven'), ('F8', 'Eight'), ('F9', 'Nine')):
            o = Pf[k]['ok']
            put('rvPredF' + w, r'\(\checkmark\)' if o is True else (r'\(\times\)' if o is False else 'pending'),
                f'sam3ft prediction {k}')
        tri = lambda x: dict(est=x[0], lo=x[1], hi=x[2])  # noqa: E731
        for n in (5, 25, 50, 100, 200):
            have = [ds for ds in DS if str(n) in F['per'].get(ds, {}).get('curve', {})]
            if len(have) < len(DS):
                continue
            nt = NT[n]
            for key, mac in (('FS_FT', 'FSFT'), ('FT_PC', 'FTPC'), ('FT_LB', 'FTLB'), ('FT_SS', 'FTSS'), ('FT_PA', 'FTPA'),
                             ('full_FS_FT', 'FSFTfull')):
                vals = {ds: F['per'][ds]['curve'][str(n)][key] for ds in DS}
                if any(v is None for v in vals.values()):
                    continue
                for ds in DS:
                    put(f'rvFt{mac}{nt}{TAG[ds]}', cid(tri(vals[ds])), f'sam3ft {key} n = {n}')
                put(f'rvFt{mac}pos{nt}', str(sum(v[1] > 0 for v in vals.values())), f'sam3ft {key} n = {n}: intervals > 0')
                put(f'rvFt{mac}neg{nt}', str(sum(v[2] < 0 for v in vals.values())), f'sam3ft {key} n = {n}: intervals < 0')
            for ds in DS:
                la = F['per'][ds]['curve'][str(n)]['land']
                put(f'rvFtLand{nt}{TAG[ds]}', f"{la['FT']:.2f}", f'sam3ft FT land-cover n = {n}')
                put(f'rvFsLand{nt}{TAG[ds]}', f"{la['FS']:.2f}", f'FS land-cover n = {n}')
        c25 = [F['per'][ds]['curve'].get('25', {}).get('cost') for ds in DS]
        if all(c25):
            put('rvFtParams', f"{c25[0]['n_trained'] / 1e6:.1f}", 'sam3ft trained parameters (millions)')
            put('rvFtStepLo', f"{min(c['s_per_step'] for c in c25):.1f}", 'sam3ft s per training step, min over datasets')
            put('rvFtStepHi', f"{max(c['s_per_step'] for c in c25):.1f}", 'sam3ft s per training step, max')
            put('rvFtGB', f"{max(c['peak_mb'] for c in c25) / 1024:.1f}", 'sam3ft peak GPU memory (GB)')
        if all('E25' in F['per'].get(ds, {}) for ds in DS):
            for ds in DS:
                e = F['per'][ds]['E25']
                put('rvFtEvsFT' + TAG[ds], cid(tri(e['FTE_FT'])), 'FTE - FT, 25 tiles')
                put('rvFtFSvsE' + TAG[ds], cid(tri(e['FS_FTE'])), 'FS - FTE, 25 tiles')
            put('rvFtEParams', f"{F['per']['loveda']['E25']['cost']['n_trained'] / 1e6:.1f}", 'FTE trained parameters (M)')
            put('rvFtEGB', f"{max(F['per'][ds]['E25']['cost']['peak_mb'] for ds in DS) / 1024:.1f}", 'FTE peak GB')
        if all('U' in F['per'].get(ds, {}) for ds in DS):
            for ds in DS:
                u = F['per'][ds]['U']
                put('rvFtUun' + TAG[ds], cid(tri(u['FTU_PU_unseen'])), 'FT_U - P_U, unseen classes')
                put('rvFtUseen' + TAG[ds], cid(tri(u['FTU_PU_seen'])), 'FT_U - P_U, seen classes')
                put('rvFtLUun' + TAG[ds], cid(tri(u['LU_PU_unseen'])), 'L_U - P_U, unseen classes (Stage B)')
                put('rvFtUvsL' + TAG[ds], cid(tri(u['FTU_LU_unseen'])), 'FT_U - L_U, unseen classes')
        if all('H' in F['per'].get(ds, {}) for ds in DS):
            for ds in DS:
                put('rvFtHgap' + TAG[ds], sg(F['per'][ds]['H']['FS_best']), 'FS - best hindsight fine-tune, draw 0, 25')
    # ---- amendment A1: fine-tuned SAM 3 fused with the student, n = 25 (results/sam3ft/sam3ft_fuse.json, diag_fuse.json)
    if HAS('sam3ft/sam3ft_fuse.json') and HAS('sam3ft/diag_fuse.json'):
        U, G = R('sam3ft/sam3ft_fuse.json'), R('sam3ft/diag_fuse.json')
        tri = lambda x: dict(est=x[0], lo=x[1], hi=x[2])  # noqa: E731
        for p, w in zip(U['predictions'], ('One', 'Two', 'Three')):
            put('rvPredAone' + w, r'\(\checkmark\)' if p['ok'] is True else (r'\(\times\)' if p['ok'] is False else 'pending'),
                f"sam3ft_fuse prediction {p['id']}")
        if all(ds in U['per'] and ds in G for ds in DS):
            for key, mac in (('FTS_FT', 'FTSFT'), ('FTS_FS', 'FTSFS'), ('FT_FTh', 'FTFTh'), ('FTS_SS', 'FTSSS'),
                             ('full_FTS_FT', 'FTSFTfull'), ('full_FTS_FS', 'FTSFSfull')):
                vals = {ds: U['per'][ds][key] for ds in DS}
                for ds in DS:
                    put(f'rvFu{mac}{TAG[ds]}', cid(tri(vals[ds])), f'sam3ft_fuse {key}, 25 tiles')
                put(f'rvFu{mac}pos', str(sum(v[1] > 0 for v in vals.values())), f'sam3ft_fuse {key}: intervals > 0')
                put(f'rvFu{mac}neg', str(sum(v[2] < 0 for v in vals.values())), f'sam3ft_fuse {key}: intervals < 0')
            for key, mac in (('FTS_FTh', 'Net'), ('FTh_FT', 'Halves')):
                vals = {ds: G[ds]['land'][key] for ds in DS}
                for ds in DS:
                    put(f'rvFu{mac}{TAG[ds]}', cid(tri(vals[ds])), f'diag_fuse {key} (descriptive), 25 tiles')
                put(f'rvFu{mac}pos', str(sum(v[1] > 0 for v in vals.values())), f'diag_fuse {key}: intervals > 0')
            for ds in DS:
                put('rvFuLand' + TAG[ds], f"{U['per'][ds]['land']['FTS']:.2f}", 'FTS land-cover, 25 tiles')
                put('rvFuAzero' + TAG[ds], str(sum(a_ == 0 for a_ in U['per'][ds]['alphas'])), 'draws where the FTS fit chose alpha 0')
            gap = max(abs(r_[0] - r_[1]) for ds in DS for r_ in U['per'][ds]['rep'])
            put('rvFuRepGap', f'{gap:.2f}', "largest |FSr at Stage C's alpha - Stage C| over 15 draws (G-rep')")
            pc = G['potsdam']['per_class_FTS_FT']
            bg = [i for i in range(len(pc)) if i not in G['potsdam']['real']]
            if len(bg) != 1:
                raise SystemExit('Potsdam: expected one catch-all class, got %s' % bg)
            put('rvFuPotsClutter', sg(pc[bg[0]]), 'Potsdam clutter (catch-all) IoU, FTS - FT')
    return M


def write(M, path):
    out = ['% GENERATED by scripts/make_revision_macros.py. Do not edit; rerun the script.', '']
    for k, (v, src) in M.items():
        if '\n' in v:
            out.append(f'% {src}\n\\newcommand{{\\{k}}}{{%\n{v}}}')
        else:
            out.append(f'\\newcommand{{\\{k}}}{{{v}}}  % {src}')
    open(path, 'w').write('\n'.join(out) + '\n')


def check(M):
    want = {'rvLeakCleanXXV': r'+5.22 [+4.11, +6.36]', 'rvLeakAllXXV': '+5.53 [+4.41, +6.60]',
            'rvMatchedLove': '+6.40 [+5.15, +7.52]', 'rvMatchedUav': '+2.08 [+1.23, +2.59]', 'rvHierLove': '[+0.28, +9.78]',
            'rvTIpairedVaih': '+1.41 [+0.69, +2.19]', 'rvSignPos': '15', 'rvCovFSLove': '79.4', 'rvCovPCLove': '76.6',
            'rvUkeepUav': r'\(-\)9.39 [\(-\)11.15, \(-\)7.07]', 'rvLoveTouch': '36', 'rvPotsCalScenes': '2', 'rvPotsScenes': '14',
            'rvAbstainLove': '+7.62', 'rvClassesXXVDlr': '13.7',
            'rvKfcLove': '+10.43 [+9.65, +11.21]', 'rvKfcDlr': '+4.46 [+3.79, +5.15]',
            'rvKskLove': r'\(-\)1.19 [\(-\)2.16, \(-\)0.15]', 'rvKssDlr': r'\(-\)8.09 [\(-\)9.57, \(-\)6.59]',
            'rvKsamUav': '+2.03 [+1.18, +2.55]', 'rvKpassOne': '5',
            'rvRegFTXXV': r'\(-\)1.80 [\(-\)2.72, \(-\)0.85]', 'rvRegFusedXXV': r'\(-\)3.41 [\(-\)4.53, \(-\)2.30]',
            'rvRegSameFTXXV': r'\(-\)1.01',
            'rvVKeepUnLove': '+1.67 [+0.94, +2.44]', 'rvVKeepUnUav': r'\(-\)8.21 [\(-\)9.84, \(-\)6.07]',
            'rvVsKeepPartUav': r'\(-\)35.72 [\(-\)41.50, \(-\)30.02]', 'rvVsGatePartLove': '+13.02 [+9.28, +16.80]',
            'rvVsGateUnLove': r'\(-\)1.19 [\(-\)1.93, \(-\)0.54]', 'rvVGateLandUav': r'\(-\)0.15 [\(-\)0.40, +0.13]',
            'rvPredVOne': r'\(\checkmark\)', 'rvPredVFour': r'\(\times\)',
            'rvLFTLLove': '+6.93 [+5.86, +8.07]', 'rvLFTposXV': '4', 'rvFDCCDlr': '+2.40 [+1.68, +3.16]',
            'rvTenDrawLove': '+4.41 [+2.44, +6.39]', 'rvTenPos': '48', 'rvTenN': '50', 'rvPredLFour': r'\(\times\)',
            'rvTItenFSLove': '+4.66 [+3.66, +5.65]', 'rvTItenVaih': '+0.62 [+0.17, +1.12]', 'rvTIfiveFSPots': '+2.32',
            'rvCPRfsXXVPots': '+8.04 [+6.94, +9.13]', 'rvCPRpriceLove': '25', 'rvAlphaLo': '49.6', 'rvAlphaHi': '52.9',
            'rvTItenMinLo': '41', 'rvTItenGB': '12.8', 'rvChunkBf': '12'}
    bad = [(k, M[k][0], v) for k, v in want.items() if M[k][0] != v]
    for b in bad:
        print('MISMATCH', b)
    print('REVISION-MACROS SELFTEST', 'PASS' if not bad else 'FAIL', f'({len(want)} cells, {len(M)} macros)')
    return not bad


if __name__ == '__main__':
    M = build()
    ok = check(M)
    if '--check' in sys.argv:
        sys.exit(0 if ok else 1)
    if not ok:
        sys.exit(1)
    p = os.path.join(ROOT, 'paper_equal', 'numbers_revision.tex')
    write(M, p)
    print('wrote', p)
