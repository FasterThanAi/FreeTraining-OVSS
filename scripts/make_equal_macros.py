#!/usr/bin/env python3
"""Write paper_equal/numbers_equal.tex from the result records. No number in the paper is typed by hand.

  python scripts/make_equal_macros.py            # writes paper_equal/numbers_equal.tex
  python scripts/make_equal_macros.py --check    # self-test: recomputes and compares with the scorecards' known cells

Sources (all under results/):
  promptb/stageb.json  promptc/stagec.json  heo/heo.json  zero_label/zero_label.json  combiner/combiner.json
  conflict/conflict.json  specialist_panel/specialist_panel.json  specialist_tree/specialist_tree.json
  joint_fill/ceiling.json  joint_query/joint_query.json  tile_select/tile_select.json
  pointbudget/pointbudget.json  rskt/rskt_price.json
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, 'results', p)))
DS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NAME = dict(loveda='LoveDA', potsdam='Potsdam', vaihingen='Vaihingen', uavid='UAVid', dlrsd='DLRSD')
TAG = dict(loveda='Love', potsdam='Pots', vaihingen='Vaih', uavid='Uav', dlrsd='Dlr')
NT = {'5': 'V', '25': 'XXV', '50': 'L', '100': 'C', '200': 'CC'}


def sg(x, d=2):
    """signed number, text mode, true minus sign"""
    s = f'{abs(x):.{d}f}'
    return ('+' if x >= 0 else r'\(-\)') + s


def ci(v, d=2):
    return f'{sg(v[0], d)} [{sg(v[1], d)}, {sg(v[2], d)}]'


def above(v):
    return v[1] > 0


def build():
    B = R('promptb/stageb.json')['per']
    C = R('promptc/stagec.json')['per']
    H = R('heo/heo.json')['results']
    Z = R('zero_label/zero_label.json')
    X = R('combiner/combiner.json')['results']
    CF = R('conflict/conflict.json')['results']
    SP = R('specialist_panel/specialist_panel.json')['results']
    ST = R('specialist_tree/specialist_tree.json')['results']
    JF = R('joint_fill/ceiling.json')['results']
    JQ = R('joint_query/joint_query.json')['results']
    TS = R('tile_select/tile_select.json')['results']
    PB = R('pointbudget/pointbudget.json')
    RK = R('rskt/rskt_price.json')

    M = {}   # macro name -> (value, source comment)

    def put(name, val, src):
        assert name.isalpha(), name
        assert name not in M, name
        M[name] = (val, src)

    # ---------------- the ladder (Stage B, C, D) ----------------
    def heo_gain(ds, n, arm='H_A'):
        cells = H[ds]['cells']
        g = [cells[d][f'{arm}{n}']['land'] - cells[d]['Z_A']['land'] for d in sorted(cells)]
        return sum(g) / len(g)

    lad = {}
    for ds in DS:
        for n in ['5', '25', '200']:
            L = C[ds][n]['land']
            row = dict(base=L['P_A'], tuned=L['P_C'] - L['P_A'], words=L['L_B'] - L['P_A'],
                       student=L['SS'] - L['P_A'], fused=L['FS'] - L['P_A'], ti=None,
                       fs=L['FS'], ss=L['SS'], pc=L['P_C'], lb=L['L_B'])
            if ds in H and n in ('5', '25'):
                row['ti'] = heo_gain(ds, n)
            lad[ds, n] = row
            t = NT[n] + TAG[ds]
            put('eqBase' + t, f"{L['P_A']:.2f}", 'promptc/stagec.json land P_A')
            put('eqTuned' + t, sg(row['tuned']), 'stagec P_C - P_A')
            put('eqWords' + t, sg(row['words']), 'stagec L_B - P_A')
            put('eqStud' + t, sg(row['student']), 'stagec SS - P_A')
            put('eqFused' + t, sg(row['fused']), 'stagec FS - P_A')
            put('eqFusedAbs' + t, f"{L['FS']:.2f}", 'stagec FS')
            put('eqStudAbs' + t, f"{L['SS']:.2f}", 'stagec SS')
            put('eqTunedAbs' + t, f"{L['P_C']:.2f}", 'stagec P_C')
            put('eqFSPC' + t, sg(C[ds][n]['FS_PC'][0]), 'stagec FS_PC mean')
            put('eqFSPCci' + t, ci(C[ds][n]['FS_PC']), 'stagec FS_PC mean [95% scene]')
            put('eqLBSS' + t, sg(C[ds][n]['LB_SS'][0]), 'stagec LB_SS')
            put('eqLFSFS' + t, sg(C[ds][n]['LFS_FS'][0]), 'stagec LFS_FS')
            if row['ti'] is not None:
                put('eqTI' + t, sg(row['ti']), 'heo.json mean over draws of H_A - Z_A (land)')

    rows = []
    for ds in DS:
        for i, n in enumerate(['5', '25', '200']):
            r = lad[ds, n]
            vals = dict(tuned=r['tuned'], words=r['words'], ti=r['ti'], student=r['student'], fused=r['fused'])
            best = max(v for v in vals.values() if v is not None)
            cell = lambda k: ('---' if vals[k] is None else
                              (r'\textbf{' + sg(vals[k]) + '}' if vals[k] == best else sg(vals[k])))
            lead = (r'\multirow{3}{*}{' + NAME[ds] + '}') if i == 0 else ''
            rows.append(f"{lead} & {n} & {r['base']:.2f} & {cell('tuned')} & {cell('words')} & {cell('ti')} & "
                        f"{cell('student')} & {cell('fused')} \\\\")
        if ds != DS[-1]:
            rows.append(r'\midrule')
    put('eqLadderRows', '\n'.join(rows), 'stagec.json land; heo.json')

    rows = []
    for ds in DS:
        c = [ci(C[ds][n]['FS_PC']) for n in ['5', '25', '200']]
        c = [(r'\textbf{' + s + '}') if above(C[ds][n]['FS_PC']) else s for s, n in zip(c, ['5', '25', '200'])]
        rows.append(f"{NAME[ds]} & {c[0]} & {c[1]} & {c[2]} \\\\")
    put('eqFusedRows', '\n'.join(rows), 'stagec.json FS_PC')
    for n in ['5', '25', '200']:
        k = sum(above(C[ds][n]['FS_PC']) for ds in DS)
        put('eqFusedWins' + NT[n], str(k), 'datasets with FS - P_C interval above 0')
        lo = min(C[ds][n]['FS_PC'][0] for ds in DS); hi = max(C[ds][n]['FS_PC'][0] for ds in DS)
        put('eqFSPClo' + NT[n], sg(lo), 'min over datasets'); put('eqFSPChi' + NT[n], sg(hi), 'max over datasets')
        fg = [lad[ds, n]['fused'] for ds in DS]
        put('eqFusedLo' + NT[n], sg(min(fg)), 'min fused gain over datasets'); put('eqFusedHi' + NT[n], sg(max(fg)), 'max fused gain over datasets')
        k = sum(lad[ds, n]['tuned'] < 0 for ds in DS)
        put('eqTunedNeg' + NT[n], str(k), 'datasets where P_C < P_A')
        k = sum(lad[ds, n]['student'] > lad[ds, n]['fused'] for ds in DS)
        put('eqStudBeatsFused' + NT[n], str(k), 'datasets where SS > FS')

    # how far each use falls below the best of the four uses measured on all five datasets (descriptive)
    arms4 = ['tuned', 'words', 'student', 'fused']; nm = dict(tuned='Tuned', words='Words', student='Stud', fused='Fused')
    for n in ['5', '25', '200']:
        for a in arms4:
            short = [max(lad[ds, n][x] for x in arms4) - lad[ds, n][a] for ds in DS]
            put('eqRegret' + nm[a] + NT[n], f"{max(short):.2f}", 'largest shortfall below the best of four uses, over datasets')
            put('eqBestCount' + nm[a] + NT[n], str(sum(x < 1e-9 for x in short)), 'datasets where this use is the best of four')
            put('eqBelowBase' + nm[a] + NT[n], str(sum(lad[ds, n][a] < 0 for ds in DS)), 'datasets where this use is below no labels')
        allv = [lad[ds, n][a] for ds in DS for a in arms4]
    rows = []
    for a, label in [('tuned', 'thresholds and scales'), ('words', 'learned class words'), ('student', 'small network alone'), ('fused', 'small network fused with SAM~3')]:
        cells = []
        for n in ['5', '25', '200']:
            short = [max(lad[ds, n][x] for x in arms4) - lad[ds, n][a] for ds in DS]
            below = sum(lad[ds, n][a] < 0 for ds in DS)
            cells += [f"{max(short):.2f}", str(below)]
        rows.append(f"{label} & " + ' & '.join(cells) + r' \\')
    put('eqRegretRows', '\n'.join(rows), 'stagec.json land (descriptive)')

    # mIoU over all classes for the recorded arms (fusion_ext.py fullmiou)
    FM = R('promptc/full_miou.json')
    rows = []
    for ds in DS:
        cells = []
        for n in ['25', '200']:
            c = FM[ds][n]
            g = {k: c[k]['full'] - c['P_A']['full'] for k in ('P_C', 'L_B', 'SS', 'FS')}
            best = max(g.values())
            cells += [(r'\textbf{' + sg(v) + '}') if v == best else sg(v) for v in g.values()]
            put('eqFullFSPC' + NT[n] + TAG[ds], sg(c['FS']['full'] - c['P_C']['full']), 'full_miou.json FS - P_C, all classes')
        rows.append(f"{NAME[ds]} & {FM[ds]['25']['P_A']['full']:.2f} & " + ' & '.join(cells) + r' \\')
    put('eqFullRows', '\n'.join(rows), 'promptc/full_miou.json (all-class mIoU, gain over no labels)')
    for n in ['25', '200']:
        d = [FM[ds][n]['FS']['full'] - FM[ds][n]['P_C']['full'] for ds in DS]
        put('eqFullFSPClo' + NT[n], sg(min(d)), 'min over datasets'); put('eqFullFSPChi' + NT[n], sg(max(d)), 'max over datasets')
        put('eqFullFusedWins' + NT[n], str(sum(x > 0 for x in d)), 'datasets with FS > P_C in all-class mIoU')

    # curves for the label-curve figure (gain over P_A); tuned and words have five budgets from Stage B
    for ds in DS:
        base = C[ds]['25']['land']['P_A']
        cur = B[ds]['curve']
        if not os.path.isfile(os.path.join(ROOT, 'results', 'label_curve', 'label_curve.json')):
            put('eqCurveTuned' + TAG[ds], ' '.join(f"({n},{cur[n]['PC'] - base:.3f})" for n in ['5', '25', '50', '100', '200']),
                'stageb curve PC - stagec P_A')
        put('eqCurveWords' + TAG[ds], ' '.join(f"({n},{cur[n]['LB'] - base:.3f})" for n in ['5', '25', '50', '100', '200']),
            'stageb curve LB - stagec P_A')
        # 5, 25, 200 from Stage C (the tables); 10, 15, 50, 100 from the revision run G1 (label_curve.json), when present
        G1 = R('label_curve/label_curve.json')['results'][ds]['cells'] if os.path.isfile(
            os.path.join(ROOT, 'results', 'label_curve', 'label_curve.json')) else {}
        mid = ['10', '15', '50', '100'] if G1 else []
        order = lambda pts: ' '.join(f'({n},{v:.3f})' for n, v in sorted(pts, key=lambda x: int(x[0])))  # noqa: E731
        put('eqCurveStud' + TAG[ds], order([(n, lad[ds, n]['student']) for n in ['5', '25', '200']]
                                           + [(n, G1['network alone|' + n]['est']) for n in mid]),
            'stagec at 5/25/200; label_curve G1 at 10/15/50/100')
        put('eqCurveFused' + TAG[ds], order([(n, lad[ds, n]['fused']) for n in ['5', '25', '200']]
                                            + [(n, G1['fused|' + n]['est']) for n in mid]),
            'stagec at 5/25/200; label_curve G1 at 10/15/50/100')
        if G1:
            put('eqCurveTuned' + TAG[ds], order([(n, cur[n]['PC'] - base) for n in ['5', '25', '50', '100', '200']]
                                                + [(n, G1['tuned|' + n]['est']) for n in ['10', '15']]),
                'stageb curve PC - stagec P_A; label_curve G1 tuned at 10/15')
        if ds in H:
            put('eqCurveTI' + TAG[ds], ' '.join(f"({n},{lad[ds, n]['ti']:.3f})" for n in ['5', '25']), 'heo.json')
        # stage B checks used in prose
        put('eqLBPCxxv' + TAG[ds], ci(cur['25']['LB_PC']), 'stageb LB_PC at 25')
        put('eqPBPAv' + TAG[ds], sg(cur['5']['PB_PA'][0]), 'stageb thresholds-only gain at 5')
        u = B[ds]['unseen']
        put('eqUnseen' + TAG[ds], sg(u['unseen'][0]), 'stageb unseen classes L - P')

    # Stage D predictions, as generated
    HP = {p['id']: p for p in R('heo/heo.json')['predictions']}
    fix = lambda s: s.replace('-', r'\(-\)')
    for ds in H:
        put('eqDtwo' + TAG[ds], fix(HP['D2']['cells'][ds]), 'heo.json D2 cell')
        put('eqDone' + TAG[ds], fix(HP['D1']['cells'][ds]), 'heo.json D1 cell')
        put('eqDsix' + TAG[ds], fix(HP['D6']['cells'][ds]), 'heo.json D6 cell')
        put('eqDfive' + TAG[ds], fix(HP['D5']['cells'][ds]), 'heo.json D5 cell')
    put('eqDthreeLove', fix(HP['D3']['cells']['loveda']), 'heo.json D3 cell')
    hc = [c for ds in H for c in H[ds]['cost']]
    put('eqTImin', f"{min(c['train_seconds'] for c in hc) / 60:.0f}", 'heo cost'); put('eqTImax', f"{max(c['train_seconds'] for c in hc) / 60:.0f}", 'heo cost')
    put('eqTIgbLo', f"{min(c['peak_gb'] for c in hc):.1f}", 'heo cost'); put('eqTIgbHi', f"{max(c['peak_gb'] for c in hc):.1f}", 'heo cost')
    put('eqTIstLo', f"{min(c['s_per_tile'] for c in hc):.2f}", 'heo cost'); put('eqTIstHi', f"{max(c['s_per_tile'] for c in hc):.2f}", 'heo cost')
    zg = max(abs(g['Z_A'] - g['rec_A']) for ds in H for g in H[ds]['gates'])
    put('eqTIgate', f"{zg:.2f}", 'heo gates: max |their zero-shot scorer - record|')
    tree = H['potsdam']['classes'].index('tree')
    cells = H['potsdam']['cells']
    put('eqTItreeFrom', f"{sum(cells[d]['Z_A']['per_class'][tree] for d in cells) / len(cells):.1f}", 'heo per_class')
    put('eqTItreeTo', f"{sum(cells[d]['H_A25']['per_class'][tree] for d in cells) / len(cells):.1f}", 'heo per_class')

    # cost of the ladder
    rows = []
    stud_min = [C[ds][n]['cost']['student_s'] / 60 for ds in DS for n in C[ds]]
    stud_gb = [C[ds][n]['cost']['student_mb'] / 1024 for ds in DS for n in C[ds]]
    ex = [C[ds][n]['cost']['exact'] for ds in DS for n in C[ds]]
    pstep = [B[ds]['cost']['s_per_step'] for ds in DS]; pgb = [B[ds]['cost']['peak_mb'] / 1024 for ds in DS]
    zs = [Z['meta'][ds]['s_per_tile_students'] for ds in DS]
    put('eqStudMinLo', f"{min(stud_min):.0f}", 'stagec cost'); put('eqStudMinHi', f"{max(stud_min):.0f}", 'stagec cost')
    put('eqStudGb', f"{max(stud_gb):.1f}", 'stagec cost'); put('eqSamStLo', f"{min(ex):.2f}", 'stagec exact s/tile'); put('eqSamStHi', f"{max(ex):.2f}", 'stagec')
    put('eqWordsStepLo', f"{min(pstep):.2f}", 'stageb'); put('eqWordsStepHi', f"{max(pstep):.2f}", 'stageb')
    put('eqWordsGbLo', f"{min(pgb):.1f}", 'stageb'); put('eqWordsGbHi', f"{max(pgb):.1f}", 'stageb')
    put('eqStudStLo', f"{min(zs):.2f}", 'zero_label meta s/tile per student'); put('eqStudStHi', f"{max(zs):.2f}", 'zero_label meta')

    # ---------------- without target labels ----------------
    zr = Z['results']
    tree_rule = {ds: CF[ds]['rules']['RR2']['land'] for ds in DS}      # add, never remove (resampled specialist)
    over_rule = {ds: CF[ds]['rules']['RR0']['land'] for ds in DS}
    def row(label, f, bold=True):
        cells = []
        for ds in DS:
            v = f(ds)
            if v is None: cells.append('---'); continue
            s = ci(v) if isinstance(v, (list, tuple)) else sg(v)
            cells.append(s)
        return f"{label} & " + ' & '.join(cells) + r' \\'
    short = lambda v: [v[0], v[1], v[2]]
    # the largest single gain of any label-free route (review, 17 Dec: 'at most +1.02' was self-training only)
    put('eqTreeAddPots', ci(short(tree_rule['potsdam'])), 'tree specialist add-only, Potsdam (conflict F)')
    put('eqTreeAddUav', ci(short(tree_rule['uavid'])), 'tree specialist add-only, UAVid')
    rows = [
        row('self-training (teacher \\(\\to\\) student, fused)', lambda ds: short(zr[ds]['Z'])),
        row('tree specialist, may add only', lambda ds: short(tree_rule[ds])),
        row('specialist panel, may add only', lambda ds: short(SP[ds]['arms']['NEW_P']['land'])),
        row('joint query fills the gaps', lambda ds: (JQ[ds]['land']['fill_comma'] - JQ[ds]['land']['A']) if ds in JQ else None),
        row('combiner trained on four other datasets', lambda ds: short(X[ds]['X'])),
        r'\midrule',
        row('\\emph{25 target tiles}: fused', lambda ds: lad[ds, '25']['fused']),
        row('\\emph{200 target tiles}: tuned', lambda ds: lad[ds, '200']['tuned']),
        row('\\emph{200 target tiles}: fused', lambda ds: lad[ds, '200']['fused']),
    ]
    put('eqZeroRows', '\n'.join(rows), 'zero_label, conflict (RR2), specialist_panel (NEW_P), joint_query, combiner, stagec')
    for ds in DS:
        t = TAG[ds]
        put('eqZ' + t, ci(zr[ds]['Z']), 'zero_label Z'); put('eqZm' + t, sg(zr[ds]['Z'][0]), 'zero_label Z mean')
        put('eqZvsC' + t, sg(zr[ds]['Z_vs_C'][0]), 'zero_label Z - C')
        put('eqPLacc' + t, f"{100 * Z['meta'][ds]['pl']['accuracy']:.0f}", 'zero_label pseudo-label accuracy %')
        put('eqAdd' + t, ci(tree_rule[ds]), 'conflict RR2'); put('eqAddm' + t, sg(tree_rule[ds][0]), 'conflict RR2 mean')
        put('eqOver' + t, sg(over_rule[ds][0]), 'conflict RR0 mean')
        put('eqPanel' + t, sg(SP[ds]['arms']['NEW_P']['land'][0]), 'panel NEW_P'); put('eqRoute' + t, sg(SP[ds]['arms']['NEW_O']['land'][0]), 'panel NEW_O')
        put('eqCombX' + t, ci(X[ds]['X']), 'combiner X'); put('eqCombXm' + t, sg(X[ds]['X'][0]), 'combiner X mean')
        put('eqCombW' + t, sg(X[ds]['W'][0]), 'combiner W'); put('eqCombN' + t, sg(X[ds]['N'][0]), 'combiner N')
        put('eqCombXN' + t, sg(X[ds]['X_vs_N'][0]), 'combiner X - N'); put('eqCombXW' + t, sg(X[ds]['X_vs_W'][0]), 'combiner X - W')
        put('eqCombBest' + t, sg(X[ds]['best_gain']), 'combiner hindsight-best threshold gain')
        put('eqCombWC' + t, sg(X[ds]['W_vs_C'][0]), 'combiner W - C')
        put('eqGapShare' + t, f"{100 * JF[ds]['gap_share']:.1f}", 'joint_fill gap share %')
        put('eqGapRight' + t, f"{100 * JF[ds]['gap_right']:.0f}", 'joint_fill gap right %')
        put('eqOracleFill' + t, sg(JF[ds]['F_orc'][0] - JF[ds]['A'][0]), 'joint_fill F_orc - A')
        put('eqFillAll' + t, sg(JF[ds]['F_all'][0] - JF[ds]['A'][0]), 'joint_fill F_all - A')
        put('eqCA' + t, sg(lad[ds, '200']['tuned']), 'stagec P_C - P_A at 200')
        put('eqZfull' + t, sg(zr[ds]['Z_full'][0]), 'zero_label Z full mIoU'); put('eqCombXfull' + t, sg(X[ds]['X_full'][0]), 'combiner X full mIoU')
        put('eqCombWfull' + t, sg(X[ds]['W_full'][0]), 'combiner W full mIoU')
        put('eqNtiles' + t, str(zr[ds]['n_tiles']), 'evaluation tiles (draw 0, all)'); put('eqNscenes' + t, str(zr[ds]['n_scenes']), 'scenes')
    rows = []
    for ds in DS:
        rows.append(f"{NAME[ds]} & {sg(X[ds]['W'][0])} & {ci(X[ds]['X'])} & {sg(X[ds]['N'][0])} & {sg(X[ds]['best_gain'])} & {sg(X[ds]['C_land'] - X[ds]['A_land'])} \\\\")
    put('eqCombRows', '\n'.join(rows), 'combiner.json')
    put('eqCombLose', str(sum(X[ds]['X'][0] < 0 for ds in DS)), 'datasets where X < A')
    put('eqCombNoImg', str(sum(X[ds]['X_vs_N'][2] < 0 for ds in DS)), 'datasets where X - N interval below 0')
    put('eqZwins', str(sum(above(zr[ds]['Z']) for ds in DS)), 'zero-label interval above 0')
    put('eqPanelLose', str(sum(SP[ds]['arms']['NEW_P']['land'][2] < 0 for ds in DS)), 'panel interval below 0')
    for ds in JQ:
        t = TAG[ds]; tot = JQ[ds]['tot']
        put('eqJQfill' + t, sg(JQ[ds]['land']['fill_comma'] - JQ[ds]['land']['A']), 'joint_query fill - A')
        put('eqJQfire' + t, f"{100 * tot['fire_comma'] / tot['n']:.1f}", 'joint_query fire share %')
        put('eqJQright' + t, f"{100 * tot['filled_right_comma'] / max(tot['right'], 1):.0f}", 'right gaps found %')
        wrong = tot['gap'] - tot['right']
        put('eqJQwrong' + t, f"{100 * (tot['filled_comma'] - tot['filled_right_comma']) / max(wrong, 1):.0f}", 'wrong gaps filled %')
    # tree specialist against calibrated SAM 3 (A1)
    for ds in DS:
        c = ST[ds]['cells']['RC']
        put('eqSpecIoU' + TAG[ds], f"{c['spec_iou_z']:.1f}", 'specialist_tree RC spec_iou_z')
        put('eqSamTreeIoU' + TAG[ds], f"{c['sam_tree_iou']:.1f}", 'specialist_tree RC sam_tree_iou')
    put('eqSpecBeats', str(sum(ST[ds]['cells']['RC']['spec_iou_z'] > ST[ds]['cells']['RC']['sam_tree_iou'] for ds in DS)), 'tree specialist beats calibrated SAM 3')
    put('eqFieldSpec', f"{SP['dlrsd']['cells']['field']['spec_iou']:.1f}", 'panel DLRSD field'); put('eqFieldSam', f"{SP['dlrsd']['cells']['field']['sam_iou']:.1f}", 'panel DLRSD field')
    # RSKT-Seg
    for ds in RK['per']:
        p = RK['per'][ds]; t = TAG[ds]
        put('eqRsktLead' + t, sg(p['S_A_land'] - p['R_A_land']), 'rskt S_A - R_A'); put('eqRsktLeadC' + t, sg(p['S_C_land'] - p['R_C_land']), 'rskt S_C - R_C')
        put('eqRsktA' + t, f"{p['R_A_land']:.2f}", 'rskt R_A')
    lead = [RK['per'][ds]['S_A_land'] - RK['per'][ds]['R_A_land'] for ds in RK['per']]
    put('eqRsktLo', f"{min(lead):.1f}", 'rskt'); put('eqRsktHi', f"{max(lead):.1f}", 'rskt')

    # ---------------- which labels ----------------
    rows = []
    for ds in DS:
        t = TS[ds]; g = TAG[ds]
        opt = lambda k: sg(t['sel'][k][0]) if k in t['sel'] else '---'
        rows.append(f"{NAME[ds]} & {t['R_mean']:.2f} & {t['R_sd']:.2f} & {t['R_min']:.2f} & {100 * t['R_below_A']:.0f}\\% & "
                    f"{sg(t['gap'][0])} & {sg(t['cv_gain'])} & {opt('SC')} & {opt('PB')} \\\\")
        put('eqTSbelow' + g, f"{100 * t['R_below_A']:.0f}", 'tile_select R_below_A'); put('eqTScv' + g, sg(t['cv_gain']), 'tile_select cv_gain')
        put('eqTSsd' + g, f"{t['R_sd']:.2f}", 'tile_select'); put('eqTSbal' + g, opt('PB'), 'tile_select PB')
        put('eqPtShare' + g, f"{100 * PB['info']['share'][ds]:.0f}", 'pointbudget share at 1000 stratified points')
        put('eqPtNinety' + g, f"{PB['info']['m90'][ds]:,}".replace(',', '{,}'), 'pointbudget points for 90%')
        put('eqPtSpread' + g, sg(PB['info']['ci4'][ds][0]), 'pointbudget 200x5 vs 25x40')
    put('eqTileRows', '\n'.join(rows), 'tile_select.json')
    put('eqTSmatter', str(sum(TS[ds]['cv_gain'] >= 1.0 for ds in DS)), 'tile_select S1')
    return M


def write(M, path):
    out = ['% GENERATED by scripts/make_equal_macros.py. Do not edit; rerun the script.', '']
    for k, (v, src) in M.items():
        if '\n' in v:
            out.append(f'% {src}\n\\newcommand{{\\{k}}}{{%\n{v}}}')
        else:
            out.append(f'\\newcommand{{\\{k}}}{{{v}}}  % {src}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, 'w').write('\n'.join(out) + '\n')


def check(M):
    """cells already printed in the generated scorecards (CLAUDE.md section 6)"""
    want = {
        'eqFSPCXXVLove': '+5.53', 'eqFSPCXXVDlr': '+3.36', 'eqFSPCCCDlr': '+25.47', 'eqFSPCVUav': r'\(-\)0.21',
        'eqLBSSXXVLove': r'\(-\)5.11', 'eqTIXXVPots': '+8.24', 'eqTIVLove': r'\(-\)5.53', 'eqTunedXXVPots': '+5.14',
        'eqFusedXXVVaih': '+6.38', 'eqZmPots': '+0.99', 'eqAddmPots': '+8.44', 'eqOverVaih': r'\(-\)3.52',
        'eqPanelLove': r'\(-\)10.55', 'eqRouteVaih': r'\(-\)27.91', 'eqCombXmLove': r'\(-\)5.72', 'eqCombWPots': '+9.17',
        'eqOracleFillLove': '+9.00', 'eqGapShareLove': '38.9', 'eqJQfillUav': r'\(-\)0.44', 'eqTScvDlr': '+4.51',
        'eqTSbalLove': r'\(-\)4.99', 'eqRsktLeadUav': '+28.64', 'eqPtShareLove': '50', 'eqJQrightUav': '17', 'eqJQwrongUav': '13',
        'eqTItreeTo': '67.7', 'eqSpecIoUPots': '62.8',
    }
    bad = [(k, M[k][0], v) for k, v in want.items() if M[k][0] != v]
    for b in bad:
        print('MISMATCH', b)
    print('EQUAL-MACROS SELFTEST', 'PASS' if not bad else 'FAIL', f'({len(want)} cells, {len(M)} macros)')
    return not bad


if __name__ == '__main__':
    M = build()
    ok = check(M)
    if '--check' in sys.argv:
        sys.exit(0 if ok else 1)
    if not ok:
        sys.exit(1)
    p = os.path.join(ROOT, 'paper_equal', 'numbers_equal.tex')
    write(M, p)
    print('wrote', p)
