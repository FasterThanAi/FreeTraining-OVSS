"""CPU. Scorecard of the second base model (prereg/predict_clip_base.md); every verdict comes from the prediction list.

    python scripts/clip_card.py selftest
    python scripts/clip_card.py card --dir ~/fable_outputs/clip_base --md results/clip_base/SCORECARD.md --json ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fusion_ext as fx      # noqa: E402
import prompt_stageb as sb   # noqa: E402
import sam3ft_scope as zs    # noqa: E402

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = [0, 1, 2]
STC = Path('~/outputs/promptc').expanduser()
U_TOL = -1.0


def pos(c):
    return c is not None and c[1] > 0


def neg(c):
    return c is not None and c[2] < 0


def fmt(c):
    return '–' if c is None else '%+.2f [%+.2f, %+.2f]' % tuple(c)


def verdicts(T):
    """T: {'diff': {name: {ds: [est, lo, hi]}}, 'U': {arm_kind: {(ds, part): est}}, 'region': {arm: ci}} -> prediction rows
    (id, star, text, evidence, ok). ok None = not run yet."""
    D, U, R = T['diff'], T['U'], T['region']
    cnt = lambda k: sum(pos(c) for c in D[k].values())  # noqa: E731
    full = lambda *ks: all(len(D.get(k, {})) == 5 for k in ks)  # noqa: E731
    rows = []

    def add(i, star, text, ev, ok):
        rows.append((i, star, text, ev, ok))

    def two(i, star, text, a, b, need):
        ok = None if not full(a, b) else cnt(a) >= need and cnt(b) >= need
        add(i, star, text, 'positive with interval > 0: FT %d of %d, LoRA %d of %d' % (
            cnt(a), len(D[a]), cnt(b), len(D[b])) if D.get(a) and D.get(b) else 'not run', ok)
    two('C1', '⭐', 'at 25 tiles FT and LoRA each beat the tuned rule on ≥ 4 of 5', 'FT_25-P_C_25', 'LR_25-P_C_25', 4)
    two('C2', '⭐', 'at 25 tiles, with the network: FTS and LRS each beat frozen fusion on ≥ 3 of 5', 'FTS-FS', 'LRS-FS', 3)
    two('C3', '', 'at 25 tiles FT and LoRA each beat the network alone on ≥ 3 of 5', 'FT_25-SS_25', 'LR_25-SS_25', 3)
    two('C4', '', 'at 5 tiles FT and LoRA each beat the tuned rule on ≥ 3 of 5', 'FT_5-P_C_5', 'LR_5-P_C_5', 3)
    for i, kind, text, f in (('C5', 'X', 'adaptation lowers the never-labelled classes in ≥ 12 of 15 cells, for FT and for LoRA', lambda v: v < 0),
                             ('C6', 'DX', 'deferral keeps them within %.1f of the unadapted model in ≥ 12 of 15 cells, for FT and for LoRA' % -U_TOL,
                              lambda v: v >= U_TOL)):
        c = {a: [f(v) for v in U.get('%s_%s' % (a, kind), {}).values()] for a in ('FT', 'LR')}
        ok = None if any(len(v) != 15 for v in c.values()) else all(sum(v) >= 12 for v in c.values())
        add(i, '⭐' if i == 'C5' else '', text, 'FT %d of %d, LoRA %d of %d' % (sum(c['FT']), len(c['FT']), sum(c['LR']), len(c['LR'])), ok)
    add('C7', '', 'labels from one LoveDA region: no adapted arm (FT, LoRA, learned words) beats zero labels with interval > 0',
        '  '.join('%s %s' % (k, fmt(v)) for k, v in R.items()) or 'not run', None if len(R) < 3 else not any(pos(v) for v in R.values()))
    two('C8', '', 'at 200 tiles FT and LoRA each beat the tuned rule on 5 of 5 (stage 2)', 'FT_200-P_C_200', 'LR_200-P_C_200', 5)
    return rows


def load(dir_, ds, stage):
    out = []
    for d in DRAWS:
        f = dir_ / ('D%s_%s_d%d.npz' % ('' if stage == 1 else '200', ds, d))
        if not f.exists():
            return None
        z = np.load(f)
        out.append((z, json.loads(str(z['meta'])), [str(e) for e in z['ev']]))
    return out


def cmd_card(a):
    dir_ = Path(a.dir).expanduser()
    T, L, Fm, B, PC, info = dict(diff={}, U={}, region={}), {}, {}, {}, {}, {}
    for stage in (1, 2):
        for ds in DATASETS:
            Zs = load(dir_, ds, stage)
            if Zs is None:
                continue
            real = Zs[0][1]['real']
            arms = [k for k in Zs[0][0].files if k not in ('ev', 'meta') and not k.startswith('U')]
            C = {k: [z[k] for z, _, _ in Zs] for k in arms}
            evs = [e for _, _, e in Zs]
            for n in ((5, 25) if stage == 1 else (200,)):
                SS = []
                for d in DRAWS:
                    z = np.load(STC / ('C_%s_d%d_n%d.npz' % (ds, d, n)))
                    if [str(e) for e in z['ev']] != evs[d]:
                        raise SystemExit('⛔ the recorded network was scored on other tiles: %s d%d n%d' % (ds, d, n))
                    SS.append(z['SS'])
                C['SS_%d' % n] = SS
            for k, v in C.items():
                L.setdefault(k, {})[ds] = float(np.mean([sb.land_of(c.sum(0), real) for c in v]))
                allc = list(range(v[0].shape[1]))
                Fm.setdefault(k, {})[ds] = float(np.mean([np.nanmean(sb.iou_batch(c.sum(0)[None].astype(float))[0, allc]) for c in v]))
                PC.setdefault(ds, {})[k] = np.nanmean([sb.iou_batch(c.sum(0)[None].astype(float))[0] for c in v], 0).tolist()
            pairs = [('FTS', 'FS'), ('LRS', 'FS'), ('FT_25', 'LR_25'), ('FT_25', 'FS'), ('LR_25', 'FS'), ('FTS', 'FT_25'), ('LRS', 'LR_25'),
                     ('FTS', 'SS_25'), ('LRS', 'SS_25'), ('LW_25', 'P_C_25')]
            pairs += [(k + '_%d' % n, q % n) for n in (5, 25, 200) for k in ('FT', 'LR') for q in ('P_C_%d', 'SS_%d')]
            for x, y in pairs:
                if x in C and y in C:
                    T['diff'].setdefault('%s-%s' % (x, y), {})[ds] = fx.ci_diff(ds, [(evs[i], C[x][i], C[y][i]) for i in range(3)], real)
            if stage == 1:                       # amendment A3: the same differences against the recorded reference arms
                K = [np.load(Path('~/fable_outputs/fusion_ext').expanduser() / ('K_%s_d%d.npz' % (ds, d))) for d in DRAWS]
                for x, y in (('FT_25', 'K_C'), ('LR_25', 'K_C'), ('FTS', 'K_FS'), ('LRS', 'K_FS')):
                    T['diff'].setdefault('%s-recorded %s' % (x, {'K_C': 'P_C_25', 'K_FS': 'FS'}[y]), {})[ds] = fx.ci_diff(
                        ds, [(evs[i], C[x][i], K[i][y]) for i in range(3)], real)
            info[ds] = dict(info.get(ds, {}), **{'classes': Zs[0][1]['classes'], 'gates%d' % stage: [m['gates'] for _, m, _ in Zs],
                                                 'moved%d' % stage: [m['moved'] for _, m, _ in Zs]})
            if stage == 1:
                info[ds]['alpha'] = [m['alpha'] for _, m, _ in Zs]
                info[ds]['absent'] = [m.get('absent') for _, m, _ in Zs]
                for p in (0, 1, 2):
                    U = Zs[0][1]['parts'][str(p)]
                    seen = [c for c in real if c not in U]
                    mm = {k: [zs.metrics(z['U%d_%s' % (p, k)].sum(0), U, seen, real) for z, _, _ in Zs]
                          for k in ('P', 'FT_X', 'FT_SX', 'FT_DX', 'LR_X', 'LR_SX', 'LR_DX')}
                    for k, v in mm.items():
                        B.setdefault(k, {})[(ds, p)] = {q: float(np.mean([x[q] for x in v])) for q in v[0]}
                        if k != 'P':
                            T['U'].setdefault(k, {})[(ds, p)] = float(np.mean([v[i]['U'] - mm['P'][i]['U'] for i in range(3)]))
    Rz = [dir_ / ('R_loveda_d%d.npz' % d) for d in DRAWS]
    reg = {}
    if all(f.exists() for f in Rz):
        Z = [np.load(f) for f in Rz]
        real = json.loads(str(Z[0]['meta']))['real']
        for k in ('P_C', 'FT', 'LR', 'LW', 'SS'):
            c = fx.ci_diff('loveda', [([str(e) for e in z['ev']], z[k], z['P_A']) for z in Z], real)
            reg[k] = c
            if k in ('FT', 'LR', 'LW'):
                T['region'][k] = c
        reg['zero'] = float(np.mean([sb.land_of(z['P_A'].sum(0), real) for z in Z]))
    V = verdicts(T)
    mark = {True: '✅', False: '⛔', None: '⏳'}
    o = ['# The second base model: SegEarth-OV (CLIP ViT-B/16), adapted on the same tiles', '',
         'Generated by `scripts/clip_card.py` from `prereg/predict_clip_base.md`. Means of three draws; 95 % scene-bootstrap intervals, '
         'draw-paired. FT = fine-tuned image encoder, LR = LoRA, LW = learned words, FS = frozen fusion, FTS / LRS = FT / LoRA plus the '
         'network, SS = network alone (recorded), P_C = tuned rule, P_A = zero labels.', '',
         '| id | prediction | evidence | verdict |', '|---|---|---|---|']
    o += ['| %s %s | %s | %s | %s |' % (i, s, t, e, mark[k]) for i, s, t, e, k in V]
    order = ['P_A'] + [k % n for n in (5, 25, 200) for k in ('P_C_%d', 'LW_%d', 'SS_%d', 'FT_%d', 'LR_%d')] + ['FS', 'FTS', 'LRS', 'FTh', 'LRh']
    for title, tab in (('Land-cover mIoU', L), ('Full mIoU', Fm)):
        o += ['', '## ' + title, '', '| arm | ' + ' | '.join(DATASETS) + ' |', '|---' * 6 + '|']
        o += ['| %s | ' % k + ' | '.join('%.2f' % tab[k][d] if d in tab[k] else '–' for d in DATASETS) + ' |' for k in order if k in tab]
    o += ['', '## Paired differences, land-cover mIoU', '', '| difference | ' + ' | '.join(DATASETS) + ' |', '|---' * 6 + '|']
    o += ['| %s | ' % k.replace('-', ' − ') + ' | '.join(fmt(v.get(d)) for d in DATASETS) + ' |' for k, v in T['diff'].items()]
    if B:
        o += ['', '## Classes never labelled, 25 tiles (never-labelled mIoU / labelled mIoU / harmonic mean)', '',
              'X = adapted; SX = scope; DX = deferral. P = unadapted, thresholds of the labelled classes refitted.', '',
              '| dataset, partition | ' + ' | '.join(B) + ' |', '|---' * (len(B) + 1) + '|']
        o += ['| %s %d | ' % c + ' | '.join('%.1f / %.1f / %.1f' % tuple(B[k][c][q] for q in ('U', 'Lab', 'H')) for k in B) + ' |' for c in B['P']]
    if reg:
        o += ['', '## LoveDA, 25 tiles from one region, scored outside it', '', 'Zero labels %.2f. Change from zero labels: ' % reg['zero']
              + '; '.join('%s %s' % (k, fmt(v)) for k, v in reg.items() if k != 'zero') + '.']
    o += ['', '## Per-class IoU', '']
    for ds, t in PC.items():
        cl = info[ds]['classes']
        ks = [k for k in ('P_A', 'P_C_25', 'SS_25', 'FT_25', 'LR_25', 'FS', 'FTS', 'LRS') if k in t]
        o += ['**%s**' % ds, '', '| class | ' + ' | '.join(ks) + ' |', '|---' * (len(ks) + 1) + '|']
        o += ['| %s | ' % c + ' | '.join('%.1f' % t[k][i] for k in ks) + ' |' for i, c in enumerate(cl)] + ['']
    o += ['## Gates', '', '```', json.dumps({d: {k: v for k, v in i.items() if k != 'classes'} for d, i in info.items()}), '```', '']
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text('\n'.join(o))
    lr = Path(a.md).parent / 'dev_lr.json'
    js = lambda t: {k: {('%s|%d' % c if isinstance(c, tuple) else c): v for c, v in d.items()} for k, d in t.items()}  # noqa: E731
    Path(a.json).write_text(json.dumps(dict(verdicts=[(i, t, e, k) for i, _, t, e, k in V], land=L, full=Fm, diff=T['diff'], U_change=js(T['U']),
                                            U=js(B), region=reg, per_class=PC, info=info, lr=json.loads(lr.read_text()) if lr.exists() else None), indent=1))
    for i, s, t, e, k in V:
        print('  %s %s %s: %s' % (mark[k], i, t, e))
    print('CLIP-CARD DONE')


def selftest(_a):
    up, dn, flat = [2, 1, 3], [-2, -3, -1], [.5, -1, 2]
    D5 = lambda k, a=up, b=flat: {d: (a if i < k else b) for i, d in enumerate(DATASETS)}  # noqa: E731
    cells = [(d, p) for d in DATASETS for p in range(3)]
    base = lambda: dict(diff={k: D5(5) for k in ('FT_25-P_C_25', 'LR_25-P_C_25', 'FTS-FS', 'LRS-FS', 'FT_25-SS_25', 'LR_25-SS_25',  # noqa: E731
                                                 'FT_5-P_C_5', 'LR_5-P_C_5')},
                        U={k: {c: (-5. if k.endswith('_X') else -.5) for c in cells} for k in ('FT_X', 'LR_X', 'FT_DX', 'LR_DX')},
                        region=dict(FT=dn, LR=flat, LW=flat))
    v = lambda T: {r[0]: r[4] for r in verdicts(T)}  # noqa: E731
    t = v(base())
    assert all(t[k] is True for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7')) and t['C8'] is None
    for key, k, n in (('LR_25-P_C_25', 'C1', 3), ('FTS-FS', 'C2', 2), ('LR_25-SS_25', 'C3', 2), ('FT_5-P_C_5', 'C4', 2)):
        T = base()
        T['diff'][key] = D5(n)
        assert v(T)[k] is False, k
        T['diff'][key] = D5(n + 1)
        assert v(T)[k] is True, k
    T = base()
    for c in cells[:4]:
        T['U']['LR_X'][c], T['U']['FT_DX'][c] = 1., -1.01
    assert v(T)['C5'] is False and v(T)['C6'] is False
    T['U']['LR_X'][cells[0]], T['U']['FT_DX'][cells[0]] = -1., -1.0
    assert v(T)['C5'] is True and v(T)['C6'] is True
    T['region']['LW'] = up
    assert v(T)['C7'] is False
    T['diff']['FT_25-P_C_25'].pop('dlrsd')
    assert v(T)['C1'] is None
    assert v(dict(diff={}, U={}, region={})) == dict.fromkeys(['C%d' % i for i in range(1, 9)])
    print('CLIP-CARD-SELFTEST PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['selftest', 'card'])
    ap.add_argument('--dir', default='~/fable_outputs/clip_base')
    ap.add_argument('--md', default='results/clip_base/SCORECARD.md')
    ap.add_argument('--json', default='results/clip_base/clip_base.json')
    a = ap.parse_args()
    dict(selftest=selftest, card=cmd_card)[a.cmd](a)
