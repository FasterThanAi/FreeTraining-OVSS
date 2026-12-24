#!/usr/bin/env python
"""OpenEarthMap as a test of the paper's advice (prereg/predict_oem_confirm.md, A1-A9). The recorded scripts run unchanged, in this
process, after oem_equal.py has registered the dataset.

    python scripts/oem_confirm.py selftest                      # CPU
    python scripts/oem_confirm.py gold                          # CPU, gate G-old
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/oem_confirm.py run full FT|LR --units n5|L25|L5 <train arguments>
    cd ~/SegEarth-OV-3 && SB_UNSEEN_PART=p python ~/fable-ovss/scripts/oem_confirm.py run held FT|LR <anchor25 run arguments>
    cd ~/SegEarth-OV-3 && python ~/fable-ovss/scripts/oem_confirm.py run rep FT <anchor25 run arguments>      # gate G-rep
    python scripts/oem_confirm.py card --md results/oem_confirm/SCORECARD.md --json results/oem_confirm/oem_confirm.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oem_equal as oe      # noqa: E402

DS = oe.DS
OUT = Path('~/fable_outputs/oem_confirm').expanduser()
PARTS, DRAWS, ADAPT = (0, 1, 2), (0, 1, 2), ('FT', 'LR')
KNOWN = ['P_A', 'P_C', 'L_B', 'SS', 'FS', 'FT', 'FTS']
REP_TOL = 2.0
NAMES = {'FT': 'fine-tune', 'LR': 'LoRA'}


def cmd_run(kind, adapt, rest):
    if rest[rest.index('--dataset') + 1] != DS:
        raise SystemExit('⛔ only --dataset %s' % DS)
    oe.install()
    import sam3_finetune as ft
    if adapt == 'LR':
        import sam3ft_lora as lr
        lr.install()
    if kind == 'full' and rest[rest.index('--units') + 1] in ('n5', 'L5'):
        ft.PBD = tile_reference()
    if kind == 'full':
        sys.argv = ['sam3_finetune.py', 'train'] + rest
        ft.main()
        return
    import sam3ft_anchor25 as a25
    a25.REP_TOL = REP_TOL
    arm = 'R' if kind == 'rep' else 'FT'
    if kind == 'rep' and adapt != 'FT':
        raise SystemExit('⛔ G-rep is defined on the fine-tune')
    sys.argv = ['sam3ft_anchor25.py', 'run', '--arm', arm, '--rec-dir', str(oe.FTD)] + rest
    a25.main()


def tile_reference(src=oe.PBD, base=OUT):
    """Amendment A2. Stage B trained only n25 here, so the tile check (G-sub) of the 5-tile units has no L_*_n5 file. Its reference is taken
    from the record of the tuned rule at 5 tiles (P_C_5), the arm these units are compared with. The files hold tile names only."""
    d = Path(base) / 'tiles5'
    d.mkdir(parents=True, exist_ok=True)
    for k in DRAWS:
        name = 'pub_%s_d%d.npz' % (DS, k)
        cal = json.loads(str(np.load(Path(src) / name)['meta']))['params']['5']['cal']
        if len(cal) != 5:
            raise SystemExit('⛔ the tuned rule at 5 tiles was fitted on %d tiles' % len(cal))
        np.savez(d / ('L_%s_d%d_n5.npz' % (DS, k)), meta=json.dumps(dict(cal=cal)))
        if not (d / name).exists():
            (d / name).symlink_to(Path(src) / name)
    return d


# ============================================================================ loading
def load_full(base=OUT, rec=None):
    """The recorded arms with LR (25 tiles); None if a LoRA unit is missing."""
    dr = rec if rec is not None else oe.load()
    for k, u in zip(DRAWS, dr):
        f = Path(base) / 'lr25' / ('F_%s_d%d_L25.npz' % (DS, k))
        if not f.is_file():
            return None
        z = np.load(f)
        if [str(x) for x in z['ev']] != [str(x) for x in u['pub']['ev']]:
            raise SystemExit('⛔ draw %d: LoRA evaluation tiles differ from the record' % k)
        u['LR'] = z['FT_B']
        u['info_LR'] = json.loads(str(z['meta']))['info']
    return dr


def load_held(p, base=OUT):
    """Per draw: ev, meta, P, PA and X / DX of both adaptations; gate G-same."""
    out = []
    for k in DRAWS:
        fs = [Path(base) / ('%s_p%d' % (a.lower(), p)) / ('Y_FT_%s_d%d.npz' % (DS, k)) for a in ADAPT]
        if not all(f.is_file() for f in fs):
            return None
        a, b = (dict(np.load(f)) for f in fs)
        ma, mb = (json.loads(str(z['meta'])) for z in (a, b))
        if (list(a['ev']) != list(b['ev']) or ma['U'] != mb['U'] or ma['cal'] != mb['cal']
                or not np.array_equal(a['P'], b['P']) or not np.array_equal(a['PA'], b['PA'])):
            raise SystemExit('⛔ G-same: partition %d draw %d: FT and LoRA units differ' % (p, k))
        want = [c for i, c in enumerate(ma['real']) if i % 3 == p]
        if ma['U'] != want or (out and ma['U'] != out[0]['meta']['U']):
            raise SystemExit('⛔ G-part: partition %d draw %d holds out %s, not %s' % (p, k, ma['U'], want))
        out.append(dict(ev=a['ev'], meta=ma, P=a['P'], PA=a['PA'], FT=a['X'], DFT=a['DX'], SFT=a['SX'], LR=b['X'], DLR=b['DX'], SLR=b['SX']))
    return out


def load_five(base=OUT, pbd=oe.PBD):
    out = []
    for k in DRAWS:
        fs = [Path(base) / d / ('F_%s_d%d_%s.npz' % (DS, k, u)) for d, u in (('ft5', 'n5'), ('lr5', 'L5'))]
        if not all(f.is_file() for f in fs):
            return None
        pub = np.load(Path(pbd) / ('pub_%s_d%d.npz' % (DS, k)))
        z = [np.load(f) for f in fs]
        if any(list(x['ev']) != list(pub['ev']) for x in z):
            raise SystemExit('⛔ draw %d: 5-tile units and Stage B score different tiles' % k)
        out.append(dict(pub=dict(ev=pub['ev']), P_A=pub['P_A'], P_C=pub['P_C_5'], FT=z[0]['FT_B'], LR=z[1]['FT_B']))
    return out


# ============================================================================ scoring
def score(full, held, five, real, allc):
    import prompt_stageb as sb
    import sam3ft_scope as zs
    A = lambda k: (lambda u: u[k])  # noqa: E731
    D = lambda dr, a, b, cls: list(sb.diff_ci(DS, dr, A(a), A(b), cls))  # noqa: E731
    land = lambda dr, k, cls: float(np.mean([sb.land_of(u[k].sum(0), cls) for u in dr]))  # noqa: E731
    r = dict(full=None, held={}, five=None)
    if full is not None:
        r['full'] = dict(diff={k: D(full, 'LR', k, real) for k in KNOWN}, diff_all={k: D(full, 'LR', k, allc) for k in KNOWN},
                         land={k: land(full, k, real) for k in KNOWN + ['LR']}, all={k: land(full, k, allc) for k in KNOWN + ['LR']},
                         per_class={k: np.nanmean([sb.iou_batch(u[k].sum(0)[None].astype(float))[0] for u in full], 0).tolist()
                                    for k in KNOWN + ['LR']},
                         draws=[[sb.land_of(u[k].sum(0), real) for k in ('FT', 'LR')] for u in full])
    for p, dr in held.items():
        if dr is None:
            continue
        m = dr[0]['meta']
        h = dict(U=m['U'], names=[m['classes'][c] for c in m['U']],
                 mean={k: {q: float(np.mean([zs.metrics(u[k].sum(0), m['U'], m['seen'], m['real'])[q] for u in dr]))
                           for q in ('U', 'Lab', 'H', 'land')} for k in ('P', 'PA', 'FT', 'DFT', 'SFT', 'LR', 'DLR', 'SLR')},
                 per_class={k: np.nanmean([sb.iou_batch(u[k].sum(0)[None].astype(float))[0] for u in dr], 0).tolist()
                            for k in ('P', 'FT', 'DFT', 'LR', 'DLR')}, ci={})
        for a, b, q in ([(x, 'P', q) for x in ('FT', 'LR', 'DFT', 'DLR') for q in ('U', 'Lab', 'land')]
                        + [(x, 'PA', 'land') for x in ('DFT', 'DLR')] + [('DFT', 'FT', 'H'), ('DLR', 'LR', 'H'), ('LR', 'FT', 'U'), ('DLR', 'DFT', 'land')]):
            h['ci']['%s-%s|%s' % (a, b, q)] = list(zs.diff_m(DS, dr, a, b, q))
        r['held'][p] = h
    if five is not None:
        r['five'] = dict(land={k: land(five, k, real) for k in ('P_A', 'P_C', 'FT', 'LR')}, all={k: land(five, k, allc) for k in ('P_A', 'P_C', 'FT', 'LR')},
                         diff={'%s-%s' % (a, b): D(five, a, b, real) for a, b in
                               (('FT', 'P_C'), ('LR', 'P_C'), ('FT', 'P_A'), ('LR', 'P_A'), ('P_C', 'P_A'), ('LR', 'FT'))})
    return r


def verdicts(r):
    f = lambda x: '%+.2f [%+.2f, %+.2f]' % tuple(x)  # noqa: E731
    F, H, V = r['full'], r['held'], r['five']
    hk = len(H) == len(PARTS)
    ci = lambda key: [H[p]['ci'][key] for p in PARTS]  # noqa: E731
    show = lambda ks: '; '.join('%s %s' % (k, ', '.join(f(x) for x in ci(k))) for k in ks)  # noqa: E731
    P = []
    for i, st, k, t in (('A1', '⭐', 'P_C', 'LoRA beats the tuned rule'), ('A2', '⭐', 'FS', 'LoRA beats frozen fusion'), ('A3', '', 'FT', 'LoRA beats the plain fine-tune')):
        P.append((i, st, '%s: LR − %s resolved' % (t, k), f(F['diff'][k]) if F else '—', F['diff'][k][1] > 0 if F else None))
    P.append(('A4', '', 'no recorded use is better than LoRA (no interval of LR − X wholly below 0)',
              '; '.join('%s %s' % (k, f(F['diff'][k])) for k in KNOWN) if F else '—', all(F['diff'][k][2] >= 0 for k in KNOWN) if F else None))
    P.append(('A5', '⭐', 'adapted − P on the never-labelled classes wholly below 0 in ≥ 2 of 3 partitions, FT and LoRA', show(['FT-P|U', 'LR-P|U']) if hk else '—',
              all(sum(x[2] < 0 for x in ci(k)) >= 2 for k in ('FT-P|U', 'LR-P|U')) if hk else None))
    P.append(('A6', '⭐', 'with deferral the never-labelled classes are ≥ P − 1.0 in 6 of 6 cells', show(['DFT-P|U', 'DLR-P|U']) if hk else '—',
              all(x[0] >= -1.0 for k in ('DFT-P|U', 'DLR-P|U') for x in ci(k)) if hk else None))
    P.append(('A7', '⭐', 'LoRA with deferral − zero-label model on all land-cover classes resolved in 3 of 3, against P_A and P', show(['DLR-PA|land', 'DLR-P|land']) if hk else '—',
              all(x[1] > 0 for k in ('DLR-PA|land', 'DLR-P|land') for x in ci(k)) if hk else None))
    P.append(('A8', '', 'deferral beats plain LoRA on H, resolved in ≥ 2 of 3 partitions', show(['DLR-LR|H']) if hk else '—',
              sum(x[1] > 0 for x in ci('DLR-LR|H')) >= 2 if hk else None))
    P.append(('A9', '', '5 tiles: FT and LoRA both beat the tuned rule, resolved', '; '.join('%s %s' % (k, f(V['diff'][k])) for k in ('FT-P_C', 'LR-P_C')) if V else '—',
              all(V['diff'][k][1] > 0 for k in ('FT-P_C', 'LR-P_C')) if V else None))
    return P


def cmd_card(md, js):
    import sam3_finetune as ft
    oe.install()
    rec = oe.load()
    real, allc = rec[0]['meta']['real'], list(range(rec[0]['meta']['nc']))
    r = score(load_full(rec=rec), {p: load_held(p) for p in PARTS}, load_five(), real, allc)
    r['classes'] = json.loads((HERE.parent / 'results/fair' / (DS + '_SegEarth-OV3.json')).read_text())['classes']
    P = verdicts(r)
    f = lambda x: '%+.2f [%+.2f, %+.2f]' % tuple(x)  # noqa: E731
    L = ['# The paper\'s advice tested on OpenEarthMap: scorecard', '',
         'Generated by `scripts/oem_confirm.py card` from `prereg/predict_oem_confirm.md`. Mean of three draws, 95% region intervals (draws '
         'paired). LR = LoRA, FT = fine-tune, P = zero-label model with the unit\'s thresholds, PA = P_A = published setting, D = with deferral.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (i, st, t, m, ft.mark(o)) for i, st, t, m, o in P]
    if r['full']:
        F = r['full']
        L += ['', '## All classes labelled, 25 tiles', '', '| | ' + ' | '.join(KNOWN + ['LR']) + ' |', '|---' * (len(KNOWN) + 2) + '|',
              '| land-cover | ' + ' | '.join('%.2f' % F['land'][k] for k in KNOWN + ['LR']) + ' |',
              '| all classes | ' + ' | '.join('%.2f' % F['all'][k] for k in KNOWN + ['LR']) + ' |', '',
              'LR − X on all classes: ' + '; '.join('%s %s' % (k, f(F['diff_all'][k])) for k in KNOWN) + '.',
              'Per draw (FT / LR): ' + '; '.join('%.2f / %.2f' % tuple(x) for x in F['draws']) + '.', '',
              '| class | ' + ' | '.join(KNOWN + ['LR']) + ' |', '|---' * (len(KNOWN) + 2) + '|']
        L += ['| %s | ' % n + ' | '.join('%.1f' % F['per_class'][k][c] for k in KNOWN + ['LR']) + ' |' for c, n in enumerate(r['classes'])]
    if r['held']:
        L += ['', '## A third of the classes never labelled, 25 tiles (never-labelled / labelled / H / all land-cover)', '',
              '| never labelled | PA | P | FT | FT + D | LR | LR + D |', '|---' * 7 + '|']
        q = lambda m: '%.1f / %.1f / %.1f / %.1f' % (m['U'], m['Lab'], m['H'], m['land'])  # noqa: E731
        L += ['| %s | ' % ', '.join(h['names']) + ' | '.join(q(h['mean'][k]) for k in ('PA', 'P', 'FT', 'DFT', 'LR', 'DLR')) + ' |' for h in r['held'].values()]
        L += ['', '| difference | ' + ' | '.join(', '.join(h['names']) for h in r['held'].values()) + ' |', '|---' * (len(r['held']) + 1) + '|']
        L += ['| %s | ' % k.replace('|', ', ') + ' | '.join(f(h['ci'][k]) for h in r['held'].values()) + ' |' for k in next(iter(r['held'].values()))['ci']]
        L += ['', '| never-labelled class | P | FT | FT + D | LR | LR + D |', '|---' * 6 + '|']
        L += ['| %s | ' % n + ' | '.join('%.1f' % h['per_class'][k][c] for k in ('P', 'FT', 'DFT', 'LR', 'DLR')) + ' |' for h in r['held'].values() for c, n in zip(h['U'], h['names'])]
    if r['five']:
        V = r['five']
        L += ['', '## 5 tiles, all classes labelled', '', 'Land-cover (all classes): ' + ', '.join('%s %.2f (%.2f)' % (k, V['land'][k], V['all'][k]) for k in V['land']) + '.',
              'Differences: ' + '; '.join('%s %s' % (k, f(x)) for k, x in V['diff'].items()) + '.']
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(md).write_text(txt)
    r['verdicts'] = [dict(id=i, star=st, prediction=t, measured=m, ok=None if o is None else bool(o)) for i, st, t, m, o in P]
    Path(js).write_text(json.dumps(r, indent=1))


def cmd_gold():
    oe.install()
    r, _ = oe.card(oe.load())
    old = json.loads((HERE.parent / 'results/oem_equal/oem_equal.json').read_text())['per']
    d = max(abs(a - b) for k in ('FT_PC', 'FTS_FS', 'FT_FS', 'FS_PC', 'FTS_FT') for a, b in zip(r[k], old[k]))
    print('G-old: O1-O5 recomputed, max |Δ| %.2e %s' % (d, '✅' if d <= 1e-9 else '⛔'))
    sys.exit(0 if d <= 1e-9 else 1)


# ============================================================================ self-test
def selftest():
    import inspect
    import tempfile
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m, flush=True)
        ok.append(bool(c))
    oe.install()
    import prompt_stageb as sb
    import sam3_finetune as ft
    import sam3ft_anchor25 as a25
    import sam3ft_lora as lr
    check(ft.PBD == oe.PBD and 'ft.PBD' in inspect.getsource(a25.cmd_run) and "rec_dir / ('F_%s_d%d_n25.npz'" in inspect.getsource(a25.cmd_run),
          'the never-labelled code reads this dataset\'s Stage B and FT(25) records')
    check(DS in a25.DATASETS and 'REP_TOL' in inspect.getsource(a25.cmd_run) and lr.UNITS['L25'] == ('n25', 1.0) and lr.UNITS['L5'] == ('n5', 1.0),
          'dataset registered; LoRA units use the recorded recipe')
    check(not lr.PLACE_AFTER and ft.SEED_OFFSET == 0 and not sb.SUBSET_FILE, 'no placement, seed or tile override is active')
    rng = np.random.default_rng(1)
    ev = np.array(['reg%d_%d' % (i % 25, i) for i in range(50)])
    nc, real = 9, list(range(1, 9))

    def conf(gain):                       # gain: diagonal bonus per class
        C = rng.integers(20, 30, (50, nc, nc)).astype(np.int64)
        C[:, range(nc), range(nc)] += 200 + np.broadcast_to(gain, nc)
        return C

    def write(td, lora=150, harm=-120, defer=0):
        for p in PARTS:
            U = [c for i, c in enumerate(real) if i % 3 == p]
            seen = [c for c in real if c not in U]
            g = lambda u, s: np.array([0] + [u if c in U else s for c in real])  # noqa: E731
            for k in DRAWS:
                P, PA = conf(0), conf(0)
                for a in ADAPT:
                    d = td / ('%s_p%d' % (a.lower(), p))
                    d.mkdir(exist_ok=True)
                    np.savez(d / ('Y_FT_%s_d%d.npz' % (DS, k)), ev=ev, P=P, PA=PA, X=conf(g(harm, 150)), SX=conf(g(harm, 150)), DX=conf(g(defer, 150)),
                             meta=json.dumps(dict(U=U, seen=seen, real=real, cal=['a'], classes=['c%d' % i for i in range(nc)])))
        for k in DRAWS:
            for d, u, g in (('lr25', 'L25', lora), ('ft5', 'n5', 80), ('lr5', 'L5', 80)):
                (td / d).mkdir(exist_ok=True)
                np.savez(td / d / ('F_%s_d%d_%s.npz' % (DS, k, u)), ev=ev, FT_B=conf(g), meta=json.dumps(dict(info={})))
            np.savez(td / ('pub_%s_d%d.npz' % (DS, k)), ev=ev, P_A=conf(0), P_C_5=conf(10))

    def rec():
        return [dict(pub=dict(ev=ev), meta=dict(real=real, nc=nc), **{k: conf(g) for k, g in zip(KNOWN, (0, 10, 20, 30, 60, 90, 100))}) for _ in DRAWS]

    def verd(td):
        return [o for *_, o in verdicts(score(load_full(td, rec()), {p: load_held(p, td) for p in PARTS}, load_five(td, td), real, list(range(nc))))]
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        write(td)
        check(verd(td) == [True] * 9, 'a built-in ordering passes A1-A9 (%s)' % verd(td))
        write(td, lora=-50)
        check(verd(td)[:4] == [False] * 4, 'a weak LoRA fails A1-A4')
        write(td, harm=0)
        check(verd(td)[4] is False, 'no forgetting fails A5')
        write(td, defer=-120)
        check(verd(td)[5] is False, 'a deferral that does not repair fails A6')
        write(td)
        f = td / 'lr_p1' / ('Y_FT_%s_d1.npz' % DS)
        z = dict(np.load(f))
        np.savez(f, **{**z, 'P': z['P'] + 1})
        try:
            load_held(1, td)
            check(False, 'G-same stops on different published arms')
        except SystemExit:
            check(True, 'G-same stops on different published arms')
        write(td)
        for a in ADAPT:                   # a run made with the wrong partition switch
            (td / (a.lower() + '_p2') / ('Y_FT_%s_d0.npz' % DS)).write_bytes((td / (a.lower() + '_p0') / ('Y_FT_%s_d0.npz' % DS)).read_bytes())
        try:
            load_held(2, td)
            check(False, 'G-part stops on a wrong partition')
        except SystemExit:
            check(True, 'G-part stops on a wrong partition')
        for k in DRAWS:
            np.savez(td / ('pub_%s_d%d.npz' % (DS, k)), ev=ev, P_A=conf(0), P_C_5=conf(10), meta=json.dumps(dict(params={'5': dict(cal=['t%d' % i for i in range(5)])})))
        r5 = tile_reference(td, td)
        check(json.loads(str(np.load(r5 / ('L_%s_d1_n5.npz' % DS))['meta']))['cal'] == ['t0', 't1', 't2', 't3', 't4']
              and np.load(r5 / ('pub_%s_d1.npz' % DS))['ev'].shape == (50,), '5-tile reference: the tiles of the recorded tuned rule')
        write(td)
        (td / 'lr5' / ('F_%s_d2_L5.npz' % DS)).unlink()
        (td / 'ft_p0' / ('Y_FT_%s_d2.npz' % DS)).unlink()
        check(verd(td) == [True] * 4 + [None] * 5, 'missing units leave their predictions pending')
    print('OEM-CONFIRM-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(0 if all(ok) else 1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a == ['selftest']:
        selftest()
    elif a == ['gold']:
        cmd_gold()
    elif len(a) > 3 and a[0] == 'run' and a[1] in ('full', 'held', 'rep') and a[2] in ADAPT:
        cmd_run(a[1], a[2], a[3:])
    elif len(a) == 5 and a[0] == 'card' and a[1] == '--md' and a[3] == '--json':
        cmd_card(a[2], a[4])
    else:
        raise SystemExit(__doc__)
