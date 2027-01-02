#!/usr/bin/env python
"""SAM 3 adapted with 5 tiles on draws 3-9 (prereg/predict_five_draws.md). The recorded training code is used unchanged; only the draw selection is extended.
  python scripts/five_draws.py selftest                                   CPU
  python scripts/five_draws.py plan                                       CPU: G-sub, stub records, tile lists
  python scripts/five_draws.py tuned                                      CPU: the tuned rule at 5 tiles, and G-zero
  python scripts/five_draws.py train --arm FT|LR|LW --dataset D --config C --img-ev DIR --img-cal DIR [--draws 3,4] [--limit 2]      GPU (run from ~/SegEarth-OV-3)
  python scripts/five_draws.py rep                                        G-rep: draw 0 on Potsdam against the record
  python scripts/five_draws.py card                                       CPU: scorecard"""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / 'benchmark')]
import evaluate as E             # noqa: E402
import label_curve as lc         # noqa: E402
import prompt_ceiling as pc      # noqa: E402
import prompt_stageb as sb       # noqa: E402

OUT = Path('~/fable_outputs/five_draws').expanduser()
RES = ROOT / 'results/five_draws'
DS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NEW, OLD = list(range(3, 10)), [0, 1, 2]
FIXED = dict(loveda='FT', potsdam='LR', vaihingen='LR', uavid='FT', dlrsd='LR')
REP_TOL = 1.5
NBOOT = 10000
FILES = dict(FT=('F_%s_d%d_n5.npz', 'FT_B', '~/fable_outputs/sam3ft'), LR=('F_%s_d%d_L5.npz', 'FT_B', '~/fable_outputs/lora_budgets'), LW=('L_%s_d%d_n5.npz', 'L_B', '~/outputs/promptb'))
_selection = pc.selection


def selection(ds, fair_dir=pc.FAIR, alt_root='~/outputs/resolve_hist', draw=0):
    return _selection(ds, fair_dir, alt_root, draw=draw) if draw < 3 else lc.sel_extra(ds, draw)


def cmd_plan(_):
    """Stub record files for the recorded training code's own gates, from tile lists derived independently by frozen_memory.draws."""
    import frozen_memory as fm
    st = OUT / 'stub'
    st.mkdir(parents=True, exist_ok=True)
    for ds in DS:
        seen = []
        for D in fm.draws(ds)[1]:
            d = D['draw']
            S = selection(ds, draw=d)
            n5 = sb.cal_subset(S, 5)
            if sorted(n5) != sorted(D['n5']) or sorted(S['ev300']) != sorted(D['ev']) or set(n5) & set(S['ev']):
                raise SystemExit('⛔ G-sub: %s draw %d' % (ds, d))
            np.savez(st / ('pub_%s_d%d.npz' % (ds, d)), ev=np.array(sorted(D['ev'])))
            np.savez(st / ('L_%s_d%d_n5.npz' % (ds, d)), meta=json.dumps(dict(cal=sorted(D['n5']))))
            seen.append(tuple(n5))
        if len(set(seen)) != 10:
            raise SystemExit('⛔ G-sub: %s: two draws have the same five tiles' % ds)
        print('  %s: G-sub ✅ ten draws, ten different sets of five tiles' % ds)
    print('PLAN DONE')


def words_train():
    """sb.cmd_train for the 5-tile unit only (one substitution, checked): the unit's index, and so its seed, stays 0."""
    src, a, b = inspect.getsource(sb.cmd_train), "units = [(n, 'n%d' % n) for n in BUDGETS] + [(200, 'U')]", "units = [(5, 'n5')]"
    if src.count(a) != 1 or sb.BUDGETS[0] != 5:
        raise SystemExit('⛔ learned words: the unit list of sb.cmd_train changed')
    ns = sb.__dict__
    exec(compile(src.replace(a, b).replace('def cmd_train', 'def _cmd_train5'), '<words5>', 'exec'), ns)
    return ns['_cmd_train5']


def cmd_train(a):
    import sam3_finetune as ft
    pc.selection = selection
    ft.PBD = OUT / 'stub'
    draws = [int(x) for x in a.draws.split(',')]
    if not set(draws) <= set(NEW) | {0}:
        raise SystemExit('⛔ draws 3-9 (or 0 for G-rep) only')
    out = Path(a.out).expanduser() if a.out else OUT / a.arm
    ns = argparse.Namespace(dataset=a.dataset, config=a.config, img_ev=a.img_ev, img_cal=a.img_cal, fair_dir=str(pc.FAIR), alt_root='~/outputs/resolve_hist', out=str(out),
                            draws=','.join(map(str, draws)), limit=a.limit, save_weights=False, units=dict(FT='n5', LR='L5', LW='n5')[a.arm])
    if a.arm == 'LW':
        words_train()(ns)
    else:
        if a.arm == 'LR':
            import sam3ft_lora as lo
            lo.install()
        ft.cmd_train(ns)
    print('FIVE %s %s DONE' % (a.arm, a.dataset))


def cmd_tuned(_):
    """The tuned rule on the same five tiles (label_curve's fit, whose G-fit gate reproduces the record), scored from the score caches; G-zero."""
    from argmax_reorder import hist_at  # noqa: F401  (used through pc.hist_of)
    from fair_eval import load_tile
    for ds in DS:
        if not (lc.LC_OUT if hasattr(lc, 'LC_OUT') else Path('~/fable_outputs/label_curve').expanduser()).joinpath('levD_gate_%s.json' % ds).exists():
            raise SystemExit('⛔ G-fit was not recorded for ' + ds)
        for d in NEW:
            f = OUT / 'tuned' / ('T_%s_d%d.npz' % (ds, d))
            if f.exists():
                continue
            S = selection(ds, draw=d)
            par = lc.fit_levers(S, {5: sb.cal_subset(S, 5)}, [0, d, 4044])[5]
            A, C = [], []
            for t in S['ev300']:
                L, g = load_tile(S['files_ev'][t], S['k'])
                A.append(sb.conf_of(pc.hist_of(L, g), np.full(S['nc'], S['tau']), S['bg']))
                C.append(sb.conf_of(pc.hist_of(L, g, par['w']), par['tau_c'], S['bg']))
            r = np.load(Path('~/fable_outputs/label_curve').expanduser() / ('D_%s_d%d_n25.npz' % (ds, d)))
            if [str(x) for x in r['ev']] != list(S['ev300']) or not np.array_equal(np.stack(A), r['P_A']):
                raise SystemExit('⛔ G-zero: %s draw %d' % (ds, d))
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f, ev=np.array(S['ev300']), P_A=np.stack(A), P_C=np.stack(C), meta=json.dumps(par))
        print('  %s: G-zero ✅, tuned rule scored on %d draws' % (ds, len(NEW)), flush=True)
    print('TUNED DONE')


def cmd_rep(a_):
    land, bad = E.split('potsdam')['land_cover'], []
    for arm in a_.arms.split():
        pat, key, rec = FILES[arm]
        a, b = (np.load(Path(p).expanduser() / (pat % ('potsdam', 0))) for p in (OUT / 'rep' / arm, rec))
        if [str(x) for x in a['ev']] != [str(x) for x in b['ev']]:
            raise SystemExit('⛔ G-rep: other tiles')
        x, y = E.miou(a[key], land), E.miou(b[key], land)
        bad += [arm] if abs(x - y) > REP_TOL else []
        print('  G-rep potsdam draw 0 %s: %.2f, record %.2f (%+.2f, limit %.1f) %s' % (arm, x, y, x - y, REP_TOL, '⛔' if abs(x - y) > REP_TOL else '✅'))
    print('REP', 'FAIL' if bad else 'PASS')
    sys.exit(bool(bad))


# ------------------------------------------------------------------ scoring
def boots(ds, land, ev, draw, arms):
    """{arm: (B,) land-cover mIoU}, the same scene weights for every arm; entry 0 is the estimate."""
    W = E.weights(sb.scene_keys(ds, [str(t) for t in ev]), draw)
    return {k: np.nanmean(E.iou(np.einsum('bt,tij->bij', W, C.astype(float)))[:, land], 1) for k, C in arms.items()}


def interval(per, seed=5):
    """per: list over draws of (B,) differences. Estimate; scene interval (draws fixed); two-level interval (draws resampled, and a scene resample for each)."""
    P = np.stack(per)
    rng = np.random.default_rng(seed)
    n, B = P.shape
    two = P[rng.integers(0, n, (NBOOT, n)), rng.integers(1, B, (NBOOT, n))].mean(1)
    sc = P[:, 1:].mean(0)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return dict(est=float(P[:, 0].mean()), scene=q(sc), two=q(two), each=[float(x) for x in P[:, 0]], pos=int((P[:, 0] > 0).sum()), n=n)


def load(ds, d, root=OUT):
    """Arms of one draw; recorded files for draws 0-2."""
    if d < 3:
        z = E.arms(ds, d, 'n5')
        m = np.load(Path('~/fable_outputs/frozen_memory').expanduser() / (ds + '.npz'))
        return [str(t) for t in z['ev']], dict(P_A=z['P_A'], P_C=z['P_C'], FT=z['FT'], LR=z['LR'], LW=z['L_B'], MEM=m['d%d_5' % d])
    z = np.load(root / 'tuned' / ('T_%s_d%d.npz' % (ds, d)))
    ev, A = [str(t) for t in z['ev']], dict(P_A=z['P_A'], P_C=z['P_C'])
    for arm, (pat, key, _) in FILES.items():
        f = root / arm / (pat % (ds, d))
        if f.exists():
            y = np.load(f)
            if [str(t) for t in y['ev']] != ev:
                raise SystemExit('⛔ %s %s draw %d: other evaluation tiles' % (arm, ds, d))
            A[arm] = y[key]
    f = Path('~/fable_outputs/frozen_memory').expanduser() / (ds + '.npz')
    if root == OUT and f.exists():
        import frozen_memory as fm
        if [str(t) for t in fm.draws(ds)[1][d]['ev']] == ev:
            A['MEM'] = np.load(f)['d%d_5' % d]
    return ev, A


PAIRS = [('FT', 'P_A'), ('LR', 'P_A'), ('LR', 'FT'), ('FT', 'P_C'), ('LR', 'P_C'), ('FT', 'LW'), ('LR', 'LW'), ('LW', 'P_A'), ('P_C', 'P_A'), ('FT', 'MEM'), ('LR', 'MEM')]


def score(loader=load, ds_list=DS):
    R = {}
    for ds in ds_list:
        land = E.split(ds)['land_cover']
        for tag, draws in (('new', NEW), ('old', OLD)):
            X = []
            for d in draws:
                ev, A = loader(ds, d)
                X.append(boots(ds, land, ev, d, A))
            R.setdefault(ds, {})[tag] = {'%s-%s' % (a, b): interval([x[a] - x[b] for x in X]) for a, b in PAIRS if all(a in x and b in x for x in X)}
            R[ds][tag]['level'] = {k: float(np.mean([x[k][0] for x in X])) for k in X[0] if all(k in x for x in X)}
    return R


def verdicts(R):
    """Generated from the pre-registered list; None = not every draw is there."""
    g = lambda ds, p, t='new': R[ds][t].get(p)  # noqa: E731
    f = lambda v: 'missing' if v is None else '%+.2f [%+.2f, %+.2f], %d of %d draws' % (v['est'], *v['two'], v['pos'], v['n'])  # noqa: E731
    P = []

    def count(i, star, text, pairs, need, ok):
        v = {ds: g(ds, p) for ds, p in pairs.items()}
        got = None if None in v.values() else sum(ok(ds, x) for ds, x in v.items())
        P.append((i, star, text, '; '.join('%s %s' % (ds, f(x)) for ds, x in v.items()), None if got is None else got >= need, got))
    up = lambda ds, v: v['two'][0] > 0  # noqa: E731
    count('V1', '*', 'fine-tune > zero-label on >= 3 of 5', {d: 'FT-P_A' for d in DS}, 3, up)
    count('V2', '*', 'LoRA > zero-label on >= 3 of 5', {d: 'LR-P_A' for d in DS}, 3, up)
    count('V3', '', 'LoveDA fine-tune - zero-label >= -1.5', {'loveda': 'FT-P_A'}, 1, lambda ds, v: v['est'] >= -1.5)
    count('V4', '*', 'the fixed adapted arm > learned words on >= 3 of 4', {d: FIXED[d] + '-LW' for d in DS[1:]}, 3, up)
    count('V5', '', 'fine-tune > tuned rule on >= 4 of 5', {d: 'FT-P_C' for d in DS}, 4, up)
    count('V6', '', 'fine-tune gain within 2.0 of draws 1-3 on >= 4 of 5', {d: 'FT-P_A' for d in DS}, 4, lambda ds, v: abs(v['est'] - g(ds, 'FT-P_A', 'old')['est']) <= 2.0)
    count('V7', '', 'LoRA - fine-tune >= -0.5 on >= 3 of 5', {d: 'LR-FT' for d in DS}, 3, lambda ds, v: v['est'] >= -0.5)
    return P


def cmd_card(_):
    R = score()
    V = verdicts(R)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'five_draws.json').write_text(json.dumps(dict(results=R, verdicts=[dict(id=v[0], ok=v[4], count=v[5]) for v in V]), indent=1))
    L = ['# SAM 3 adapted with 5 tiles, seven further draws: scorecard', '', 'Generated by `scripts/five_draws.py card` from `prereg/predict_five_draws.md`. Land-cover mIoU. Intervals resample draws and scenes.', '',
         '| | prediction | measured on draws 4-10 | verdict |', '|---|---|---|---|']
    L += ['| %s%s | %s | %s | %s |' % (v[0], v[1], v[2], v[3], {True: 'holds', False: 'FAILS', None: 'not tested'}[v[4]]) for v in V]
    L += ['', '| dataset | difference | draws 1-3: mean, scenes only | draws 4-10: mean, draws and scenes | scenes only | positive | each new draw |', '|---|---|---|---|---|---|---|']
    c = lambda v, k: '%+.2f [%+.2f, %+.2f]' % (v['est'], *v[k])  # noqa: E731
    for ds in DS:
        for p, v in R[ds]['new'].items():
            if p != 'level':
                o = R[ds]['old'].get(p)
                L.append('| %s | %s | %s | %s | [%+.2f, %+.2f] | %d of %d | %s |' % (ds, p.replace('-', ' - '), c(o, 'scene') if o else '', c(v, 'two'), *v['scene'], v['pos'], v['n'], ' '.join('%+.1f' % x for x in v['each'])))
    (RES / 'SCORECARD.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[4:14]))
    print('CARD DONE')


# ------------------------------------------------------------------ self-test
def selftest(_):
    ok = []

    def check(c, m):
        ok.append(bool(c))
        print('  %s %s' % ('✅' if c else '⛔', m))
    # selection: old draws unchanged; the seeds of the new draws are new
    import sam3_finetune as ft
    import sam3ft_lora as lo
    S, T = selection('potsdam', draw=1), _selection('potsdam', draw=1)
    check(S['ev300'] == T['ev300'] and S['cal'] == T['cal'] and S['draw'] == 1, 'draws 0-2: the recorded selection')
    N = selection('potsdam', draw=4)
    check(N['draw'] == 4 and len(N['ev300']) == 300 and not set(sb.cal_subset(N, 5)) & set(N['ev']), 'draw 4: 300 evaluation tiles, none of them labelled')
    sd = [ft.sb_seed(d, 'n5') for d in range(10)]
    check(len(set(sd)) == 10 and sd[:3] == [0, 10, 20], 'training seeds: the recorded rule, ten different')
    a, b = ft.unit_spec('n5'), lo.unit_spec_lora('L5')
    check((a['n'], a['steps'], b['n'], b['steps'], b['sb_unit'], b['lr']) == (5, 250, 5, 250, 'n5', 1.0), 'units n5 and L5: 5 tiles, 250 steps, same order')
    check(callable(words_train()), 'learned words: the 5-tile unit alone')
    # the scorer equals the benchmark's own numbers on the recorded draws
    ref, land = json.loads((ROOT / 'benchmark/BASELINES.json').read_text()), E.split('vaihingen')['land_cover']
    X = [boots('vaihingen', land, *(lambda e, A: (e, d, A))(*load('vaihingen', d))) for d in OLD]
    check(all(abs(np.mean([x[k][0] for x in X]) - ref['sam3/vaihingen/n5/' + r]) < 1e-3 for k, r in (('FT', 'FT'), ('LR', 'LR'), ('LW', 'L_B'), ('P_A', 'P_A'))), 'levels on draws 0-2 equal the benchmark')
    i, sp = interval([x['LR'] - x['P_A'] for x in X]), E.split('vaihingen')
    r = E.difference(sp, [(d, load('vaihingen', d)[1]['LR'], load('vaihingen', d)[1]['P_A']) for d in OLD], land)
    check(np.allclose([i['est'], *i['scene']], r), 'the scene interval equals the benchmark scorer')
    # two-level interval: wider when draws disagree, equal in size when they agree
    rng = np.random.default_rng(0)
    same = interval([np.r_[1., 1 + rng.normal(0, .3, 1000)] for _ in range(7)])
    far = interval([np.r_[m, m + rng.normal(0, .3, 1000)] for m in (-6, 8, -5, 7, 1, -4, 6)])
    check(same['two'][0] > 0 and far['scene'][0] > 0 > far['two'][0], 'two-level interval: sees draws that disagree where the scene interval does not')
    # verdicts on synthetic counts: a real gain passes, no gain fails, a missing draw is not tested
    def fake(gain, miss=False):
        def ld(ds, d):
            s = E.split(ds)
            nc = len(s['classes'])
            ev = s['draws'][0]['ev300'][:40]
            g = np.random.default_rng([d, 1])
            def C(acc):
                M = np.zeros((40, nc, nc + (s['catch_all'] is None)))
                for c in range(nc):
                    k = g.binomial(1000, acc, 40)
                    M[:, c, c], M[:, c, (c + 1) % nc] = k, 1000 - k
                return M
            A = dict(P_A=C(.6), P_C=C(.6), LW=C(.6), FT=C(.6 + gain), LR=C(.6 + gain))
            if miss and d == 9:
                del A['LW']
            return ev, A
        return [v[4] for v in verdicts(score(ld))]
    check(fake(.06) == [True] * 7, 'a gain everywhere: all predictions hold')
    z = fake(-.06)
    check(z[:2] == [False, False] and z[2] is False and z[3] is False and z[4] is False, 'a loss everywhere: V1-V5 fail')
    m = fake(.06, True)
    check(m[3] is None and m[0] is True, 'a missing learned-words draw: V4 not tested, the others scored')
    print('FIVE-DRAWS-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(not all(ok))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest='cmd', required=True)
    for n, fn in (('selftest', selftest), ('plan', cmd_plan), ('tuned', cmd_tuned), ('rep', cmd_rep), ('card', cmd_card)):
        s_ = q.add_parser(n)
        s_.set_defaults(f=fn)
        if n == 'rep':
            s_.add_argument('--arms', default='FT LR LW')       # amendment A1: the arms of this launch
    t = q.add_parser('train')
    t.add_argument('--arm', choices=list(FILES), required=True)
    for x in ('--dataset', '--config', '--img-ev', '--img-cal'):
        t.add_argument(x, required=True)
    t.add_argument('--draws', default=','.join(map(str, NEW)))
    t.add_argument('--out')
    t.add_argument('--limit', type=int, default=0)
    t.set_defaults(f=cmd_train)
    a = p.parse_args()
    a.f(a)
