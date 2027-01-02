#!/usr/bin/env python
"""Deferral on the classes that five DLRSD tiles miss (prereg/predict_five_defer.md). Training is the recorded code, unchanged; only the decisions after it are new.
  python scripts/five_defer.py selftest | check | card                                       CPU
  python scripts/five_defer.py run --arm FT|LR --config C --img-ev DIR [--draws 3,4] [--limit 2]      GPU (from ~/SegEarth-OV-3)"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'benchmark')]
import evaluate as E             # noqa: E402
import five_draws as fd          # noqa: E402
import prompt_ceiling as pc      # noqa: E402
import prompt_stageb as sb       # noqa: E402
import sam3ft_scope as zs        # noqa: E402

DS, OUT, RES = 'dlrsd', Path('~/fable_outputs/five_defer').expanduser(), HERE.parent / 'results/five_defer'
ARMS, KEYS = ('FT', 'LR'), ('A', 'P', 'X', 'S', 'D')
REP_EACH, REP_MEAN = 3.0, 1.0


# ------------------------------------------------------------------ pure pieces
def limit_each(arm):
    """G-rep per draw. Amendment A1: none for LoRA once the cause file reads TRAINING NOISE; the limit on the mean stays."""
    f = RES / 'GREP_CAUSE.md'
    return np.inf if arm == 'LR' and f.exists() and '\nCAUSE TRAINING NOISE' in f.read_text() else REP_EACH


def missing(gts, nc, land):
    n = sum(np.bincount(np.asarray(g).ravel(), minlength=nc + 1)[1:nc + 1] for g in gts)
    return [int(c) for c in land if n[c] == 0]


def taus(Hx, Hs, Hp, U, bg, pub):
    """X: the recorded rule (fit on everything). S, P: fitted on the labelled classes, published for the missing ones."""
    return dict(A=np.full(len(Hx), pub), X=np.asarray(pc.fit(Hx, bg), float), S=zs.fit_u(Hs, U, bg, pub), P=zs.fit_u(Hp, U, bg, pub))


def decide(Lx, Lp, gt, t, U, bg):
    """Counts of the five arms on one tile, with G-scope, G-px and G-nest."""
    nc = len(Lp)
    ncp = max(nc, bg + 1)
    m, g = zs.labelled(gt)
    Ls = zs.mix_rows(Lx, Lp, U)
    if not np.array_equal(Ls[U], Lp[U]):
        raise SystemExit('⛔ G-scope')
    L = dict(A=Lp, P=Lp, X=Lx, S=Ls)
    dec = {k: zs.decide_grid(v, t[k], bg)[m] for k, v in L.items()}
    dec['D'] = np.where(np.isin(dec['A'], U), dec['A'], dec['S'])
    C = {k: zs.conf_from(g, v, nc, ncp) for k, v in dec.items()}
    for k, v in L.items():
        if not np.array_equal(C[k], sb.conf_of(pc.hist_of(v, gt), t[k], bg)):
            raise SystemExit('⛔ G-px: arm ' + k)
    if (C['D'][:, U] < C['A'][:, U]).any():
        raise SystemExit('⛔ G-nest')
    return C


# ------------------------------------------------------------------ run
def setup(d):
    from fair_eval import load_tile
    S = fd.selection(DS, draw=d)
    cn = sb.cal_subset(S, 5)
    cause = next(r for r in json.loads((fd.RES / 'cause.json').read_text())[DS] if r['draw'] == d)
    U = missing([load_tile(S['files_cal'][s], 1)[1] for s in cn], S['nc'], S['real'])
    names = sorted(S['rec']['classes'][c] for c in U)
    if S['sep'] or names != sorted(k for k, v in cause['share'].items() if v == 0):
        raise SystemExit('⛔ G-sub: missing classes of draw %d differ from cause.json' % d)
    R = {}
    for arm in ARMS:
        pat, key, _ = fd.FILES[arm]
        z = np.load(fd.OUT / arm / (pat % (DS, d)))
        if sorted(json.loads(str(z['meta']))['cal']) != sorted(cn) or [str(x) for x in z['ev']] != list(S['ev300']):
            raise SystemExit('⛔ G-sub: draw %d %s: other tiles than the recorded run' % (d, arm))
        R[arm] = z[key]
    z = np.load(fd.OUT / 'tuned' / ('T_%s_d%d.npz' % (DS, d)))
    if [str(x) for x in z['ev']] != list(S['ev300']):
        raise SystemExit('⛔ G-sub: draw %d: other evaluation tiles' % d)
    return S, cn, U, names, R, z['P_A']


def cmd_check(_):
    """CPU, recorded files: G-sub, and G-pub on ten tiles of every draw."""
    from fair_eval import load_tile
    for d in fd.NEW:
        S, cn, U, names, _, A = setup(d)
        t = np.full(S['nc'], S['tau'])
        for i, s in enumerate(S['ev300'][:10]):
            L, gt = load_tile(S['files_ev'][s], S['k'])
            m, g = zs.labelled(gt)
            if not np.array_equal(zs.conf_from(g, zs.decide_grid(L, t, S['bg'])[m], *A.shape[1:]), A[i]):
                raise SystemExit('⛔ G-pub: draw %d tile %s' % (d, s))
        print('  draw %d: G-sub ✅ G-pub ✅ (10 tiles); %d missing: %s' % (d, len(U), ', '.join(names)), flush=True)
    print('CHECK DONE')


def cmd_run(a):
    import torch
    import sam3_finetune as ft
    from fair_eval import load_tile
    if a.arm == 'LR':
        import sam3ft_lora as lo
        lo.install()
    out = OUT / 'smoke' if a.limit else OUT
    out.mkdir(parents=True, exist_ok=True)
    G, img, first = sb.GPU(DS, a.config), Path(a.img_ev).expanduser(), True
    spec, log = ft.unit_spec(dict(FT='n5', LR='L5')[a.arm]), lambda *x: print(*x, flush=True)
    for d in [int(x) for x in a.draws.split(',')]:
        f = out / ('%s_d%d.npz' % (a.arm, d))
        if f.exists() and not a.limit:
            log('  %s draw %d: done before' % (a.arm, d))
            continue
        t0 = time.time()
        S, cn, U, names, R, PA = setup(d)
        bg, nc = S['bg'], S['nc']
        G.check_cls(S)
        if first:
            ft.gate_init(G, S, img, log, 'G-init')
            first = False
        ev = S['ev300'][:a.limit or None]
        _, trained = ft.param_groups(G.sam, 0)
        snap = ft.snapshot(trained)
        torch.cuda.reset_peak_memory_stats()
        _, info = ft.train_ft(G, cn, lambda s: sb.img_of(s, img), lambda s: load_tile(S['files_cal'][s], 1)[1], spec, seed=ft.sb_seed(d, 'n5'), log=log,
                              steps=3 if a.limit else spec['steps'])
        lo_ = info['loss']
        if not a.limit and not (len(lo_) >= 2 and lo_[-1] < lo_[0]):
            raise SystemExit('⛔ G-loss: %s' % lo_)
        H = [np.zeros((nc, nc, pc.NB), np.int64) for _ in range(3)]
        for s in cn:
            Lx, _ = G.exact(sb.img_of(s, img), S['grid'], None)
            Lp, gt = load_tile(S['files_cal'][s], S['k'])
            if Lx.shape != Lp.shape or Lp.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s' % s)
            for h, L in zip(H, (Lx, zs.mix_rows(Lx, Lp, U), Lp)):
                h += pc.hist_of(L, gt)
        t = taus(*H, U, bg, S['tau'])
        C = {k: [] for k in KEYS}
        for i, s in enumerate(ev):
            Lx, _ = G.exact(sb.img_of(s, img), S['grid'], None)
            Lp, gt = load_tile(S['files_ev'][s], S['k'])
            if Lx.shape != Lp.shape or Lp.shape[1:] != gt.shape:
                raise SystemExit('⛔ G-gt: %s' % s)
            c = decide(Lx, Lp, gt, t, U, bg)
            if not np.array_equal(c['A'], PA[i]):
                raise SystemExit('⛔ G-pub: draw %d tile %s' % (d, s))
            for k in KEYS:
                C[k].append(c[k])
        C = {k: np.stack(v) for k, v in C.items()}
        if not a.limit:
            torch.save({n: p.detach().to('cpu', torch.bfloat16) for n, p in trained}, out / ('W_%s_d%d.pt' % (a.arm, d)))
        if not ft.restore(trained, snap):
            raise SystemExit('⛔ G-restore')
        ft.gate_init(G, S, img, log, 'G-restore')
        v = {k: E.miou(C[k], np.array(S['real'])) for k in KEYS}
        r = E.miou(R[a.arm][:len(ev)], np.array(S['real']))
        log('    %s draw %d: %s; recorded X %.2f (%+.2f); G-pub ✅ G-px ✅ G-nest ✅; peak %.0f MB, %.0f min' % (
            a.arm, d, ', '.join('%s %.2f' % x for x in v.items()), r, v['X'] - r, torch.cuda.max_memory_allocated() / 2 ** 20, (time.time() - t0) / 60))
        if a.limit:
            log('  smoke ok')
            continue
        np.savez_compressed(f, ev=np.array(ev), **C, meta=json.dumps(dict(U=U, missing=names, cal=cn, rec=float(r), info=info, tau={k: [float(y) for y in x] for k, x in t.items()})))
        if abs(v['X'] - r) > limit_each(a.arm):
            raise SystemExit('⛔ G-rep: draw %d %s %+.2f (limit %.1f)' % (d, a.arm, v['X'] - r, REP_EACH))
    log('DEFER %s DONE' % a.arm)


# ------------------------------------------------------------------ scoring
def measure(ev, draw, C, U, land):
    """{(arm, group): (B,) mean IoU}, the same scene weights for every arm; groups: all land-cover, missing, labelled."""
    W = E.weights(sb.scene_keys(DS, [str(t) for t in ev]), draw)
    grp = dict(all=list(land), miss=list(U), lab=[c for c in land if c not in U])
    I = {k: E.iou(np.einsum('bt,tij->bij', W, v.astype(float))) for k, v in C.items()}
    return {(k, n): np.nanmean(I[k][:, c], 1) for k in C for n, c in grp.items()}


PAIRS = ('D-X', 'D-A', 'X-A', 'S-A', 'P-A', 'D-P', 'D-S')


def score(units, land):
    """units: {arm: {draw: (ev, C, U)}}"""
    R = {}
    for arm, u in units.items():
        M = [measure(ev, d, C, U, land) for d, (ev, C, U) in sorted(u.items())]
        R[arm] = {p: {g: fd.interval([x[p[0], g] - x[p[2], g] for x in M]) for g in ('all', 'miss', 'lab')} for p in PAIRS}
        R[arm]['level'] = {k: {g: float(np.mean([x[k, g][0] for x in M])) for g in ('all', 'miss', 'lab')} for k in KEYS}
    return R


def verdicts(R):
    g = lambda p, k='all': [R[a][p][k] for a in ARMS]  # noqa: E731
    f = lambda v: '; '.join('%s %+.2f [%+.2f, %+.2f], %d of %d' % (a, x['est'], *x['two'], x['pos'], x['n']) for a, x in zip(ARMS, v))  # noqa: E731
    L = [R[a]['level']['D']['all'] for a in ARMS]
    return [('D1', '*', 'deferral repairs: D - X above 0, both', f(g('D-X')), all(v['two'][0] > 0 for v in g('D-X'))),
            ('D2', '*', 'the loss is gone: D - A >= -0.5, both', f(g('D-A')), all(v['est'] >= -.5 for v in g('D-A'))),
            ('D3', '*', 'LoRA with deferral above the zero-label model', f(g('D-A')), g('D-A')[1]['two'][0] > 0),
            ('D4', '', 'labelled classes: D - X >= -1.0, both', f(g('D-X', 'lab')), all(v['est'] >= -1 for v in g('D-X', 'lab'))),
            ('D5', '', 'missing classes: D - A >= -1.0, both', f(g('D-A', 'miss')), all(v['est'] >= -1 for v in g('D-A', 'miss'))),
            ('D6', '', 'LoRA with deferral above the fine-tune with deferral', 'LR %.2f, FT %.2f' % (L[1], L[0]), L[1] > L[0])]


def cmd_card(_):
    land, units, rep = E.split(DS)['land_cover'], {}, {}
    for arm in ARMS:
        for d in fd.NEW:
            z = np.load(OUT / ('%s_d%d.npz' % (arm, d)))
            m = json.loads(str(z['meta']))
            units.setdefault(arm, {})[d] = ([str(t) for t in z['ev']], {k: z[k] for k in KEYS}, m['U'])
            rep.setdefault(arm, []).append(E.miou(z['X'], np.array(land)) - m['rec'])
    bad = [a for a, v in rep.items() if abs(np.mean(v)) > REP_MEAN or max(map(abs, v)) > limit_each(a)]
    line = 'G-rep, X minus the recorded run: ' + '; '.join('%s mean %+.2f (each %s)' % (a, np.mean(v), ' '.join('%+.2f' % x for x in v)) for a, v in rep.items())
    print(line)
    if bad:
        raise SystemExit('⛔ G-rep: %s; nothing is scored before the cause is found' % bad)
    R = score(units, land)
    V = verdicts(R)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / 'five_defer.json').write_text(json.dumps(dict(results=R, rep=rep, verdicts=[dict(id=v[0], ok=bool(v[4])) for v in V]), indent=1))
    L = ['# Deferral on the classes that five DLRSD tiles miss: scorecard', '',
         'Generated by `scripts/five_defer.py card` from `prereg/predict_five_defer.md`. Draws 4-10, two-level intervals (draws and scenes). A zero-label model, P the same with fitted thresholds, X adapted, S mixed scores, D deferral.', '', line + ' ✅', '',
         '| | prediction | measured | verdict |', '|---|---|---|---|']
    L += ['| %s%s | %s | %s | %s |' % (*v[:4], 'holds' if v[4] else 'FAILS') for v in V]
    L += ['', '| model | difference | all land-cover classes | missing classes | labelled classes | each draw (all) |', '|---|---|---|---|---|---|']
    c = lambda v: '%+.2f [%+.2f, %+.2f]' % (v['est'], *v['two'])  # noqa: E731
    L += ['| %s | %s | %s | %s | %s | %s |' % (a, p.replace('-', ' - '), *(c(R[a][p][g]) for g in ('all', 'miss', 'lab')), ' '.join('%+.1f' % x for x in R[a][p]['all']['each'])) for a in ARMS for p in PAIRS]
    L += ['', '| model | arm | all | missing | labelled |', '|---|---|---|---|---|'] + ['| %s | %s | %.2f | %.2f | %.2f |' % (a, k, *(R[a]['level'][k][g] for g in ('all', 'miss', 'lab'))) for a in ARMS for k in KEYS]
    (RES / 'SCORECARD.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[4:]))
    print('CARD DONE')


# ------------------------------------------------------------------ self-test
def selftest(_):
    ok = []

    def check(c, m):
        ok.append(bool(c))
        print('  %s %s' % ('✅' if c else '⛔', m))
    check(missing([np.array([[0, 1], [3, 3]]), np.array([[1, 5]])], 5, [0, 1, 2, 4]) == [1], 'missing classes: no labelled pixel in any tile (one pixel is enough), land-cover only')
    # the five arms against a plain per-pixel loop written from Eq. 4
    rng, U, nc, bg = np.random.default_rng(0), [1, 3], 5, 5
    Lp, Lx, gt = (rng.random((nc, 12, 12)) ** 2).astype(np.float32), (rng.random((nc, 12, 12)) ** 2).astype(np.float32), rng.integers(0, nc + 1, (12, 12))
    t = dict(A=np.full(nc, .3), P=np.array([.2, .3, .4, .3, .5]), X=np.array([.6, .1, .5, .2, .3]), S=np.array([.5, .3, .6, .3, .4]))
    C = decide(Lx, Lp, gt, t, U, bg)
    r16 = lambda v: float(np.float32(np.float16(v)))  # noqa: E731

    def one(s, tau):
        c = max(range(nc), key=lambda q: (s[q], -q))
        return c if int(s[c] * pc.NB) >= round(tau[c] * pc.NB) else bg
    W = {k: np.zeros((nc, nc + 1), int) for k in KEYS}
    for y, x in np.argwhere(gt > 0):
        p, a = [r16(v) for v in Lp[:, y, x]], [r16(v) for v in Lx[:, y, x]]
        mix = [p[c] if c in U else a[c] for c in range(nc)]
        z = dict(A=one(p, t['A']), P=one(p, t['P']), X=one(a, t['X']), S=one(mix, t['S']))
        z['D'] = z['A'] if z['A'] in U else z['S']
        for k in KEYS:
            W[k][gt[y, x] - 1, z[k]] += 1
    check(all(np.array_equal(C[k], W[k]) for k in KEYS), 'all five arms equal a per-pixel loop of Eq. 4')
    check(not np.array_equal(C['D'], C['S']) and not np.array_equal(C['D'], C['A']), 'the example separates deferral from its parts')
    C0 = decide(Lx, Lp, gt, dict(t, S=t['X']), [], bg)
    check(np.array_equal(C0['D'], C0['X']), 'no missing class: deferral is the adapted model')
    # thresholds
    H = [pc.hist_of(L, np.where(np.isin(gt, [2, 4]), 0, gt)) for L in (Lx, zs.mix_rows(Lx, Lp, U), Lp)]
    T = taus(*H, U, bg, .3)
    check(np.allclose(T['S'][U], .3) and np.allclose(T['P'][U], .3) and np.allclose(T['X'], pc.fit(H[0], bg)), 'missing classes keep the published threshold; X is the recorded fit')
    # scorer: X level equals the 5-tile scorecard's own scorer; verdicts on synthetic counts
    land = E.split(DS)['land_cover']
    ev, A = fd.load(DS, 3)
    b = fd.boots(DS, land, ev, 3, dict(FT=A['FT'], P_A=A['P_A']))
    m = measure(ev, 3, dict(X=A['FT'], A=A['P_A']), [0, 1], land)
    check(np.allclose(m['X', 'all'], b['FT']) and np.allclose(m['A', 'all'], b['P_A']), 'the scorer equals the 5-tile scorer, every resample')

    def fake(x, dl, dm):
        """x: adapted on missing classes; dl, dm: deferral on labelled and missing ones (accuracy change against the zero-label model)."""
        un = {}
        for arm in ARMS:
            for d in fd.NEW:
                def conf(lab, mis):
                    g, M = np.random.default_rng([d, 1]), np.zeros((40, 17, 18))
                    for c in range(17):
                        k = g.binomial(1000, .6 + (mis if c < 8 else lab), 40)
                        M[:, c, c], M[:, c, 17] = k, 1000 - k
                    return M
                un.setdefault(arm, {})[d] = (ev[:40], dict(A=conf(0, 0), P=conf(0, 0), X=conf(.04, x), S=conf(dl, x), D=conf(dl + .001 * (arm == 'LR'), dm)), list(range(8)))
        return [v[4] for v in verdicts(score(un, land))]
    check(fake(-.2, .04, 0) == [True] * 6, 'a repair that keeps the labelled gain: all hold')
    check(fake(-.2, -.004, 0)[:4] == [True, True, False, False], 'a repair that gives the labelled gain back: harmless, not useful')
    check(fake(-.2, 0, -.06)[:2] == [True, False], 'half a repair: D1 holds, D2 fails')
    z = fake(-.2, .04, -.2)
    check(z[0] is False or z[1] is False, 'no repair: D1 or D2 fails')
    check(not z[4], 'no repair: D5 fails')
    print('FIVE-DEFER-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    sys.exit(not all(ok))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest='cmd', required=True)
    for n, fn in (('selftest', selftest), ('check', cmd_check), ('card', cmd_card)):
        q.add_parser(n).set_defaults(f=fn)
    r = q.add_parser('run')
    r.add_argument('--arm', choices=ARMS, required=True)
    r.add_argument('--config', required=True)
    r.add_argument('--img-ev', required=True)
    r.add_argument('--draws', default=','.join(map(str, fd.NEW)))
    r.add_argument('--limit', type=int, default=0)
    r.set_defaults(f=cmd_run)
    a = p.parse_args()
    a.f(a)
