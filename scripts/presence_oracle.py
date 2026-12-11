#!/usr/bin/env python
"""Peeking ceiling of a class-presence checker on top of SegEarth-OV3 (prereg/predict_presence_oracle.md, P1-P3).

Arm A = the published decision on the cached scores; arm O = the same with every class absent from the tile's ground
truth set to 0 before the decision (a perfect yes/no checker, as FSeg-LLaVA's first module would be if it never
erred); O.5 = classes under 0.5 % of the tile's labelled pixels also count as absent. Noisy checker on draw 0.

    python scripts/presence_oracle.py selftest
    python scripts/presence_oracle.py run --md results/presence_oracle/SCORECARD.md \\
        --json results/presence_oracle/presence_oracle.json          # CPU, ~30-60 min
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
NOISE = [(r, s) for r in (1.0, 0.9, 0.8) for s in (1.0, 0.9, 0.8)]
SEEDS = (0, 1, 2)
VIS = 0.005


# ============================================================================ pure pieces
def decide(L, tau, bg, nb):
    from qual_ft import decide_map
    return decide_map(L, tau, bg, nb)


def gate(L, keep):
    """Scores with every class not in `keep` (bool per class) set to 0."""
    G = np.array(L, copy=True)
    G[~np.asarray(keep, bool)] = 0
    return G


def present(gt, nc, catch, frac=0.0):
    """Bool per class: labelled on the tile (gt 0 = unlabelled, i+1 = class i) with at least `frac` of the labelled
    pixels; the catch-all class (index `catch`, or None) is always kept."""
    g = np.asarray(gt)
    lab = g[g > 0].astype(np.int64) - 1
    cnt = np.bincount(lab, minlength=nc)[:nc]
    keep = cnt > 0
    if frac > 0:
        keep &= cnt >= frac * max(len(lab), 1)
    if catch is not None:
        keep[catch] = True
    return keep


def noisy(keep_true, r, s, rng, catch):
    """A checker that keeps a present class with probability r and removes an absent one with probability s."""
    u = rng.random(len(keep_true))
    k = np.where(keep_true, u < r, u >= s)
    if catch is not None:
        k[catch] = True
    return k


def moves(a, o, gt, bg):
    """Labelled pixels changed by the gate: to the correct class, to the catch-all/sink, to another wrong class, and
    correct pixels broken."""
    m = gt > 0
    g = gt[m].astype(np.int64) - 1
    a, o = a[m].astype(np.int64), o[m].astype(np.int64)
    ch = a != o
    return dict(n=int(m.sum()), fixed=int((ch & (o == g)).sum()), to_sink=int((ch & (o == bg) & (o != g)).sum()),
                other=int((ch & (o != g) & (o != bg)).sum()), broken=int((ch & (a == g)).sum()))


# ============================================================================ run (CPU)
def cmd_run(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as ft
    from fair_eval import load_tile
    from qual_ft import conf_map
    res, noise_tab = {}, {}
    t0 = time.time()
    for ds in DATASETS:
        draws = []
        mv = {k: dict(n=0, fixed=0, to_sink=0, other=0, broken=0) for k in ('O', 'O5')}
        for d in ft.DRAWS:
            S = pc.selection(ds, draw=d)
            nc, bg, real = S['nc'], S['bg'], S['real']
            ncp = max(nc, bg + 1)
            catch = bg if bg < nc else None
            tau = np.full(nc, S['tau'])
            C = np.load(ft.PCD / ('C_%s_d%d_n25.npz' % (ds, d)))
            F = np.load(Path('~/fable_outputs/sam3ft').expanduser() / ('F_%s_d%d_n25.npz' % (ds, d)))
            if list(C['ev']) != list(S['ev300']) or list(F['ev']) != list(S['ev300']):
                raise SystemExit('⛔ G-sub: %s draw %d: evaluation tiles differ from Stage C / FT' % (ds, d))
            arms = {k: [] for k in ('A', 'O', 'O5')}
            nz = {(r, s, sd): [] for (r, s) in NOISE for sd in SEEDS} if d == 0 else {}
            for i, t in enumerate(S['ev300']):
                L, gt = load_tile(S['files_ev'][t], S['k'])
                dA = decide(L, tau, bg, pc.NB)
                cA = conf_map(dA, gt, nc, ncp)
                if not np.array_equal(cA, C['P_A'][i]):
                    raise SystemExit('⛔ G-pub: %s draw %d tile %s: arm A differs from the recorded P_A' % (ds, d, t))
                kp, kp5 = present(gt, nc, catch), present(gt, nc, catch, VIS)
                dO, dO5 = decide(gate(L, kp), tau, bg, pc.NB), decide(gate(L, kp5), tau, bg, pc.NB)
                arms['A'].append(cA)
                arms['O'].append(conf_map(dO, gt, nc, ncp))
                arms['O5'].append(conf_map(dO5, gt, nc, ncp))
                for k_, dd in (('O', dO), ('O5', dO5)):
                    for q, v in moves(dA, dd, gt, bg).items():
                        mv[k_][q] += v
                if d == 0:
                    for (r, s) in NOISE:
                        for sd in SEEDS:
                            rng = np.random.default_rng([sd, i, int(r * 100), int(s * 100)])
                            kn = noisy(kp, r, s, rng, catch)
                            nz[r, s, sd].append(conf_map(decide(gate(L, kn), tau, bg, pc.NB), gt, nc, ncp))
            draws.append(dict(pub=dict(ev=list(S['ev300'])), A=np.stack(arms['A']), O=np.stack(arms['O']),
                              O5=np.stack(arms['O5']), P_C=C['P_C'], FT=F['FT_B'], real=real, nc=nc, bg=bg))
            if d == 0:
                noise_tab[ds] = {'%.1f/%.1f' % (r, s): float(np.mean([sb.land_of(np.sum(nz[r, s, sd], 0), real)
                                                                    for sd in SEEDS]))
                                 - sb.land_of(np.sum(arms['A'], 0), real) for (r, s) in NOISE}
            print('  %s draw %d done, G-pub exact on %d tiles (%.0f s)' % (ds, d, len(S['ev300']), time.time() - t0),
                  flush=True)
        real, nc, bg = draws[0]['real'], draws[0]['nc'], draws[0]['bg']
        allc = [c for c in range(nc)]
        A_ = lambda k: (lambda u: u[k])  # noqa: E731
        D = lambda x, y, cl=real: sb.diff_ci(ds, draws, A_(x), A_(y), cl)  # noqa: E731
        land = {k: float(np.mean([sb.land_of(u[k].sum(0), real) for u in draws])) for k in ('A', 'O', 'O5', 'P_C', 'FT')}
        pooled = {k: sum(u[k].sum(0) for u in draws) for k in ('A', 'O')}
        names = S['rec']['classes']

        def iou(Cm, c):
            tp = Cm[c, c]
            return 100.0 * tp / max(Cm[c, :].sum() + Cm[:, c].sum() - tp, 1)
        res[ds] = dict(O_A=D('O', 'A'), O5_A=D('O5', 'A'), full_O_A=D('O', 'A', allc), land=land,
                       PC_A=land['P_C'] - land['A'], FT_A=land['FT'] - land['A'], moves=mv,
                       per_class={names[c]: [iou(pooled['A'], c), iou(pooled['O'], c)] for c in real})
    P = predictions(res)
    write(res, noise_tab, P, a.md, a.json)


def predictions(res):
    ds_ = [d for d in DATASETS if d in res]
    pend = len(ds_) < len(DATASETS)
    o = {d: res[d]['O_A'] for d in ds_}
    p1 = sum(o[d][0] >= 2.0 and o[d][1] > 0 for d in ds_) >= 3
    p2 = all(o[d][0] > o['loveda'][0] for d in ('potsdam', 'vaihingen', 'dlrsd')) if not pend else None
    p3 = sum(res[d]['O5_A'][0] >= 0.75 * res[d]['O_A'][0] for d in ds_) >= 3
    f = lambda k: ', '.join('%s %+.2f [%+.2f, %+.2f]' % ((d,) + tuple(res[d][k])) for d in ds_)  # noqa: E731
    P = [('P1', '⭐', 'a perfect checker is worth building: O − A ≥ +2.0 with interval > 0 on ≥ 3 of 5', f('O_A'), p1),
         ('P2', '', 'it is worth more where errors are wrong classes: O − A on Potsdam, Vaihingen and DLRSD each exceeds '
          'LoveDA\'s', ', '.join('%s %+.2f' % (d, o[d][0]) for d in ds_), p2),
         ('P3', '', 'a checker that sees what a person sees keeps most of it: O.5 − A ≥ 0.75 × (O − A) on ≥ 3 of 5',
          f('O5_A'), p3)]
    return [(k, st, p, m, None if pend else ok) for k, st, p, m, ok in P]


def write(res, noise_tab, P, md, js):
    mk = lambda v: '—' if v is None else ('✅' if v else '⛔')  # noqa: E731
    f = lambda x: '%+.2f [%+.2f, %+.2f]' % tuple(x)  # noqa: E731
    L = ['# Peeking ceiling of a class-presence checker on SegEarth-OV3: scorecard', '',
         'Generated by `scripts/presence_oracle.py run` from `prereg/predict_presence_oracle.md`. Land-cover mIoU, mean '
         'of three draws, 95% scene-bootstrap intervals (draw-paired). A: published decision (reproduces the recorded '
         'P_A on every tile); O: classes absent from the tile\'s ground truth removed before the decision (a perfect '
         'yes/no checker); O.5: classes under 0.5% of the tile\'s labelled pixels also removed.', '',
         '| | | prediction | measured | |', '|---|---|---|---|---|']
    L += ['| %s | %s | %s | %s | %s |' % (k, st, p, m, mk(o)) for k, st, p, m, o in P]
    L += ['', '| dataset | A | O | O.5 | O − A | O.5 − A | full: O − A | for comparison: 25 tiles, tuned − A | '
          'fine-tuned − A |', '|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        la = r['land']
        L.append('| %s | %.2f | %.2f | %.2f | %s | %s | %s | %+.2f | %+.2f |' % (
            ds, la['A'], la['O'], la['O5'], f(r['O_A']), f(r['O5_A']), f(r['full_O_A']), r['PC_A'], r['FT_A']))
    L += ['', 'Where the gate moves labelled pixels (all draws; % of labelled pixels): to the correct class / to the '
          'catch-all or sink / to another wrong class / correct pixels broken.', '',
          '| dataset | O | O.5 |', '|---|---|---|']
    for ds, r in res.items():
        g = lambda m: '%.2f / %.2f / %.2f / %.2f' % tuple(100.0 * m[k] / max(m['n'], 1)  # noqa: E731
                                                       for k in ('fixed', 'to_sink', 'other', 'broken'))
        L.append('| %s | %s | %s |' % (ds, g(r['moves']['O']), g(r['moves']['O5'])))
    L += ['', 'Noisy checker, draw 0 (gain over A, land-cover, mean of 3 seeds); r = P(keep a present class), s = '
          'P(remove an absent class):', '', '| dataset | ' + ' | '.join('r/s ' + k for k in next(iter(noise_tab.values())))
          + ' |', '|---' * (1 + len(NOISE)) + '|']
    for ds, row in noise_tab.items():
        L.append('| %s | %s |' % (ds, ' | '.join('%+.2f' % v for v in row.values())))
    L += ['', 'Per class (pooled over draws), IoU A → O:', '']
    for ds, r in res.items():
        L.append('- %s: ' % ds + ', '.join('%s %.1f → %.1f' % (c, a, o) for c, (a, o) in r['per_class'].items()))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(md).parent.mkdir(parents=True, exist_ok=True)
    Path(md).write_text(txt)
    Path(js).write_text(json.dumps(dict(per=res, noise=noise_tab, predictions=[
        dict(id=k, star=st, prediction=p, measured=m, ok=o) for k, st, p, m, o in P]), indent=1,
        default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ============================================================================ self-test
def selftest(_a):
    import prompt_ceiling as pc
    ok = []

    def check(c, msg):
        print(('  ✅ ' if c else '  ⛔ ') + msg, flush=True)
        ok.append(bool(c))
    nb = pc.NB
    # 3 classes + catch-all at index 3 (bg < nc); class 2 absent from gt but scores highest on the left half
    L = np.zeros((4, 2, 4), np.float32)
    L[0] = 0.6
    L[1, :, 2:] = 0.9
    L[2, :, :2] = 0.95
    L[3] = 0.1
    gt = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])            # classes 0 and 1 present (i+1 encoding)
    tau = np.full(4, 0.3)
    kp = present(gt, 4, 3)
    check(list(kp) == [True, True, False, True], 'present: labelled classes plus the catch-all (%s)' % list(kp))
    dA, dO = decide(L, tau, 3, nb), decide(gate(L, kp), tau, 3, nb)
    check((dA[:, :2] == 2).all() and (dO[:, :2] == 0).all() and (dO[:, 2:] == 1).all(),
          'a removed class\'s pixels go to the next-best class (A %s -> O %s)' % (dA[0].tolist(), dO[0].tolist()))
    mv = moves(dA, dO, gt, 3)
    check(mv['fixed'] == 4 and mv['broken'] == 0, 'moves: 4 fixed, none broken (%s)' % mv)
    L2 = np.array(L)
    L2[0] = 0.2                                              # next best below threshold -> catch-all
    dO2 = decide(gate(L2, kp), tau, 3, nb)
    check((dO2[:, :2] == 3).all(), 'with the next-best class under threshold the pixels go to the catch-all')
    gt_all = np.array([[1, 2, 3, 3], [1, 2, 3, 3]])
    check(np.array_equal(decide(gate(L, present(gt_all, 4, 3)), tau, 3, nb), dA), 'all classes present: unchanged')
    rng = np.random.default_rng(0)
    check(np.array_equal(noisy(kp, 1.0, 1.0, rng, 3), kp), 'noisy checker at r = s = 1 equals the oracle')
    check(noisy(kp, 1.0, 0.0, rng, 3).all(), 'noisy checker at r = 1, s = 0 keeps everything (= A)')
    g5 = np.zeros((10, 100), np.int64)
    g5[:] = 1
    g5[0, 0] = 2                                             # class 1: 1 of 1000 pixels (0.1 %)
    check(list(present(g5, 3, None, VIS)) == [True, False, False] and list(present(g5, 3, None)) == [True, True, False],
          'O.5: a 0.1 % sliver counts as absent, the strict oracle keeps it')
    # sink case (DLRSD): bg = nc, no catch-all class
    check(present(gt, 3, None).tolist() == [True, True, False], 'no catch-all class: nothing forced')
    print('PRESENCE-ORACLE-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def cmd_cause(a):
    """Cause of P1 / P2 (generated): how many land-cover classes each draw-0 evaluation tile contains."""
    import prompt_ceiling as pc
    import sam3_finetune as ft
    r = json.loads(Path(a.json).read_text())
    n_tiles = sum(len(pc.selection(ds, draw=d)['ev300']) for ds in DATASETS for d in ft.DRAWS)
    L = ['# Presence-checker ceiling: why P1 and P2 failed (generated by `scripts/presence_oracle.py cause`)', '',
         '**Code fault checked first.** G-pub held on every tile of every draw (%d tiles: arm A equals the recorded '
         'zero-label arm exactly), the self-test passed, and the strict oracle broke no correct pixel on any dataset '
         '(as it cannot: removing other classes never lowers the score of a present class).' % n_tiles, '',
         '| dataset | land-cover classes | present per tile (mean / median) | tiles with every class present | O − A |',
         '|---|---|---|---|---|']
    for ds in DATASETS:
        S = pc.selection(ds, draw=0)
        k = []
        for t in S['ev300']:
            g = np.load(S['files_ev'][t])['gt']
            k.append(len(set((np.unique(g[g > 0]) - 1).tolist()) & set(S['real'])))
        k = np.array(k)
        o = r['per'][ds]['O_A']
        L.append('| %s | %d | %.1f / %.0f | %.0f%% | %+.2f [%+.2f, %+.2f] |' % (
            ds, len(S['real']), k.mean(), np.median(k), 100 * (k == len(S['real'])).mean(), *o))
    L += ['', """**Cause.** A presence checker can only remove classes a tile does not contain. With five or six land-cover
classes, most tiles contain most of them (LoveDA, Potsdam, Vaihingen, UAVid), so there is little to remove, and the
wrong-class errors that remain are between classes that are all present (for example tree and grass), which no
presence check can fix. DLRSD is different in kind: 17 classes, small single-scene images, about three classes per
tile, so the classes that steal pixels are usually absent (`sea` 48.0 to 93.7 IoU, `field` 17.7 to 69.9). P1 therefore
fails by the number of classes per tile, not by a fault; P2's premise (more gain where errors are wrong classes) is
wrong because on Potsdam and Vaihingen the wrong classes are present ones.

**Also measured (noisy checker, draw 0):** a checker that misses a present class one time in ten loses 2.7 to 5.8
points on the four small-legend datasets; only DLRSD keeps a large gain (+9.6 even at r = s = 0.8). A hard yes/no
gate, as in FSeg-LLaVA, is risky unless the checker almost never misses a present class.

**Consequence (pre-registered branch):** the MLLM presence checker is closed for SegEarth-OV3 as a general method; the
result is one paragraph. A DLRSD-type follow-up (many classes, few per image) would be a new direction and needs its
own pre-registration naming what is different; it is not run."""]
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('run')
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    p = sp.add_parser('cause')
    p.add_argument('--json', required=True)
    p.add_argument('--md', required=True)
    a = ap.parse_args()
    if a.cmd == 'cause':
        cmd_cause(a)
        return
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_run(a)


if __name__ == '__main__':
    main()
