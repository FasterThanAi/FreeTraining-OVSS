"""Synthetic checks of the tool (CPU, under a minute). `python -m eqcal selftest`."""
import itertools
import tempfile
from pathlib import Path

import numpy as np

from . import core, stats
from .tiles import save_tile, save_meta, TileSet
from .protocol import run
from .compare import compare

OK = []


def check(cond, msg):
    print(('  ✅ ' if cond else '  ⛔ ') + msg)
    OK.append(bool(cond))


def synth_tiles(d, n_scenes=8, per=10, nc=4, size=24, under=3, scene_sd=0.0, seed=0, sink=False,
                tau=0.5, name='m', strength=2.0):
    """Tiles named <scene>_<k>; class `under` is under-scored so lever 1 has something to do."""
    rng = np.random.default_rng(seed)
    classes = ['background', 'a', 'b', 'c', 'd', 'e'][:nc] if not sink else ['a', 'b', 'c', 'd', 'e', 'f'][:nc]
    for s in range(n_scenes):
        eff = rng.normal(0, scene_sd)                       # a scene-level shift shared by its tiles
        base = np.random.default_rng(1000 + s)
        for k in range(per):
            r = np.random.default_rng(10_000 * (s + 1) + k)
            gt = base.integers(0, nc, (size, size)) if k == 0 else r.integers(0, nc, (size, size))
            onehot = np.eye(nc)[gt].transpose(2, 0, 1)
            raw = (strength + eff) * onehot + r.normal(0, 1, (nc, size, size))
            raw[under] *= 0.5
            e = np.exp(2 * raw)
            p = e / e.sum(0)
            gt = gt.copy()
            gt[:2, :2] = 255
            save_tile(d, f'{s:02d}_{k:03d}', p, gt)
    save_meta(d, classes, tau, None if sink else 'background', method=name, dataset='synthetic')
    return classes


def main():
    print('eqcal selftest')
    # 1. the per-class threshold fit is exact (objective separates with the argmax fixed)
    rng = np.random.default_rng(0)
    nb = 20
    H = rng.integers(0, 50, (3, 3, nb))
    best = max((core.objective(core.confusion_at(H, [0, t1 / nb, t2 / nb], 0, nb), 0, 'real'), t1, t2)
               for t1, t2 in itertools.product(range(nb + 1), repeat=2))
    t = core.fit_tau(H, 0, nb, rounds=1)
    got = core.objective(core.confusion_at(H, t, 0, nb), 0, 'real')
    check(abs(got - best[0]) < 1e-9, f'per-class τ fit equals brute force ({got:.4f} vs {best[0]:.4f})')
    # 2. pixel-level decision == histogram confusion
    S = rng.random((5000, 4)).astype(np.float32)
    G = rng.integers(1, 5, 5000)
    taus = np.array([0.5, 0.2, 0.6, 0.35])
    p = S.argmax(1)
    d = core.decide(p, S[np.arange(len(p)), p], core.edges_of(taus), 0)
    Cpx = np.zeros((4, 4), np.int64)
    np.add.at(Cpx, (G - 1, d), 1)
    check(np.array_equal(Cpx, core.confusion_at(core.hist_at(S, G, np.ones(4), 4), taus, 0)),
          'pixel rule and histogram confusion agree exactly')
    # 3. t quantiles
    check(abs(stats.t_ppf(0.975, 6) - 2.4469) < 1e-3 and abs(stats.t_ppf(0.975, 16) - 2.1199) < 1e-3,
          f't quantiles: {stats.t_ppf(0.975, 6):.4f} (2.4469), {stats.t_ppf(0.975, 16):.4f} (2.1199)')
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 4. end to end with a catch-all; scene draws; lever 1 repairs the under-scored class
        synth_tiles(td / 'm1', scene_sd=0.0)
        r1, a1 = run(TileSet(td / 'm1'), calib=30, seeds=[0, 1], scene_re=r'^(\d+)_', subsample=2000,
                     w_steps=5, log=lambda *_: None)
        gB = np.mean([s['B_land'] - s['A_land'] for s in r1['seeds']])
        check(gB > 0.5, f'lever 1 repairs an under-scored class: B − A = {gB:+.2f}')
        ev0 = set(a1['tiles'][a1['inev'][0]])
        sc_ev = {n.split('_')[0] for n in ev0}
        sc_rest = {n.split('_')[0] for n in r1['tiles'] if n not in ev0}
        check(ev0 and not (sc_ev & sc_rest), f'scene-disjoint: {len(sc_ev)} evaluation scenes, none of them '
              f'among the {len(sc_rest)} calibration scenes')
        # 5. scene dependence shows in the design effect
        synth_tiles(td / 'm2', scene_sd=1.5, seed=3)
        r2, _ = run(TileSet(td / 'm2'), calib=30, seeds=[0], scene_re=r'^(\d+)_', subsample=2000,
                    w_steps=5, log=lambda *_: None)
        check(r2['stats']['deff'] > r1['stats']['deff'],
              f"scene effects raise the design effect ({r1['stats']['deff']:.2f} → {r2['stats']['deff']:.2f})")
        # 6. a dataset with no catch-all (unscored sink)
        synth_tiles(td / 'm3', sink=True, under=2, tau=0.3)
        r3, _ = run(TileSet(td / 'm3'), calib=30, seeds=[0], subsample=2000, w_steps=5, log=lambda *_: None)
        check(r3['sink'] and r3['bg'] == 4 and np.isfinite(r3['seeds'][0]['C_land']),
              'unscored sink: runs, discards count against the true class only')
        # 7. compare: identical draws pair; different draws are refused
        synth_tiles(td / 'm4', strength=1.2, name='weak')
        r4, a4 = run(TileSet(td / 'm4'), calib=30, seeds=[0, 1], scene_re=r'^(\d+)_', subsample=2000,
                     w_steps=5, log=lambda *_: None)
        import json
        for nm, (r, a) in (('m1', (r1, a1)), ('m4', (r4, a4))):
            r = dict(r, name=nm)
            (td / f'{nm}.json').write_text(json.dumps(r))
            np.savez(td / f'{nm}.npz', **a)
        c = compare([td / 'm1.json', td / 'm4.json'])
        check(c['pairs'] and c['pairs'][0]['A'] > 0, f"compare pairs on identical draws (Δ A {c['pairs'][0]['A']:+.2f})")
        r5 = dict(r4, name='m5')
        r5['seeds'] = [dict(s, cal_digest='x') for s in r4['seeds']]
        (td / 'm5.json').write_text(json.dumps(r5))
        np.savez(td / 'm5.npz', **a4)
        try:
            compare([td / 'm1.json', td / 'm5.json'])
            check(False, 'compare refuses different draws')
        except SystemExit:
            check(True, 'compare refuses different calibration draws')
    print('EQCAL-SELFTEST', 'PASS' if all(OK) else 'FAIL')
    return 0 if all(OK) else 1
