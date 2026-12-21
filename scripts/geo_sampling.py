#!/usr/bin/env python
"""Concentrated versus dispersed labelled tiles on Vaihingen (prereg/predict_geo_sampling.md, G1-G4).

Budget 24 tiles (only one Vaihingen training area holds 25). Selections, fixed by seeded rules before any run:
  concentrated: the 24 tiles of one training area; 4 source areas drawn from the 8 areas with >= 24 tiles
  dispersed:    24 tiles over all 16 training areas (one per area, one more in 8 areas); 4 repetitions
Evaluation: draw 0's 300 validation tiles (17 validation areas). Arms: P_A (published), P_C (scales + thresholds on
the selection, CPU, this script), FS (published scores fused with networks on the selection's halves), FT, LR.

    python scripts/geo_sampling.py selftest
    python scripts/geo_sampling.py select --out ~/fable_outputs/geo      (writes one subset file per selection)
    python scripts/geo_sampling.py tuned  --out ~/fable_outputs/geo      (P_C on cached scores, CPU)
    python scripts/geo_sampling.py card   --out ~/fable_outputs/geo --md results/geo/SCORECARD.md --json ...
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS, DRAW, N_UNIT, BUDGET = 'vaihingen', 0, 25, 24
SEED = 20261217
N_SRC, N_REP, SUB = 4, 4, 40000


def area_of(t):
    return re.match(r'(area\d+)_', t).group(1)


def area_num(a):
    return int(a[4:])


def selections(pool):
    """pool: all training tiles. Returns {name: sorted tiles} by the fixed rules."""
    by = {}
    for t in sorted(pool):
        by.setdefault(area_of(t), []).append(t)
    areas = sorted(by, key=area_num)
    elig = [a for a in areas if len(by[a]) >= BUDGET]
    src = sorted(np.random.default_rng([SEED, 1]).choice(elig, N_SRC, replace=False).tolist(), key=area_num)
    out = {}
    for a in src:
        tl = by[a]
        pick = tl if len(tl) == BUDGET else np.random.default_rng([SEED, 2, area_num(a)]).choice(tl, BUDGET, replace=False).tolist()
        out['conc_%s' % a] = sorted(pick)
    for r in range(N_REP):
        rng = np.random.default_rng([SEED, 3, r])
        first = {a: rng.choice(by[a]) for a in areas}
        extra_areas = rng.choice(areas, BUDGET - len(areas), replace=False)
        pick = list(first.values())
        for a in sorted(extra_areas, key=area_num):
            rest = [t for t in by[a] if t != first[a]]
            pick.append(rng.choice(rest))
        out['disp_r%d' % r] = sorted(str(x) for x in pick)
    for k, v in out.items():
        if len(v) != BUDGET or len(set(v)) != BUDGET:
            raise SystemExit('⛔ selection %s has %d tiles' % (k, len(v)))
    return out


def subset_file(out, name):
    return Path(out) / 'subsets' / ('%s.json' % name)


def cmd_select(a):
    import prompt_ceiling as pc
    out = Path(a.out).expanduser()
    S = pc.selection(DS, draw=DRAW)
    sel = selections(S['files_cal'])
    (out / 'subsets').mkdir(parents=True, exist_ok=True)
    for k, v in sel.items():
        subset_file(out, k).write_text(json.dumps({'%s|%d|%d' % (DS, DRAW, N_UNIT): v}, indent=0))
        print('SELECT %s: %d tiles, areas %s' % (k, len(v), sorted({area_of(t) for t in v}, key=area_num)))
    (out / 'selections.json').write_text(json.dumps(sel, indent=1))


def fit_tuned(S, tiles, load_tile):
    """Scales + thresholds on the selection (Stage B's fit: fit_scale on 40,000 labelled pixels per tile, then the
    thresholds), with a per-tile seeded sample (the selection's own; the recorded union sample does not cover every
    tile). Returns (w, tau)."""
    import prompt_stageb as sb
    from argmax_reorder import fit_scale, hist_at
    import prompt_ceiling as pc
    kc = S['k'] if not S['sep'] else int(S['rec']['grid_stride']) // __import__('fair_eval').cache_stride(S['cal_cache'])
    rows, labs = [], []
    for i, s in enumerate(sorted(tiles)):
        L, gt = load_tile(S['files_cal'][s], kc)
        m = gt > 0
        if not m.any():
            continue
        flat, g = L[:, m].T, gt[m]
        sel = np.random.default_rng([SEED, 4, i]).choice(len(g), SUB, replace=len(g) < SUB)
        rows.append(flat[sel])
        labs.append(g[sel])
    Sx, Gx = np.concatenate(rows), np.concatenate(labs)
    grid = np.exp(np.linspace(np.log(sb.W_MIN), np.log(sb.W_MAX), sb.W_STEPS))
    w, _ = fit_scale(Sx, Gx, S['bg'], S['nc'], pc.NB, grid, 'real', sb.ROUNDS, sb.ROUNDS, verbose=False)
    tau = pc.fit(hist_at(Sx, Gx, w, S['nc'], pc.NB), S['bg'])
    return w, tau


def cmd_tuned(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    from fair_eval import load_tile
    out = Path(a.out).expanduser()
    S = pc.selection(DS, draw=DRAW)
    sel = json.loads((out / 'selections.json').read_text())
    Lev = {s: load_tile(S['files_ev'][s], S['k']) for s in S['ev300']}
    for k, tiles in sel.items():
        f = out / ('PC_%s.npz' % k)
        if f.exists():
            continue
        w, tau = fit_tuned(S, tiles, load_tile)
        C = np.stack([sb.conf_of(pc.hist_of(*Lev[s], w), tau, S['bg']) for s in S['ev300']])
        np.savez_compressed(f, ev=np.array(S['ev300']), P_C=C, w=w, tau=tau)
        print('TUNED %s: land-cover %.2f' % (k, sb.land_of(C.sum(0), S['real'])))
    print('TUNED DONE')


def load_arms(out, name, pub_dir):
    """{arm: (300, nc, ncp)} for one selection, ev order checked."""
    out = Path(out)
    d = out / name
    files = dict(P_A=(Path(pub_dir) / ('pub_%s_d%d.npz' % (DS, DRAW)), 'P_A'), P_C=(out / ('PC_%s.npz' % name), 'P_C'),
                 FS=(d / 'fs' / ('FTS_%s_d%d_n25.npz' % (DS, DRAW)), 'FSr'), FT=(d / 'ft' / ('F_%s_d%d_n25.npz' % (DS, DRAW)), 'FT_B'),
                 LR=(d / 'lr' / ('F_%s_d%d_L25.npz' % (DS, DRAW)), 'FT_B'))
    arms, ev = {}, None
    for arm, (f, key) in files.items():
        if not f.is_file():
            return None, None
        z = np.load(f)
        e = [str(x) for x in z['ev']]
        ev = ev or e
        if e != ev:
            raise SystemExit('⛔ G-ev: %s %s' % (name, arm))
        arms[arm] = np.asarray(z[key])
    return arms, ev


def analyse(sel_arms, ev, real, W, rng_seed=7):
    """Delta_sampling per arm: mean(dispersed) - mean(concentrated) of land-cover mIoU; interval over evaluation scenes
    (rows of W, the same for every arm) and selections resampled within each group."""
    import prompt_stageb as sb
    conc = sorted(k for k in sel_arms if k.startswith('conc_'))
    disp = sorted(k for k in sel_arms if k.startswith('disp_'))
    nb = W.shape[0]
    rng = np.random.default_rng(rng_seed)
    pick_c = np.vstack([np.arange(len(conc))[None], rng.integers(0, len(conc), (nb - 1, len(conc)))])
    pick_d = np.vstack([np.arange(len(disp))[None], rng.integers(0, len(disp), (nb - 1, len(disp)))])

    def vals(arm, k):
        Cw = np.einsum('bt,tij->bij', W, sel_arms[k][arm].astype(float))
        return np.array([sb.land_of(Cw[b], real) for b in range(nb)])
    res = {}
    arms = [a for a in ('P_C', 'FS', 'FT', 'LR') if all(a in sel_arms[k] for k in sel_arms)]
    V = {arm: {k: vals(arm, k) for k in sel_arms} for arm in arms}
    pa = vals('P_A', conc[0])
    for arm in arms:
        vc = np.stack([V[arm][k] for k in conc], 1)
        vd = np.stack([V[arm][k] for k in disp], 1)
        delta = np.take_along_axis(vd, pick_d, 1).mean(1) - np.take_along_axis(vc, pick_c, 1).mean(1)
        res[arm] = dict(delta=[float(delta[0]), float(np.percentile(delta[1:], 2.5)), float(np.percentile(delta[1:], 97.5))],
                        conc={k: float(V[arm][k][0]) for k in conc}, disp={k: float(V[arm][k][0]) for k in disp},
                        conc_PA={k: [float((V[arm][k] - pa)[0]), float(np.percentile((V[arm][k] - pa)[1:], 2.5)),
                                     float(np.percentile((V[arm][k] - pa)[1:], 97.5))] for k in conc})
        res[arm]['_delta_boot'] = delta
    for x, y in (('FT', 'P_C'), ('LR', 'P_C')):
        if x in res and y in res:
            dd = res[x]['_delta_boot'] - res[y]['_delta_boot']
            res['%s_minus_%s' % (x, y)] = [float(dd[0]), float(np.percentile(dd[1:], 2.5)), float(np.percentile(dd[1:], 97.5))]
    for arm in arms:
        res[arm].pop('_delta_boot')
    res['P_A'] = float(pa[0])
    return res


def cmd_card(a):
    import prompt_ceiling as pc
    import prompt_stageb as sb
    import sam3_finetune as ft
    from fair_eval import load_tile
    out = Path(a.out).expanduser()
    S = pc.selection(DS, draw=DRAW)
    sel = json.loads((out / 'selections.json').read_text())
    sel_arms, ev = {}, None
    for k in sel:
        arms, e = load_arms(out, k, ft.PBD)
        if arms is None:
            print('  %s: incomplete' % k)
            continue
        ev = ev or e
        if e != ev or ev != list(S['ev300']):
            raise SystemExit('⛔ G-ev: %s' % k)
        sel_arms[k] = arms
    full = len(sel_arms) == len(sel)
    res = {}
    if full:
        W = sb.boot_weights(sb.scene_keys(DS, ev), sb.DRAWS[DRAW])
        res = analyse(sel_arms, ev, S['real'], W)
    # coverage of each selection: labelled pixels and classes present
    cov = {}
    kc = int(S['rec']['grid_stride']) // __import__('fair_eval').cache_stride(S['cal_cache']) if S['sep'] else S['k']
    for k, tiles in sel.items():
        cnt = np.zeros(S['nc'], np.int64)
        for s in tiles:
            _, gt = load_tile(S['files_cal'][s], kc)
            cnt += np.bincount(gt[gt > 0].astype(np.int64) - 1, minlength=S['nc'])[:S['nc']]
        cov[k] = dict(pixels=int(cnt.sum()), classes=int((cnt > 0).sum()), per_class=cnt.tolist())
    ok = lambda v: v[1] > 0  # noqa: E731
    P = [('G1', '⭐', 'FT: dispersed − concentrated > 0 with interval > 0', ok(res['FT']['delta']) if full else None),
         ('G2', '', 'the sampling effect is larger for FT than for thresholds + scales (interval of the difference > 0)',
          ok(res['FT_minus_P_C']) if full else None),
         ('G3', '', 'concentrated FT beats the published reference (interval > 0) for ≥ 3 of 4 source areas',
          sum(v[1] > 0 for v in res['FT']['conc_PA'].values()) >= 3 if full else None),
         ('G4', '', 'LR: dispersed − concentrated > 0 with interval > 0', ok(res['LR']['delta']) if full else None)]
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)  # noqa: E731
    L = ['# Concentrated versus dispersed labelled tiles (Vaihingen, 24 tiles) — scorecard', '',
         'Generated by `scripts/geo_sampling.py card` from `prereg/predict_geo_sampling.md`. Land-cover mIoU on draw 0\'s '
         '300 validation tiles; intervals over validation areas and selections (resampled within each group).', '',
         '| | | prediction | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, s_, p, mk(o)) for k, s_, p, o in P]
    if full:
        L += ['', 'Published reference P_A %.2f.' % res['P_A'], '', '| arm | dispersed − concentrated | ' +
              ' | '.join(sorted(sel)) + ' |', '|---|---|' + '---|' * len(sel)]
        for arm in ('P_C', 'FS', 'FT', 'LR'):
            if arm in res:
                vals = {**res[arm]['conc'], **res[arm]['disp']}
                L.append('| %s | %s | %s |' % (arm, f(res[arm]['delta']), ' | '.join('%.2f' % vals[k] for k in sorted(sel))))
        L += ['', 'FT − P_C sampling effect: %s; LR − P_C: %s' % (f(res['FT_minus_P_C']), f(res.get('LR_minus_P_C', [np.nan] * 3)))]
    L += ['', '## Coverage of each selection', '', '| selection | labelled pixels (score grid) | classes present |', '|---|---|---|']
    L += ['| %s | %d | %d of %d |' % (k, v['pixels'], v['classes'], S['nc']) for k, v in sorted(cov.items())]
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(per=res, coverage=cov, predictions=[dict(id=k, star=s_, prediction=p, ok=o)
                                                                                 for k, s_, p, o in P]), indent=1))


def selftest(_a):
    import os
    import tempfile
    import prompt_stageb as sb
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    sizes = {1: 24, 3: 24, 11: 24, 13: 30, 15: 24, 26: 24, 28: 24, 30: 24, 5: 20, 7: 20, 21: 20, 23: 20, 32: 20, 37: 16,
             17: 15, 34: 15}
    pool = ['area%d_%d_x' % (a, i) for a, n in sizes.items() for i in range(n)]
    s1, s2 = selections(pool), selections(list(reversed(pool)))
    check(s1 == s2, 'selections are deterministic and independent of pool order')
    conc = [k for k in s1 if k.startswith('conc_')]
    disp = [k for k in s1 if k.startswith('disp_')]
    check(len(conc) == 4 and all(len({area_of(t) for t in s1[k]}) == 1 for k in conc), 'concentrated: 4 selections, one area each')
    check(all(sizes[area_num(area_of(s1[k][0]))] >= 24 for k in conc), 'concentrated source areas hold >= 24 tiles')
    check(len(disp) == 4 and all(len({area_of(t) for t in s1[k]}) == 16 for k in disp), 'dispersed: all 16 areas in each')
    check(all(len(v) == 24 and len(set(v)) == 24 for v in s1.values()), 'every selection has 24 distinct tiles')
    # the override in prompt_stageb (G-override)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / 's.json'
        f.write_text(json.dumps({'vaihingen|0|25': s1[conc[0]]}))
        S = dict(ds='vaihingen', draw=0, files_cal={t: None for t in pool}, cal=pool[:200])
        old = sb.SUBSET_FILE
        sb.SUBSET_FILE = str(f)
        try:
            check(sb.cal_subset(S, 25) == sorted(s1[conc[0]]), 'override returns the selection for its key')
            check(sb.cal_subset(S, 5) == sorted(np.random.default_rng([sb.SEED, 0, 7]).permutation(sorted(S['cal'])).tolist()[:5]),
                  'other budgets keep the recorded rule')
            f.write_text(json.dumps({'vaihingen|0|25': ['missing_tile']}))
            try:
                sb.cal_subset(S, 25)
                check(False, 'G-override stops on a tile outside the pool')
            except SystemExit:
                check(True, 'G-override stops on a tile outside the pool')
        finally:
            sb.SUBSET_FILE = old
        check(sb.subset_override(S, 25) is None or not old, 'no override when SB_SUBSET_FILE is unset')
    # analyse on synthetic confusions: dispersed better than concentrated for FT only
    rng = np.random.default_rng(5)
    ev = ['%d_%d' % (i % 4, i) for i in range(12)]
    name = 'selftestgeo'
    sb.SCENE[name] = dict(scene_re=r'^(\d+)_')

    def conf(bias):
        X = rng.integers(40, 60, (12, 3, 3)).astype(np.int64)
        for c in range(3):
            X[:, c, c] += 200 + bias
        return X
    sel_arms = {}
    for k in conc + disp:
        b = 150 if k.startswith('disp_') else 0
        sel_arms[k] = dict(P_A=conf(0), P_C=conf(20), FS=conf(50), FT=conf(100 + b), LR=conf(100 + b))
    W = sb.boot_weights(sb.scene_keys(name, ev), 0, 300)
    res = analyse(sel_arms, ev, [1, 2], W)
    check(res['FT']['delta'][1] > 0 and res['FT_minus_P_C'][1] > 0, 'sampling effect found for FT, larger than for P_C')
    check(res['P_C']['delta'][1] <= 0 <= res['P_C']['delta'][2], 'no sampling effect for P_C (interval contains 0)')
    sb.SCENE.pop(name)
    print('GEO-SAMPLING-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    for c in ('select', 'tuned'):
        p = sp.add_parser(c)
        p.add_argument('--out', required=True)
    p = sp.add_parser('card')
    p.add_argument('--out', required=True)
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    dict(select=cmd_select, tuned=cmd_tuned, card=cmd_card)[a.cmd](a)


if __name__ == '__main__':
    main()
