#!/usr/bin/env python
"""Scorecard of the seed-aware 25-tile comparison (prereg/predict_seeds3.md, E1-E5).

Seed 1 = the recorded runs; seeds 2, 3 = ~/fable_outputs/seeds/s2, s3 (offsets 1000 / 2000 on SAM 3 and networks).
Arms FT, LR, FTS, FTES, FS (= FSr of the FTS file). Interval: Stage B's scene resamples per draw (the same for every
arm and seed) and, independently, the three seeds of each draw with replacement; draws averaged.

    python scripts/seeds_card.py selftest
    python scripts/seeds_card.py card --md results/seeds3/SCORECARD.md --json results/seeds3/seeds3.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_stageb as sb      # noqa: E402

DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd']
DRAWS = (0, 1, 2)
SEEDS = (1, 2, 3)
ARMS = ('FT', 'LR', 'FTS', 'FTES', 'FS')
ADAPTED = ('FT', 'LR', 'FTS', 'FTES')
LEADERS = ('LR', 'FTS', 'FTES')
OUT = Path('~/fable_outputs').expanduser()
SEED_DIR = {1: None, 2: OUT / 'seeds' / 's2', 3: OUT / 'seeds' / 's3'}
REC = dict(FT=(OUT / 'sam3ft', 'F_%s_d%d_n25.npz', 'FT_B'), LR=(OUT / 'sam3ft_lora', 'F_%s_d%d_L25.npz', 'FT_B'),
           FTS=(OUT / 'sam3ft', 'FTS_%s_d%d_n25.npz', 'FTS'), FTES=(OUT / 'sam3ft', 'FTES_%s_d%d_n25.npz', 'FTS'),
           FS=(OUT / 'sam3ft', 'FTS_%s_d%d_n25.npz', 'FSr'))
RNG_SEED = 4321


def split_info(ds):
    sp = json.loads((HERE.parent / 'benchmark' / 'splits' / ('%s.json' % ds)).read_text())
    return len(sp['classes']), sp['land_cover']


def iou(C, nc):
    """C (..., nc, ncp) -> per-class IoU over the nc scored classes (a sink column beyond nc counts as a miss)."""
    C = np.asarray(C, float)
    tp = np.einsum('...ii->...i', C[..., :nc, :nc])
    fn = C[..., :nc, :].sum(-1) - tp
    fp = C[..., :nc, :nc].sum(-2) - tp
    den = tp + fn + fp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, tp / den, np.nan)


def metric(C, nc, real, key):
    v = iou(C, nc)
    idx = list(real) if key == 'land' else list(range(nc))
    return np.nanmean(v[..., idx], axis=-1) * 100.0


def path_of(arm, ds, d, s, rec=REC, seed_dir=SEED_DIR):
    folder, pat, key = rec[arm]
    if s != 1:
        folder = seed_dir[s]
    return Path(folder) / (pat % (ds, d)), key


def load_cell(ds, d, s, rec=REC, seed_dir=SEED_DIR):
    """{arm: (tiles, nc, ncp) confusions}, evaluation tiles; None if any arm is missing."""
    out, ev = {}, None
    for arm in ARMS:
        f, key = path_of(arm, ds, d, s, rec, seed_dir)
        if not f.is_file():
            return None, None
        z = np.load(f)
        if key not in z.files:
            raise SystemExit('⛔ %s: key %s missing' % (f, key))
        e = [str(x) for x in z['ev']]
        if ev is None:
            ev = e
        elif e != ev:
            raise SystemExit('⛔ G-ev: %s draw %d seed %d: %s has other evaluation tiles' % (ds, d, s, arm))
        out[arm] = np.asarray(z[key])
    return out, ev


def analyse(ds, cells, nc, real, B=None):
    """cells[(d, s)] = (arms, ev). Returns per-cell scores, paired differences with seed-aware intervals."""
    rng = np.random.default_rng(RNG_SEED)
    per = {}
    W = {}
    for d in DRAWS:
        ev = cells[(d, SEEDS[0])][1]
        for s in SEEDS:
            if cells[(d, s)][1] != ev:
                raise SystemExit('⛔ G-ev: %s draw %d: seeds differ in evaluation tiles' % (ds, d))
        W[d] = sb.boot_weights(sb.scene_keys(ds, ev), sb.DRAWS[d]) if B is None else sb.boot_weights(
            sb.scene_keys(ds, ev), sb.DRAWS[d], B)
    nb = W[DRAWS[0]].shape[0]
    pick = {d: np.vstack([np.arange(len(SEEDS))[None], rng.integers(0, len(SEEDS), (nb - 1, len(SEEDS)))])
            for d in DRAWS}                                                    # row 0: every seed once
    vals = {key: {} for key in ('land', 'full')}
    for (d, s), (arms, _) in cells.items():
        for arm, C in arms.items():
            Cw = np.einsum('bt,tij->bij', W[d], C.astype(float))
            for key in vals:
                vals[key][(arm, d, s)] = metric(Cw, nc, real, key)            # (nb,)
                per.setdefault(key, {})[(arm, d, s)] = float(vals[key][(arm, d, s)][0])

    def diff(A, Bm, key):
        rows = []
        for d in DRAWS:
            m = np.stack([vals[key][(A, d, s)] - vals[key][(Bm, d, s)] for s in SEEDS], 1)   # (nb, seeds)
            rows.append(np.take_along_axis(m, pick[d], 1).mean(1))
        v = np.mean(rows, 0)
        return [float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5)),
                float(np.percentile(v[1:], 5)), float(np.percentile(v[1:], 95))]
    mean = {key: {arm: float(np.mean([per[key][(arm, d, s)] for d in DRAWS for s in SEEDS])) for arm in ARMS}
            for key in vals}
    best = max(ADAPTED, key=lambda a: mean['land'][a])
    lead = sorted(LEADERS, key=lambda a: -mean['land'][a])
    res = dict(mean=mean, best=best, leader=lead[0], runner=lead[1],
               best_FS=diff(best, 'FS', 'land'), FT_FS=diff('FT', 'FS', 'land'), lead_run=diff(lead[0], lead[1], 'land'),
               each_FS={a: diff(a, 'FS', 'land') for a in ADAPTED},
               each_FS_full={a: diff(a, 'FS', 'full') for a in ADAPTED},
               per={key: {'%s|d%d|s%d' % k: v for k, v in per[key].items()} for key in per})
    return res


def below_reference(ds, cells, nc, real, pcd):
    """Count seed-draw cells where FT / LR land-cover is below the published-setting reference P_A."""
    n = {'FT': 0, 'LR': 0}
    for (d, s), (arms, ev) in cells.items():
        z = np.load(Path(pcd) / ('C_%s_d%d_n25.npz' % (ds, d)))
        if [str(x) for x in z['ev']] != ev:
            raise SystemExit('⛔ G-ev: %s draw %d: Stage C tiles differ' % (ds, d))
        pa = metric(np.asarray(z['P_A']).sum(0), nc, real, 'land')
        for arm in n:
            n[arm] += int(metric(arms[arm].sum(0), nc, real, 'land') < pa)
    return n


def card(datasets=DATASETS, rec=REC, seed_dir=SEED_DIR, pcd=None, info=split_info, B=None):
    import sam3_finetune as ft
    pcd = pcd or ft.PCD
    res, below = {}, {'FT': 0, 'LR': 0}
    for ds in datasets:
        nc, real = info(ds)
        cells = {}
        for d in DRAWS:
            for s in SEEDS:
                arms, ev = load_cell(ds, d, s, rec, seed_dir)
                if arms is None:
                    break
                cells[(d, s)] = (arms, ev)
        if len(cells) != len(DRAWS) * len(SEEDS):
            continue
        arms0, _ = cells[(DRAWS[0], 1)]
        Cs = arms0['FT'].sum(0)
        if abs(float(metric(Cs, nc, real, 'land')) - float(sb.land_of(Cs, real))) > 1e-6:
            raise SystemExit('⛔ G-metric: %s land-cover differs from prompt_stageb.land_of' % ds)
        res[ds] = analyse(ds, cells, nc, real, B)
        b = below_reference(ds, cells, nc, real, pcd)
        res[ds]['below_ref'] = b
        for k in below:
            below[k] += b[k]
    full = len(res) == len(datasets)
    eqv = lambda v: -1.0 < v[3] and v[4] < 1.0  # noqa: E731  (90% interval inside +-1.0)
    P = [('E1', '⭐', 'best adapted arm − FS > 0 with interval > 0 on ≥ 4 of 5',
          sum(r['best_FS'][1] > 0 for r in res.values()) >= 4 if full else None),
         ('E2', '', 'FT − FS > 0 with interval > 0 on ≥ 4 of 5', sum(r['FT_FS'][1] > 0 for r in res.values()) >= 4 if full else None),
         ('E3', '', 'leader among LR, FTS, FTES not resolved from the runner-up on ≥ 3 of 5',
          sum(r['lead_run'][1] <= 0 <= r['lead_run'][2] for r in res.values()) >= 3 if full else None),
         ('E4', '', 'equivalence within ±1.0 (90% interval) shown on ≤ 2 of 5',
          sum(eqv(r['lead_run']) for r in res.values()) <= 2 if full else None),
         ('E5', '', 'FT and LR below the published-setting reference in 0 of 45 cells each',
          (below['FT'] == 0 and below['LR'] == 0) if full else None)]
    return res, P, below


def cmd_card(a):
    res, P, below = card()
    mk = lambda o: '—' if o is None else ('✅' if o else '⛔')  # noqa: E731
    f = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v[:3])  # noqa: E731
    L = ['# Seed-aware 25-tile comparison — scorecard', '',
         'Generated by `scripts/seeds_card.py card` from `prereg/predict_seeds3.md`. Land-cover mIoU, mean over three draws '
         'and three seeds; 95% interval over evaluation scenes (resampled jointly for every arm and seed) and seeds '
         '(resampled within each draw); FS = published scores fused with the same networks as FTS (alpha refitted).', '',
         '| | | prediction | |', '|---|---|---|---|']
    L += ['| %s | %s | %s | %s |' % (k, s_, p, mk(o)) for k, s_, p, o in P]
    L += ['', 'Below the published-setting reference (seed-draw-dataset cells): FT %d, LR %d of 45.' % (below['FT'], below['LR']),
          '', '## Means and paired differences', '',
          '| dataset | FS | FT | LR | FTS | FTES | best − FS | FT − FS | leader − runner-up |', '|---|---|---|---|---|---|---|---|---|']
    for ds, r in res.items():
        m = r['mean']['land']
        L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %s (%s) | %s | %s (%s − %s) |' % (
            ds, m['FS'], m['FT'], m['LR'], m['FTS'], m['FTES'], f(r['best_FS']), r['best'], f(r['FT_FS']),
            f(r['lead_run']), r['leader'], r['runner']))
    L += ['', '## Each adapted arm − FS (land-cover / all-class)', '', '| dataset | ' + ' | '.join(ADAPTED) + ' |',
          '|---|' + '---|' * len(ADAPTED)]
    for ds, r in res.items():
        L.append('| %s | %s |' % (ds, ' | '.join('%s / %s' % (f(r['each_FS'][a]), f(r['each_FS_full'][a])) for a in ADAPTED)))
    L += ['', '## Per draw and seed (land-cover)', '', '| dataset | draw | seed | ' + ' | '.join(ARMS) + ' |',
          '|---|---|---|' + '---|' * len(ARMS)]
    for ds, r in res.items():
        for d in DRAWS:
            for s in SEEDS:
                L.append('| %s | %d | %d | %s |' % (ds, d, s, ' | '.join('%.2f' % r['per']['land']['%s|d%d|s%d' % (a, d, s)]
                                                                         for a in ARMS)))
    txt = '\n'.join(L) + '\n'
    print(txt)
    Path(a.md).parent.mkdir(parents=True, exist_ok=True)
    Path(a.md).write_text(txt)
    Path(a.json).write_text(json.dumps(dict(per=res, below=below, predictions=[dict(id=k, star=s_, prediction=p, ok=o)
                                                                                for k, s_, p, o in P]), indent=1))


def selftest(_a):
    import tempfile
    ok = []

    def check(c, m):
        print(('  ✅ ' if c else '  ⛔ ') + m)
        ok.append(bool(c))
    # IoU and metric on a hand case: 2 classes + a sink column
    C = np.array([[8, 2, 0], [1, 6, 3]], float)
    v = iou(C, 2)
    check(np.allclose(v, [8 / 11, 6 / 12]), 'IoU with a sink column (%s)' % v)
    check(abs(metric(C, 2, [1], 'land') - 50.0) < 1e-9 and abs(metric(C, 2, [0, 1], 'full') - 100 * (8 / 11 + 0.5) / 2) < 1e-9,
          'land-cover and all-class means')
    # synthetic records: FT far above FS, leaders level
    rng = np.random.default_rng(1)
    ev = np.array(['%d_%d' % (i % 4, i) for i in range(12)])
    names = ['selftestseeds%d' % i for i in range(5)]
    name = names[0]
    for n_ in names:
        sb.SCENE[n_] = dict(scene_re=r'^(\d+)_')

    def conf(bias):
        X = rng.integers(40, 60, (12, 3, 3)).astype(np.int64)
        for c in range(3):
            X[:, c, c] += 200 + bias
        return X
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        dirs = {s: t / ('s%d' % s) for s in SEEDS}
        for p in dirs.values():
            p.mkdir()
        rec = {arm: (dirs[1], pat, key) for arm, (_, pat, key) in REC.items()}
        sd = {1: None, 2: dirs[2], 3: dirs[3]}
        (t / 'pcd').mkdir()
        for n_ in names:
            for d in DRAWS:
                np.savez(t / 'pcd' / ('C_%s_d%d_n25.npz' % (n_, d)), ev=ev, P_A=conf(0))
                for s in SEEDS:
                    np.savez(dirs[s] / ('F_%s_d%d_n25.npz' % (n_, d)), ev=ev, FT_B=conf(400))
                    np.savez(dirs[s] / ('F_%s_d%d_L25.npz' % (n_, d)), ev=ev, FT_B=conf(500))
                    np.savez(dirs[s] / ('FTS_%s_d%d_n25.npz' % (n_, d)), ev=ev, FTS=conf(500), FSr=conf(100))
                    np.savez(dirs[s] / ('FTES_%s_d%d_n25.npz' % (n_, d)), ev=ev, FTS=conf(500))
        info = lambda ds: (3, [1, 2])  # noqa: E731
        res, P, below = card(names, rec, sd, t / 'pcd', info, B=200)
        r = res[name]
        check(r['FT_FS'][1] > 0 and r['best_FS'][1] > 0, 'FT and the best arm clearly above FS: intervals > 0 (%s)' % r['FT_FS'][:3])
        check(r['lead_run'][1] <= 0 <= r['lead_run'][2], 'level leaders: interval contains 0 (%s)' % r['lead_run'][:3])
        check(P[0][3] is True and P[1][3] is True and P[4][3] is True, 'E1, E2, E5 pass on the synthetic case (%s)' % [o for *_, o in P])
        # a missing seed file -> that dataset is not scored; verdicts pending
        (dirs[3] / ('FTES_%s_d2_n25.npz' % name)).unlink()
        res2, P2, _ = card([name], rec, sd, t / 'pcd', info, B=50)
        check(not res2 and all(o is None for *_, o in P2), 'a missing cell: dataset not scored, verdicts pending')
        # evaluation tiles differing between arms -> stop
        np.savez(dirs[2] / ('FTES_%s_d0_n25.npz' % name), ev=ev[::-1], FTS=conf(500))
        try:
            load_cell(name, 0, 2, rec, sd)
            check(False, 'G-ev catches differing evaluation tiles')
        except SystemExit:
            check(True, 'G-ev catches differing evaluation tiles')
    for n_ in names:
        sb.SCENE.pop(n_)
    print('SEEDS-CARD-SELFTEST', 'PASS' if all(ok) else 'FAIL')
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest')
    p = sp.add_parser('card')
    p.add_argument('--md', required=True)
    p.add_argument('--json', required=True)
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest(a) else 1)
    cmd_card(a)


if __name__ == '__main__':
    main()
