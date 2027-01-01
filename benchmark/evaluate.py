#!/usr/bin/env python
"""Standalone scorer of the equal-label benchmark. Needs Python 3.9+, NumPy and Pillow; no GPU, no dataset and no other file of the project.

  python evaluate.py check                          the release reproduces its own table (BASELINES.json) and files are intact
  python evaluate.py compare --dataset potsdam --a LR --b FT [--budget n25] [--base clip]
                                                    difference of two recorded uses, 95% scene interval (no dataset needed)
  python evaluate.py unlabelled                     change on classes that were never labelled, with and without deferral (25 tiles, draw 0)
  python evaluate.py score --dataset potsdam --pred-dir PRED --label-dir LABELS [--draw 0] [--budget n25]
                                                    score a new method and compare it with every recorded use

PRED holds one PNG per evaluation tile (<tile>.png): class index in the order of splits/<dataset>.json, 255 = no class, at the label's full
size. With --draw, PRED is for that draw; without it, PRED/d0, PRED/d1 and PRED/d2 are used (one trained model per draw), or PRED itself if
those folders do not exist. LABELS is the folder of the official labels, prepared as the README says.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ['loveda', 'potsdam', 'vaihingen', 'uavid', 'dlrsd', 'openearthmap']
SHIFTED = ('uavid', 'openearthmap')      # raw label 0 is a class; elsewhere raw 0 = no label and class i is stored as i + 1
ABSTAIN, B, SEED = 255, 1000, 0


def split(ds):
    return json.loads((HERE / 'splits' / (ds + '.json')).read_text())


def arms(ds, d, budget='n25', base='sam3'):
    f = HERE / ('arms' if base == 'sam3' else 'arms_clip') / ('arms_%s_d%d%s.npz' % (ds, d, '' if budget == 'n25' else '_' + budget))
    if not f.is_file():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files if k != 'meta'}


def iou(C):
    """C (..., classes, columns): rows = true class, columns = predicted class (a last extra column = no class). Percent."""
    n = C.shape[-2]
    tp = np.diagonal(C[..., :n], axis1=-2, axis2=-1).astype(float)
    den = C.sum(-1) + C.sum(-2)[..., :n] - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, 100 * tp / den, np.nan)


def miou(C, classes):
    return float(np.nanmean(iou(C.sum(0).astype(float))[classes]))


def weights(scenes, draw):
    u = sorted(set(scenes))
    g = np.array([u.index(s) for s in scenes])
    rs, W = np.random.default_rng([SEED, draw, 4242]), np.ones((B, len(scenes)))
    for b in range(1, B):
        W[b] = np.bincount(rs.integers(0, len(u), len(u)), minlength=len(u))[g]
    return W


def difference(sp, pairs, classes):
    """pairs: [(draw, A, Bm)]. Mean over draws of mIoU(A) - mIoU(Bm), 95% interval over scenes (the same resample for both)."""
    bt = []
    for d, A, Bm in pairs:
        dr = sp['draws'][d]
        W = weights([dr['scene'][t] for t in dr['ev300']], d)
        m = [np.nanmean(iou(np.einsum('bt,tij->bij', W, x.astype(float)))[:, classes], 1) for x in (A, Bm)]
        bt.append(m[0] - m[1])
    bt = np.mean(bt, 0)
    return float(bt[0]), float(np.percentile(bt[1:], 2.5)), float(np.percentile(bt[1:], 97.5))


def find(d, stem):
    for e in ('.png', '.tif', '.tiff', '.bmp'):
        if (Path(d) / (stem + e)).is_file():
            return Path(d) / (stem + e)
    raise SystemExit('no file for tile %s in %s' % (stem, d))


def confusion(pred, gt, nc, catch_all):
    """gt: 0 = no label, i + 1 = class i. A pixel without a class goes to the catch-all, or to an extra column if there is none."""
    sink = catch_all is None
    p, g = np.asarray(pred).astype(np.int64), np.asarray(gt).astype(np.int64)
    p = np.where(p == ABSTAIN, nc if sink else catch_all, p)
    if p.min() < 0 or p.max() >= nc + sink or g.max() > nc:
        raise SystemExit('class index out of range')
    m, w = g > 0, nc + sink
    return np.bincount((g[m] - 1) * w + p[m], minlength=nc * w).reshape(nc, w)


def read_label(ds, f):
    from PIL import Image
    g = np.array(Image.open(f)).astype(np.int64)
    return np.where(g == 255, 0, g + 1) if ds in SHIFTED else np.where(g == 255, 0, g)


def score(a):
    from PIL import Image
    sp = split(a.dataset)
    nc, land, s, P = len(sp['classes']), sp['land_cover'], sp['grid_stride'], Path(a.pred_dir)
    draws, new = [a.draw] if a.draw is not None else [0, 1, 2], {}
    for d in draws:
        pd, C = P / ('d%d' % d) if a.draw is None and (P / 'd0').is_dir() else P, []
        for t in sp['draws'][d]['ev300']:
            p, g = np.array(Image.open(find(pd, t))), read_label(a.dataset, find(a.label_dir, t))
            if p.shape != g.shape:
                raise SystemExit('tile %s: prediction %s, label %s' % (t, p.shape, g.shape))
            C.append(confusion(p[::s, ::s], g[::s, ::s], nc, sp['catch_all']))
        new[d] = np.stack(C)
    print('%s, draws %s: land-cover mIoU %.2f, all classes %.2f' % (a.dataset, draws, np.mean([miou(c, land) for c in new.values()]),
                                                                  np.mean([miou(c, list(range(nc))) for c in new.values()])))
    R = {d: arms(a.dataset, d, a.budget, a.base) or {} for d in draws}
    for k in R[draws[0]]:
        if k != 'ev' and all(k in R[d] for d in draws):
            print('  new - %-4s %+.2f [%+.2f, %+.2f]' % ((k,) + difference(sp, [(d, new[d], R[d][k]) for d in draws], land)))


def compare(a):
    R = [arms(a.dataset, d, a.budget, a.base) for d in range(3)]
    if R[0] is None or not all(k in r for r in R for k in (a.a, a.b)):
        raise SystemExit('not recorded; here: %s' % (sorted(R[0]) if R[0] else 'nothing at this budget'))
    sp = split(a.dataset)
    print('%s, %s: %s - %s = %+.2f [%+.2f, %+.2f]' % ((a.dataset, a.budget, a.a, a.b) + difference(
        sp, [(d, R[d][a.a], R[d][a.b]) for d in range(3)], sp['land_cover'])))


def table():
    T = {}
    for base in ('sam3', 'clip'):
        for ds in DATASETS:
            land = split(ds)['land_cover']
            for b in ('n5', 'n25', 'n200'):
                R = [arms(ds, d, b, base) for d in range(3)]
                if None not in R:
                    for k in R[0]:
                        if k != 'ev' and all(k in r for r in R):
                            T['%s/%s/%s/%s' % (base, ds, b, k)] = round(float(np.mean([miou(r[k], land) for r in R])), 4)
    return T


def unlabelled():
    """{dataset/choice/arm: change in mean IoU of the never-labelled classes against the zero-label model}, mean of three training runs."""
    T = {}
    for f in sorted((HERE / 'unlabelled').glob('*.npz')):
        ds, p, arm = f.stem.split('_')
        with np.load(f) as z:
            U = z['U'].tolist()
            for k in ('adapted', 'deferral'):
                T['%s/%s/%s/%s' % (ds, p, arm, k)] = round(float(np.mean([miou(c, U) for c in z[k]])) - miou(z['zero'], U), 4)
    return T


def show_unlabelled(_):
    T = unlabelled()
    for k in sorted(T):
        ds, p, arm, kind = k.split('/')
        if kind == 'adapted':
            names = split(ds)['classes']
            with np.load(HERE / 'unlabelled' / ('%s_%s_%s.npz' % (ds, p, arm))) as z:
                u = ', '.join(names[c] for c in z['U'])
            print('%-10s %s  %+7.2f   with deferral %+6.2f   (%s)' % (ds, arm, T[k], T[k.replace('adapted', 'deferral')], u))
    for arm in ('FT', 'LR'):
        v = [x for k, x in T.items() if k.endswith(arm + '/adapted')]
        print('%s: mean change below zero in %d of %d' % (arm, sum(x < 0 for x in v), len(v)))


def check(_):
    bad = []
    f = HERE / 'CHECKSUMS.sha256'
    n = 0
    if f.is_file():
        for line in f.read_text().splitlines():
            h, name = line.split('  ', 1)
            n += 1
            if not (HERE / name).is_file() or hashlib.sha256((HERE / name).read_bytes()).hexdigest() != h:
                bad.append('file ' + name)
    if bad:
        raise SystemExit('FAIL, changed or missing: ' + '; '.join(bad[:10]))
    Tu, ru = unlabelled(), json.loads((HERE / 'UNLABELLED.json').read_text())
    bad += ['unlabelled ' + k for k in sorted(set(Tu) | set(ru)) if abs(Tu.get(k, 1e9) - ru.get(k, -1e9)) > 1e-3]
    for ds in DATASETS:
        for base in ('sam3', 'clip'):
            for b in ('n5', 'n25', 'n200'):
                for d, dr in enumerate(split(ds)['draws']):
                    r = arms(ds, d, b, base)
                    if r is not None and [str(t) for t in r['ev']] != dr['ev300']:
                        bad.append('tiles of %s %s %s draw %d' % (base, ds, b, d))
                    if set(dr['cal200']) & set(dr['ev300']) or not set(dr['n5']) <= set(dr['n25']) <= set(dr['cal200']):
                        bad.append('split of %s draw %d' % (ds, d))
    T, ref = table(), json.loads((HERE / 'BASELINES.json').read_text())
    bad += ['value ' + k for k in sorted(set(T) | set(ref)) if abs(T.get(k, 1e9) - ref.get(k, -1e9)) > 1e-3]
    print('%d recorded values, %d files checked: %s' % (len(ref) + len(ru), n, 'PASS' if not bad else 'FAIL ' + '; '.join(bad[:10])))
    sys.exit(bool(bad))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('check').set_defaults(f=check)
    sub.add_parser('unlabelled').set_defaults(f=show_unlabelled)
    c = sub.add_parser('compare')
    c.add_argument('--a', required=True)
    c.add_argument('--b', required=True)
    c.set_defaults(f=compare)
    s = sub.add_parser('score')
    s.add_argument('--pred-dir', required=True)
    s.add_argument('--label-dir', required=True)
    s.add_argument('--draw', type=int, choices=[0, 1, 2])
    s.set_defaults(f=score)
    for q in (c, s):
        q.add_argument('--dataset', choices=DATASETS, required=True)
        q.add_argument('--budget', choices=['n5', 'n25', 'n200'], default='n25')
        q.add_argument('--base', choices=['sam3', 'clip'], default='sam3')
    a = p.parse_args()
    a.f(a)
