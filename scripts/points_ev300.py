#!/usr/bin/env python
"""Labelled points in place of the 200 dense tiles, for the tuned rule, re-scored on the 300 evaluation tiles of the paper's main table (descriptive; the fits are the
recorded ones of prereg/predict_point_budget.md).   python scripts/points_ev300.py      CPU; writes results/frozen_memory/points_ev300.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_memory as fm   # noqa: E402


def one(ds):
    J = json.loads((fm.ROOT / 'benchmark/splits' / (ds + '.json')).read_text())
    real, X, out = J['land_cover'], {}, {}
    for i, d in enumerate(J['draws'][:3]):
        z = np.load(Path('~/fable_outputs/pointbudget/pb_%s_d%d.npz' % (ds, i)).expanduser())
        at = {str(t): k for k, t in enumerate(z['ev'])}
        H, names, r = z['CC'][[at[t] for t in d['ev300']]], np.array([str(a).split('_r')[0] for a in z['armsC']]), fm.reference(ds, i, 200)
        if list(r['ev']) != list(d['ev300']) or not np.array_equal(H[:, 0].sum(-1), r['P_A'].sum(-1)):
            raise SystemExit('G-ev: %s draw %d: other tiles' % (ds, i))
        if abs(fm.iou(H[:, names == 'D200'][:, 0].sum(0), real) - fm.iou(r['P_C'].sum(0), real)) > .05:
            raise SystemExit('G-dense: %s draw %d: the dense fit differs from the main table' % (ds, i))
        for n in ('1000', '3000', '10000'):
            k = np.flatnonzero(names == 'S' + n)
            if len(k) != 10:
                raise SystemExit('ten repetitions expected')
            X.setdefault(n, []).append([(H[:, j], r['P_C'], d['ev300']) for j in k])
    for n, v in X.items():
        A = [x for reps in v for x in reps]
        b = fm.boot([x[0] for x in A], [x[1] for x in A], [x[2] for x in A], ds, real)
        out[n] = dict(land=round(float(np.mean([fm.iou(x[0].sum(0), real) for x in A])), 2), dense200=round(float(np.mean([fm.iou(x[1].sum(0), real) for x in A])), 2), d=b['d'], ci=b['ci'], worst=min(b['draws']), within1=int(sum(x >= -1 for x in b['draws'])), fits=len(A))
    return ds, out


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(5) as ex:
        R = dict(ex.map(one, fm.DS))
    p = fm.ROOT / 'results/frozen_memory'
    p.mkdir(exist_ok=True)
    (p / 'points_ev300.json').write_text(json.dumps(R, indent=1))
    for ds in fm.DS:
        print(ds, json.dumps(R[ds]))
