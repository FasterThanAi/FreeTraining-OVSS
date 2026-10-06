"""Synthetic checks for label_shift_transfer.py.

1. Pure label shift: source and target share P(score | class), only the class mix differs.
   MLLS must recover the target priors, the reconstruction must match (TV ≈ 0), and the
   reweighted thresholds (R*, Rm) must beat the copied source thresholds (S).
2. Appearance shift: the target's scores for one class move. TV must rise, which is the
   diagnostic the real runs are read by.

    python scripts/test_label_shift_transfer.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = np.array(['background', 'a', 'b', 'c'])


def make(dirp, n, priors, shift_c=None, seed=0):
    rng = np.random.default_rng(seed)
    dirp.mkdir(parents=True)
    for t in range(n):
        gt = rng.choice(4, size=(32, 32), p=priors) + 1                 # 1..4, 0 = no-data unused
        g0 = gt - 1
        # class 1 is confidently right; class 2 is right only at low scores; class 3 confused with 2
        correct = rng.random(gt.shape) < np.array([0.6, 0.95, 0.7, 0.55])[g0]
        wrong = (g0 + 1 + rng.integers(0, 3, gt.shape)) % 4
        pred = np.where(correct, g0, wrong)
        mu = np.array([0.15, 0.8, 0.35, 0.5])[g0]
        if shift_c is not None:
            mu = np.where(g0 == shift_c, mu + 0.35, mu)
        conf = np.clip(mu + 0.15 * rng.standard_normal(gt.shape), 0, 0.999)
        conf = np.where(correct, conf, np.clip(conf - 0.15, 0, 0.999))
        np.savez(dirp / f't{t:04d}.npz', gt=gt.astype(np.uint8), pred=pred.astype(np.uint8),
                 conf=conf.astype(np.float16), classes=CLASSES)
    (dirp / '_meta.json').write_text(json.dumps({'bg_idx': 0}))


def run(src, dst, out):
    r = subprocess.run([sys.executable, str(HERE / 'label_shift_transfer.py'),
                        '--src-cache', str(src), '--dst-cache', str(dst), '--tau', '0.5',
                        '--calib', '40', '--repeats', '3', '--json', str(out)],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit('script failed')
    return json.loads(out.read_text())


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    make(td / 's/cache', 120, [0.4, 0.4, 0.1, 0.1], seed=1)
    make(td / 't/cache', 120, [0.1, 0.1, 0.4, 0.4], seed=2)
    make(td / 'u/cache', 120, [0.1, 0.1, 0.4, 0.4], shift_c=2, seed=3)
    j = run(td / 's/cache', td / 't/cache', td / 'j1.json')
    R = {r['arm']: r['d_real'] for r in j['rows']}
    print('pure label shift:', {k: round(v, 2) for k, v in R.items()},
          'TV*', round(j['tv_star'], 4), 'floor', round(j['tv_floor'], 4), 'prior L1', j['prior_l1'])
    assert j['tv_star'] < 1.5 * j['tv_floor'] + 0.005, (j['tv_star'], j['tv_floor'])
    assert j['prior_l1']['Rm'] < 0.02, j['prior_l1']
    assert j['prior_l1']['S'] > 0.5
    assert R['R*'] >= R['S'] - 1e-6 and R['Rm'] >= R['S'] - 1e-6, R
    assert abs(R['Rm'] - R['O']) < 1.0, R
    j2 = run(td / 's/cache', td / 'u/cache', td / 'j2.json')
    print('appearance shift: TV*', round(j2['tv_star'], 4), 'floor', round(j2['tv_floor'], 4))
    assert j2['tv_star'] > 3 * j2['tv_floor'], (j2['tv_star'], j2['tv_floor'])
print('label_shift_transfer: all checks passed ✅')
