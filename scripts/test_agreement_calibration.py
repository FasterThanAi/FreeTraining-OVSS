"""Synthetic checks for agreement_calibration.py.

1. Independent annotators: three models whose errors are independent given the true class,
   each with its own per-class calibration (the published τ is wrong in opposite directions
   for different classes). Dawid–Skene must recover the local precision curve, and the
   DS and P* thresholds must beat the published τ and land near the peeking oracle.
2. Correlated annotators: the three models share their mistakes on a hidden subset. The
   curve error of P* must rise, which is the diagnostic the real runs are read by.

    python scripts/test_agreement_calibration.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLASSES = np.array(['background', 'a', 'b', 'c'])
PRI = [0.3, 0.3, 0.2, 0.2]


def make(root, n, shared=0.0, seed=0):
    rng = np.random.default_rng(seed)
    acc = [np.array([0.7, 0.9, 0.6, 0.75]), np.array([0.65, 0.7, 0.85, 0.6]),
           np.array([0.75, 0.8, 0.7, 0.8])]
    mu_ok = [np.array([0.3, 0.8, 0.35, 0.6]), np.array([0.4, 0.55, 0.85, 0.3]),
             np.array([0.5, 0.6, 0.6, 0.7])]
    dirs = []
    for k in range(3):
        d = root / f'm{k}/cache'
        d.mkdir(parents=True)
        (d / '_meta.json').write_text(json.dumps({'bg_idx': 0}))
        dirs.append(d)
    for t in range(n):
        gt = rng.choice(4, size=(32, 32), p=PRI)
        hard = rng.random(gt.shape) < shared                 # shared confusion region
        common_wrong = (gt + 1 + rng.integers(0, 3, gt.shape)) % 4
        for k in range(3):
            ok = rng.random(gt.shape) < acc[k][gt]
            wrong = (gt + 1 + rng.integers(0, 3, gt.shape)) % 4
            pred = np.where(hard, common_wrong, np.where(ok, gt, wrong))
            right = pred == gt
            mu = np.where(right, mu_ok[k][pred], mu_ok[k][pred] - 0.25)
            conf = np.clip(mu + 0.12 * rng.standard_normal(gt.shape), 0, 0.999)
            np.savez(dirs[k] / f't{t:04d}.npz', gt=(gt + 1).astype(np.uint8),
                     pred=pred.astype(np.uint8), conf=conf.astype(np.float16), classes=CLASSES)
    return dirs


def run(dirs, out):
    cmd = [sys.executable, str(HERE / 'agreement_calibration.py'), '--name', 'syn',
           '--calib', '30', '--json', str(out)]
    for k, d in enumerate(dirs):
        cmd += ['--cache', f'm{k}={d}:0.5']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit('script failed')
    return json.loads(out.read_text())


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    j = run(make(td / 'ind', 150, seed=1), td / 'ind.json')
    print('independent: phi', {k: round(v, 3) for k, v in j['phi'].items()})
    for n, t in j['targets'].items():
        R = {r['arm']: r for r in t['rows']}
        print(f'  {n}: ' + ' | '.join(f'{k} {v["d_real"]:+.2f}' for k, v in R.items())
              + f' | curve DS {R["DS"]["curve_err"]:.3f} P* {R["P*"]["curve_err"]:.3f}')
        assert R['P*']['curve_err'] < 0.03, R['P*']
        assert R['DS']['curve_err'] < 0.05, R['DS']
        assert R['DS']['d_real'] > 0.5 * R['O']['d_real'], R
        assert R['O']['d_real'] > 0.5, R
    assert max(abs(v) for v in j['phi'].values()) < 0.1, j['phi']
    j2 = run(make(td / 'cor', 150, shared=0.25, seed=2), td / 'cor.json')
    ce_ind = np.mean([{r['arm']: r for r in t['rows']}['P*']['curve_err'] for t in j['targets'].values()])
    ce_cor = np.mean([{r['arm']: r for r in t['rows']}['P*']['curve_err'] for t in j2['targets'].values()])
    print('correlated: phi', {k: round(v, 3) for k, v in j2['phi'].items()},
          f'| P* curve error {ce_ind:.3f} -> {ce_cor:.3f}')
    assert min(j2['phi'].values()) > 0.08, j2['phi']
    assert ce_cor > 3 * ce_ind, (ce_ind, ce_cor)
print('agreement_calibration: all checks passed ✅')
