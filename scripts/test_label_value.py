"""Synthetic checks for scripts/label_value.py (CPU, ~1-2 min).

1. lev(): 0 when already there, inf when never, exact grid points, interpolation in between.
2. End to end through the real fair_eval.py records: gates V0/V1/V2 pass; a method whose scores
   equal its predecessor's has LEV 0; a perfect successor is out of reach (LEV > 200).
3. The scorer runs on the result.
Prints LABEL-VALUE-SELFTEST PASS.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from label_value import lev                                   # noqa: E402

CLASSES = np.array(['background', 'building', 'road', 'water'])
NC, H = 4, 32


def unit():
    ns = [0, 5, 10, 25, 50, 100, 200]
    c = [10, 11, 12, 13, 14, 15, 16]
    assert lev(c, 9.5, ns) == 0 and lev(c, 10, ns) == 0
    assert lev(c, 16.5, ns) == math.inf
    assert abs(lev(c, 13, ns) - 25) < 1e-9
    assert abs(lev(c, 10.5, ns) - 2.5) < 1e-9                     # linear between 0 and 5
    v = lev(c, 13.5, ns)
    assert abs(v - math.sqrt(25 * 50)) < 1e-6                     # log-linear midpoint
    print('  1. lev(): 0, inf, grid points and interpolation ✓')


def cache(d, quality, seed, perfect=False):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0, stride=1, prob_thd=0.5)))
    g_rng = np.random.default_rng(99)                             # same ground truth for every method
    for s in range(10):
        for t in range(12):
            gt = g_rng.integers(1, NC + 1, (H, H)).astype(np.uint8)
            if perfect:
                L = np.zeros((NC, H, H)) + 0.01
                for c in range(NC):
                    L[c][gt == c + 1] = 0.99
            else:
                L = rng.random((NC, H, H)) * 0.6
                hit = rng.random((H, H)) < quality
                for c in range(NC):
                    L[c][(gt == c + 1) & hit] += 0.45 * (0.5 + c / NC)   # uneven per-class calibration
                L = np.clip(L, 0, 1)
            np.savez(d / f'{s}_{t:03d}_x.npz', logits=L.astype(np.float16), gt=gt, classes=CLASSES)


def main():
    unit()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        spec = {'MaskCLIP': (0.35, 1, False), 'SCLIP': (0.35, 1, False), 'SegEarth-OV': (0.55, 2, False),
                'SegEarth-OV3': (0, 0, True)}
        for m, (q, sd, pf) in spec.items():
            cache(root / m, q, sd, pf)
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'fair_eval.py'), '--cache', str(root / m),
                                '--name', m, '--dataset', 'loveda', '--calib', '40', '--group-re', r'^(\d+)_',
                                '--subsample', '300', '--w-steps', '3', '--w-rounds', '1',
                                '--json', str(root / 'fair' / f'loveda_{m}.json')], capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        out = root / 'lv' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--json', str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o = json.loads(out.read_text())
        cells = {(c['older'], c['newer']): c for c in o['cells']}
        assert cells[('MaskCLIP', 'SCLIP')]['lev'] == 0, cells[('MaskCLIP', 'SCLIP')]
        assert cells[('SegEarth-OV', 'SegEarth-OV3')]['lev'] == math.inf
        assert all(g['ok'] for g in o['gates'].values()), o['gates']
        print(f"  2. gates pass; identical successor LEV 0; perfect successor LEV >200; lineage "
              f"MaskCLIP -> SegEarth-OV LEV {cells[('MaskCLIP', 'SegEarth-OV')]['lev']} ✓")
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'score', '--dir',
                            str(root / 'lv'), '--md', str(root / 'lv' / 'S.md')], capture_output=True, text=True)
        assert r.returncode == 0 and 'L3' in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        print('  3. scorer runs and flags a partial set ✓')
    print('LABEL-VALUE-SELFTEST PASS')


if __name__ == '__main__':
    main()
