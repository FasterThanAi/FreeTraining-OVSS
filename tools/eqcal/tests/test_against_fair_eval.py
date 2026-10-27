"""eqcal must reproduce the project's scripts/fair_eval.py exactly: same draws, same rungs A/B/C,
same fitted parameters, same recovery counts, on a synthetic SegEarth-style cache, for a random
split, a scene-disjoint split and a separate calibration set. CPU, about two minutes.

    python tools/eqcal/tests/test_against_fair_eval.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
TOOL = HERE.parents[1]
REPO = HERE.parents[3]
sys.path.insert(0, str(TOOL))
from eqcal.tiles import TileSet        # noqa: E402
from eqcal.protocol import run         # noqa: E402

CLASSES = ['background', 'building', 'road', 'water']
NC, H, W = 4, 20, 20


def make_cache(d, n, seed, tau, prefix=''):
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for t in range(n):
        gt = rng.integers(1, NC + 1, (H, W))
        raw = 2.0 * np.eye(NC)[gt - 1].transpose(2, 0, 1) + rng.normal(0, 1, (NC, H, W))
        raw[3] *= 0.6
        e = np.exp(2 * raw)
        p = (e / e.sum(0)).astype(np.float16)
        gt[:2, :2] = 0
        np.savez_compressed(d / f'{prefix}{t // 6}_{t:03d}.npz', logits=p, gt=gt.astype(np.uint8),
                            classes=np.array(CLASSES))
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0, prob_thd=tau, stride=1)))


def fair(cache, extra, out):
    cmd = [sys.executable, str(REPO / 'scripts' / 'fair_eval.py'), '--cache', str(cache), '--name', 'x',
           '--dataset', 'synthetic', '--calib', '24', '--subsample', '1500', '--w-steps', '5',
           '--json', str(out), *extra]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    return json.loads(Path(out).read_text())


def same(a, b, key):
    x, y = np.asarray(a[key], float), np.asarray(b[key], float)
    return np.allclose(np.nan_to_num(x, nan=-1), np.nan_to_num(y, nan=-1), atol=1e-9)


def main():
    ok = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        make_cache(td / 'ev', 72, 0, 0.5)
        make_cache(td / 'cal', 40, 1, 0.5, prefix='t')
        cases = [('random', [], {}),
                 ('scene', ['--group-re', r'^(\d+)_'], dict(scene_re=r'^(\d+)_')),
                 ('separate calibration', ['--cal-cache', str(td / 'cal')], {})]
        for nm, extra, kw in cases:
            f = fair(td / 'ev', extra, td / f'{nm}.json')
            cal = TileSet(td / 'cal') if 'separate' in nm else None
            e, _ = run(TileSet(td / 'ev'), cal, calib=24, subsample=1500, w_steps=5, log=lambda *_: None, **kw)
            good = abs(f['full_A_all_tiles'] - e['full_A_all_tiles']) < 1e-9
            for sf, se in zip(f['seeds'], e['seeds']):
                good &= all(sf[k] == se[k] for k in ('cal_digest', 'ev_digest', 'gt_digest'))
                good &= all(same(sf, se, k) for k in ('A', 'B', 'C', 'tau_b', 'tau_c', 'w'))
                good &= sf['recovery'] == se['recovery']
            print(('  ✅ ' if good else '  ⛔ ') + f'{nm}: eqcal reproduces fair_eval.py '
                  f'(land cover C {[round(s["C_land"], 4) for s in e["seeds"]]})')
            ok.append(good)
    print('EQCAL-EQUIVALENCE', 'PASS' if all(ok) else 'FAIL')
    return 0 if all(ok) else 1


if __name__ == '__main__':
    sys.exit(main())
