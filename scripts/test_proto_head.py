"""Checks for proto_head.py, on data laid out exactly like the real outputs. CPU.

    python scripts/test_proto_head.py

1. fused(alpha=0) is the input itself (the pipeline, bit for bit).
2. End to end on a synthetic Potsdam-like set where the text scores cannot tell
   tree from grass but the image features can: the head picks alpha > 0, the pair
   AUC rises, C' - C > 0 -- and on a NULL set (features carry nothing) the head
   picks alpha = 0 or gains nothing.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto_head as ph                                             # noqa: E402

CLASSES = ['road', 'building', 'grass', 'tree', 'car', 'clutter']


def build(td, informative, seed=0):
    rng = np.random.default_rng(seed)
    feat, sep, out = td / 'feat', td / 'sep', td / 'out'
    for d in (feat / 'pixels', feat / 'sam3', sep / 'T', out / 'vis'):
        d.mkdir(parents=True)
    centers = rng.normal(0, 1, (6, 16))
    if not informative:
        centers[3] = centers[2]                          # tree and grass look identical
    cal = [f'c{i:02d}' for i in range(15)]
    held = [f'h{i:02d}' for i in range(25)]
    (feat / 'meta.json').write_text(json.dumps(dict(classes=CLASSES, bg=5, cal=cal, held=held)))
    (sep / 'T' / '_meta.json').write_text(json.dumps(dict(bg_idx=5, classes=CLASSES, stride=2)))
    for s in cal:                                        # prototype pixels
        g = rng.integers(1, 7, 400)
        f = centers[g - 1] + rng.normal(0, .7, (400, 16))
        np.savez(feat / 'pixels' / f'{s}.npz', gt=g, yx=np.zeros((400, 2), int))
        np.savez(feat / 'sam3' / f'{s}.npz', vis=f.astype(np.float16))
    for s in held:                                       # 8x8 feature grid, 16x16 stride-2 cache
        blk = rng.integers(1, 7, (8, 8))
        grid = np.transpose(centers[blk - 1] + rng.normal(0, .5, (8, 8, 16)), (2, 0, 1))
        gt = np.kron(blk, np.ones((2, 2), int)).astype(np.uint8)          # 16x16
        L = rng.uniform(0, .3, (6, 16, 16))
        for c in range(6):
            L[c][gt == c + 1] += .45
        tg = np.isin(gt, [3, 4])                           # text cannot separate tree/grass
        L[2][tg] = rng.uniform(.4, .8, tg.sum())
        L[3][tg] = rng.uniform(.4, .8, tg.sum())
        np.savez(sep / 'T' / f'{s}.npz', logits=L.astype(np.float16), gt=gt)
        np.savez(out / 'vis' / f'{s}.npz', vis=grid.astype(np.float16), size=np.array([32, 32]))
    (out / 'vis' / '_done').write_text('ok')
    return feat, sep, out


def analyse(feat, sep, out, td):
    r = subprocess.run([sys.executable, str(HERE / 'proto_head.py'), 'analyse', '--feat', str(feat),
                        '--sep', str(sep), '--out', str(out), '--subsample', '200',
                        '--json', str(td / 'o.json')], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit('analyse failed')
    return json.loads((td / 'o.json').read_text()), r.stdout


def main():
    x = np.random.rand(10, 6).astype(np.float32)
    assert ph.fused(x, np.random.rand(10, 6), 0) is x
    assert (ph.fused(x, np.ones((10, 6)), 8) == x).all()           # cos = 1 -> unchanged
    print('1. alpha = 0 is the pipeline; cos = 1 leaves s unchanged  ok')

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        j, so = analyse(*build(td / 'inf', True), td)
        assert all(a > 0 for a in j['alphas']), j['alphas']
        assert np.mean([r[1] for r in j['auc']]) > np.mean([r[0] for r in j['auc']]) + 0.05
        assert np.mean(j['dC']) > 1.0, j['dC']
        print(f"2a. informative features: alphas {j['alphas']}, C' - C {np.mean(j['dC']):+.2f}  ok")
        # --diagnose re-reads the run's alphas and must not refit or overwrite the json
        before = (td / 'o.json').read_text()
        r = subprocess.run([sys.executable, str(HERE / 'proto_head.py'), 'analyse', '--feat',
                            str(td / 'inf' / 'feat'), '--sep', str(td / 'inf' / 'sep'),
                            '--out', str(td / 'inf' / 'out'), '--subsample', '200',
                            '--json', str(td / 'o.json'), '--diagnose'],
                           capture_output=True, text=True)
        assert r.returncode == 0 and 'exact log space' in r.stdout, r.stdout + r.stderr
        assert (td / 'o.json').read_text() == before
        print('2c. --diagnose runs read-only on the same outputs           ok')
        j, so = analyse(*build(td / 'null', False, seed=1), td)
        assert np.mean(j['dC']) < 0.5, j['dC']
        print(f"2b. null features: alphas {j['alphas']}, C' - C {np.mean(j['dC']):+.2f}        ok")
    print('\nALL PASS')


if __name__ == '__main__':
    main()
