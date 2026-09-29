"""Checks for feature_screen.py. CPU; needs numpy and torch.

    python scripts/test_feature_screen.py

1. sample_map reads the right cell of a coarse feature grid at full-resolution coords.
2. pixel draw is deterministic per tile and only touches labelled pixels.
3. analyse, on a synthetic set where the FEATURES separate the pair and the text
   does not: the prototype AUC is high, text + alpha*proto beats text, P1 holds.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feature_screen as fs                                          # noqa: E402


def main():
    import torch
    F = np.zeros((2, 4, 4), np.float32)
    F[0] = np.arange(16).reshape(4, 4)
    yx = np.array([[0, 0], [15, 15], [5, 9]])                        # 16x16 image
    v = fs.sample_map(F, yx, 16, 16, torch)
    assert abs(v[0, 0] - 0) < 0.6 and abs(v[1, 0] - 15) < 0.6 and abs(v[2, 0] - 6) < 1.0, v[:, 0]
    print('1. sample_map picks the right grid cell          ok')

    gt = np.zeros((20, 20), int); gt[5:, :] = 3
    a = fs.draw_pixels(gt, 50, np.random.default_rng(fs.stem_seed('x1')))
    b = fs.draw_pixels(gt, 50, np.random.default_rng(fs.stem_seed('x1')))
    assert (a == b).all() and (gt[a[:, 0], a[:, 1]] > 0).all() and len(a) == 50
    print('2. pixel draw deterministic, labelled only       ok')

    rng = np.random.default_rng(0)
    classes = ['road', 'building', 'grass', 'tree', 'car', 'clutter']
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for d in ('pixels', 'sam3', 'dinov3'):
            (td / d).mkdir()
        cal = [f'c{i}' for i in range(20)]
        held = [f'h{i}' for i in range(30)]
        (td / 'meta.json').write_text(json.dumps(dict(classes=classes, bg=5, cal=cal, held=held)))
        centers = rng.normal(0, 1, (6, 32))
        for s in cal + held:
            g = rng.integers(1, 7, 300)
            text = rng.uniform(0, .3, (300, 6)); text[np.arange(300), g - 1] += .5
            gt_ = np.isin(g, [3, 4])
            text[gt_, 2] = rng.uniform(.4, .9, gt_.sum())                     # text can't tell
            text[gt_, 3] = rng.uniform(.4, .9, gt_.sum())
            feat = centers[g - 1] + rng.normal(0, .8, (300, 32))
            np.savez(td / 'pixels' / f'{s}.npz', yx=np.zeros((300, 2), int), gt=g)
            np.savez(td / 'sam3' / f'{s}.npz', text=text, vis=feat, fpn0=feat)
            np.savez(td / 'dinov3' / f'{s}.npz', feat=feat)
        (td / 'dinov3' / '_done').write_text('ok')
        r = subprocess.run([sys.executable, str(HERE / 'feature_screen.py'), 'analyse', '--out',
                            str(td), '--json', str(td / 'o.json')], capture_output=True, text=True)
        if r.returncode:
            print(r.stdout, r.stderr); raise SystemExit('analyse failed')
        j = json.loads((td / 'o.json').read_text())
        assert j['text']['auc'] < 0.6 and j['sam3_vis']['auc'] > 0.9, j
        assert j['sam3_vis']['auc_comb'] > j['text']['auc'] + 0.05
        assert 'P1** some text + α·proto gains ≥ +0.05 AUC: **HOLDS' in r.stdout
        print(f"3. analyse: text {j['text']['auc']:.3f} -> text+proto "
              f"{j['sam3_vis']['auc_comb']:.3f}, P1 HOLDS         ok")
    print('\nALL PASS')


if __name__ == '__main__':
    main()
