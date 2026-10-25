"""Synthetic gate for scripts/gsd.py (prereg/predict_gsd.md). CPU, seconds.

Builds fake caches whose SAM 3 / CLIP gap is known, exports them, scores them, and checks that
  * degrade() is the identity at k = 1 and keeps the image size at k > 1;
  * the scene jackknife sees a declining gap as a decline (G1 ✅) and a flat one as flat (G1 ⛔);
  * G0 passes when the k = 1 cache equals its reference and fails when it does not;
  * a tile list that differs between pipelines fails G-t.
Prints GSD-SYNTH PASS on success.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gsd  # noqa: E402

CLASSES = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agricultural']


def fake_cache(d, stems, acc, seed, perturb=0.0):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i, s in enumerate(stems):
        r = np.random.default_rng(1000 + i)                 # same ground truth for every pipeline
        gt = r.integers(1, 8, size=(16, 16))
        right = rng.random((16, 16)) < acc + (perturb if i == 0 else 0)
        pred = np.where(right, gt - 1, rng.integers(0, 7, size=(16, 16)))
        np.savez_compressed(d / f'{s}.npz', conf=np.full((16, 16), 0.9, np.float16),
                            pred=pred.astype(np.uint8), gt=gt.astype(np.uint8), classes=np.array(CLASSES))
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0, classes=CLASSES, stride=1, prob_thd=0.5)))


def fake_json(path, A, B, C):
    path.write_text(json.dumps(dict(gate_ok=True, seeds=[dict(A_land=A, B_land=B, C_land=C)] * 3)))


def run(*args):
    return subprocess.run([sys.executable, str(HERE / 'gsd.py'), *args], check=True,
                          capture_output=True, text=True).stdout


def build(root, declining, ref_equal=True, break_tiles=False):
    res = root / 'res'
    (res / 'tiles').mkdir(parents=True, exist_ok=True)
    stems = [f'{b * 100 + j}' for b in range(10, 15) for j in range(20)]       # 5 LoveDA id blocks
    for k in gsd.LEVELS['loveda']:
        i = gsd.LEVELS['loveda'].index(k)
        sam = 0.95 - (0.08 * i if declining else 0.0)
        clip = 0.60 - (0.01 * i if declining else 0.0)
        for nm, acc, sd in ((gsd.SAM, sam, 1), (gsd.CLIP, clip, 2)):
            st = stems[:-1] if (break_tiles and nm == gsd.CLIP and k == 4) else stems
            c = root / f'c_{k}_{nm}'
            fake_cache(c, st, acc, sd + 10 * k)
            args = ['export', '--cache', str(c), '--tau', '0.5', '--grid', '2',
                    '--out', str(res / 'tiles' / f'loveda_x{k}_{nm}.npz')]
            if nm == gsd.SAM and k == 1:
                ref = root / 'ref'
                fake_cache(ref, stems, acc, sd + 10 * k, perturb=0.0 if ref_equal else -0.9)
                args += ['--ref-cache', str(ref)]
            run(*args)
            fake_json(res / f'loveda_x{k}_{nm}.json', 100 * acc, 100 * acc + 1.0, 100 * acc + 2.0)
    return res


def main():
    img = (np.random.default_rng(0).random((32, 40, 3)) * 255).astype(np.uint8)
    assert gsd.degrade(img, 1) is img
    d = gsd.degrade(img, 4)
    assert d.shape == img.shape and d.dtype == np.uint8
    flat = np.full((32, 40, 3), 77, np.uint8)
    assert (gsd.degrade(flat, 8) == 77).all()
    print('degrade: identity at k=1, size kept, constant preserved')

    with tempfile.TemporaryDirectory() as t:
        res = build(Path(t), declining=True)
        an, gates = gsd.analyse(res, ['loveda'])
        P = gsd.predictions_g4(res, gsd.predictions(an))
        assert gates['G0 loveda'].startswith('✅'), gates
        assert gates['G-t loveda'].startswith('✅'), gates
        assert P['G1 loveda'][0] == '✅', P['G1 loveda']
        assert P['G4 loveda'][0] == '✅', P['G4 loveda']
        print('declining gap: G1', P['G1 loveda'][1])
    with tempfile.TemporaryDirectory() as t:
        res = build(Path(t), declining=False)
        an, gates = gsd.analyse(res, ['loveda'])
        P = gsd.predictions(an)
        assert P['G1 loveda'][0] == '⛔', P['G1 loveda']
        print('flat gap: G1', P['G1 loveda'][1])
    with tempfile.TemporaryDirectory() as t:
        res = build(Path(t), declining=True, ref_equal=False)
        _, gates = gsd.analyse(res, ['loveda'])
        assert gates['G0 loveda'].startswith('⛔'), gates
        print('G0 catches a changed k=1 cache:', gates['G0 loveda'])
    with tempfile.TemporaryDirectory() as t:
        res = build(Path(t), declining=True, break_tiles=True)
        _, gates = gsd.analyse(res, ['loveda'])
        assert gates['G-t loveda'].startswith('⛔'), gates
        print('G-t catches a differing tile list:', gates['G-t loveda'])
    print('GSD-SYNTH PASS')


if __name__ == '__main__':
    main()
