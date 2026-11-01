"""Synthetic checks for gid_prepare.py (CPU, seconds). Prints GID-PREPARE-SELFTEST PASS.

  python scripts/test_gid_prepare.py [--upstream ~/SegEarth-OV-3/tools/dataset_converters/gid.py]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gid_prepare as gp  # noqa: E402

TEST = sorted(gp.TEST_IMAGES)
OTHER = ['GF2_PMS1__L1A0000000001-MSS1.tif', 'GF2_PMS1__L1A0000000002-MSS1.tif', 'GF2_PMS2__L1A0000000003-MSS2.tif']


def make(root, colour, rng, h=150, w=170):
    idir = root / 'Image__8bit_NirRGB'
    mdir = root / ('label_5classes' if colour else 'Annotation__index')
    idir.mkdir(parents=True)
    mdir.mkdir(parents=True)
    truth = {}
    for n in TEST + OTHER:
        img = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
        m = np.repeat(np.arange(6, dtype=np.uint8), h * w // 6 + 1)[:h * w].reshape(h, w)
        m = np.roll(m, rng.integers(0, h * w)).copy()
        Image.fromarray(img).save(idir / n)
        stem = n[:-4]
        if colour:
            Image.fromarray(np.array(gp.PALETTE, np.uint8)[m]).save(mdir / f'{stem}_label.tif')
        else:
            Image.fromarray(m).save(mdir / f'{stem}_5label.png')
        truth[stem] = (img, m)
    return truth


def run(args):
    r = subprocess.run([sys.executable, str(HERE / 'gid_prepare.py')] + args, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upstream', default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    assert gp.windows(150, 170, 64, 64) == [(y, y + 64, x, x + 64) for y in (0, 64, 86) for x in (0, 64, 106)]
    assert gp.windows(6800, 7200, 1024, 1024).__len__() == 56, 'a GID image must give 56 windows'
    with tempfile.TemporaryDirectory() as t:
        for colour in (False, True):
            root = Path(t) / ('c' if colour else 'i')
            truth = make(root, colour, rng)
            up = ['--upstream', a.upstream] if a.upstream else []
            code, log = run(['--gid-root', str(root), '--split', 'test', '--out', str(root / 'out_test'),
                             '--patch', '64', '--stride', '64'] + up)
            assert code == 0 and 'GID-PREPARE test DONE' in log, log
            if a.upstream and not colour:
                assert 'P0 | ours == SegEarth-OV3 converter' in log, log
            man = json.loads((root / 'out_test' / 'manifest.json').read_text())
            assert man["tiles"] == 30 * 9 and [i['name'] for i in man['images']] == TEST, man['tiles']
            for stem in (n[:-4] for n in TEST):
                img, m = truth[stem]
                for (y1, y2, x1, x2) in gp.windows(150, 170, 64, 64):
                    n = f'{stem}_{x1}_{y1}_64_64.png'
                    assert np.array_equal(np.array(Image.open(root / 'out_test' / 'images' / n)),
                                          img[y1:y2, x1:x2, [1, 2, 3]]), n
                    assert np.array_equal(np.array(Image.open(root / 'out_test' / 'labels' / n)), m[y1:y2, x1:x2]), n
            code, log = run(['--gid-root', str(root), '--split', 'train', '--out', str(root / 'out_train'),
                             '--patch', '64', '--stride', '64', '--every', '2'])
            assert code == 0, log
            man = json.loads((root / 'out_train' / 'manifest.json').read_text())
            assert [i['name'] for i in man['images']] == sorted(OTHER)[::2], man['images']
            assert not set(i['name'] for i in man['images']) & gp.TEST_IMAGES
        # the split comes from the masks: --list-needed, and a missing UNselected image changes nothing
        root = Path(t) / 'sel'
        make(root, False, rng)
        code, log = run(['--gid-root', str(root), '--list-needed', str(root / 'need.txt'), '--every', '2'])
        assert code == 0 and 'NEEDED | 30 test + 2 calibration' in log, log
        need = (root / 'need.txt').read_text().split()
        assert need == TEST + sorted(OTHER)[::2], need
        (root / 'Image__8bit_NirRGB' / sorted(OTHER)[1]).unlink()          # not selected
        code, log = run(['--gid-root', str(root), '--split', 'train', '--out', str(root / 'o'),
                         '--patch', '64', '--stride', '64', '--every', '2'])
        assert code == 0, log
        man = json.loads((root / 'o' / 'manifest.json').read_text())
        assert [i['name'] for i in man['images']] == sorted(OTHER)[::2], man['images']
        (root / 'Image__8bit_NirRGB' / sorted(OTHER)[0]).unlink()          # selected: fatal, not re-picked
        code, log = run(['--gid-root', str(root), '--split', 'train', '--out', str(root / 'o2'),
                         '--patch', '64', '--stride', '64', '--every', '2'])
        assert code != 0 and '--list-needed' in log, log
        # a colour outside the palette is fatal
        root = Path(t) / 'bad'
        make(root, True, rng)
        f = root / 'label_5classes' / f'{TEST[0][:-4]}_label.tif'
        m = np.array(Image.open(f))
        m[0, 0] = (7, 7, 7)
        Image.fromarray(m).save(f)
        code, log = run(['--gid-root', str(root), '--split', 'test', '--out', str(root / 'o'),
                         '--patch', '64', '--stride', '64'])
        assert code != 0 and 'outside the GID5 palette' in log, log
        # a missing test image is fatal
        root = Path(t) / 'miss'
        make(root, False, rng)
        (root / 'Image__8bit_NirRGB' / TEST[0]).unlink()
        code, log = run(['--gid-root', str(root), '--split', 'test', '--out', str(root / 'o'),
                         '--patch', '64', '--stride', '64'])
        assert code != 0 and 'test images' in log, log
    print('GID-PREPARE-SELFTEST PASS')


if __name__ == '__main__':
    main()
