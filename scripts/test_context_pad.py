"""CPU checks for scripts/context_pad.py.

    python scripts/test_context_pad.py

A synthetic orthophoto is cut exactly as mmseg's ISPRS converters cut it (512 stride, edge tiles
shifted back inside the image, names ending in x0_y0_x1_y1). A fake model predicts each pixel's
class from its RGB value, and the class is a function of ABSOLUTE position, so every arm scores
100 mIoU only if the window is built and the prediction cropped back exactly right.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_pad as cp                                              # noqa: E402

NC = 6


def cut(img, lab, name, d, tile=512, order='xy'):
    H, W = lab.shape
    xs = list(range(0, W - tile, tile)) + [W - tile]
    ys = list(range(0, H - tile, tile)) + [H - tile]
    for y in ys:
        for x in xs:
            box = (x, y, x + tile, y + tile) if order == 'xy' else (y, x, y + tile, x + tile)
            stem = f'{name}_' + '_'.join(map(str, box))
            Image.fromarray(img[y:y + tile, x:x + tile]).save(d / 'img' / f'{stem}.png')
            Image.fromarray(lab[y:y + tile, x:x + tile]).save(d / 'ann' / f'{stem}.png')


def scene(H, W, rng):
    yy, xx = np.mgrid[0:H, 0:W]
    cls = ((yy // 97) * 7 + (xx // 131) * 3) % NC                    # position-dependent class
    img = np.stack([cls * 40 + 5, rng.integers(0, 256, (H, W)), (xx % 256)], -1).astype(np.uint8)
    lab = (cls + 1).astype(np.uint8)                                  # reduce_zero_label: 0 = ignore
    lab[rng.random((H, W)) < 0.01] = 0                                # some ignore pixels
    return img, lab


def fake_infer(img):
    return np.asarray(img)[..., 0].astype(np.int64) // 40             # recovers cls from R


def main():
    rng = np.random.default_rng(0)
    for order in ('xy', 'yx'):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'img').mkdir(), (d / 'ann').mkdir()
            for i, (H, W) in enumerate([(1100, 1300), (1536, 1030), (700, 2100)]):
                img, lab = scene(H, W, rng)
                cut(img, lab, f'area{i}', d, order=order)
            stems = sorted(p.stem for p in (d / 'img').glob('*.png'))
            out = d / 'out'
            got = cp.process(stems, d / 'img', d / 'ann', '.png', '.png', ['a', 'b', 'c', 'e', 'f'], 1024,
                             True, NC, fake_infer, out, lambda s: None)
            assert got == order, (got, order)
            for a in 'abcef':
                conf = sum(cp.load_arm(out, a).values())
                assert np.isclose(cp.miou(conf), 100.0), (a, cp.miou(conf))
                assert conf.sum() == sum((np.array(Image.open(d / 'ann' / f'{s}.png')) > 0).sum()
                                         for s in stems), 'scored pixel count differs from the tiles'
            print(f'1. box order {order!r} detected; arms a/b/c/e/f crop back exactly (mIoU 100, '
                  f'same {conf.sum()} scored px)')
            # a WRONG crop must be caught: shift the prediction by one pixel
            shifted = lambda im: np.roll(fake_infer(im), 1, axis=1)
            out2 = d / 'out2'
            cp.process(stems, d / 'img', d / 'ann', '.png', '.png', ['c'], 1024, True, NC,
                       shifted, out2, lambda s: None, order=order)
            assert cp.miou(sum(cp.load_arm(out2, 'c').values())) < 99.0
    print('1b. a one-pixel misalignment is detected (mIoU < 99)')

    # window geometry: inside the image, contains the tile, centred when possible
    for area_hw in [(6000, 6000), (1100, 1300), (700, 2100)]:
        AH, AW = area_hw
        for x0 in range(0, AW - 512 + 1, 97):
            for y0 in range(0, AH - 512 + 1, 89):
                wx0, wy0, ww, wh, ox, oy = cp.window((x0, y0, x0 + 512, y0 + 512), area_hw, 1024)
                assert 0 <= wx0 and wx0 + ww <= AW and 0 <= wy0 and wy0 + wh <= AH
                assert 0 <= ox and ox + 512 <= ww and 0 <= oy and oy + 512 <= wh
    print('2. every window lies inside its image and contains its tile')
    t = rng.integers(0, 256, (512, 512, 3)).astype(np.uint8)
    b = cp.arm_image('b', t, None, (0, 0, 1024, 1024, 100, 400))
    assert b.shape == (1024, 1024, 3) and np.array_equal(b[400:912, 100:612], t)
    print('3. arm b: tile at the same offset, mirror padding, no new content')
    canvas = rng.integers(0, 256, (1300, 1100, 3)).astype(np.uint8)
    donor = rng.integers(0, 256, (1200, 1500, 3)).astype(np.uint8)
    win = cp.window((300, 500, 812, 1012), canvas.shape[:2], 1024)
    wx0, wy0, ww, wh, ox, oy = win
    t = canvas[500:1012, 300:812]
    e = cp.arm_image('e', t, canvas, win, donor)
    f = cp.arm_image('f', t, canvas, win)
    for im in (e, f):
        assert im.shape == (wh, ww, 3) and np.array_equal(im[oy:oy + 512, ox:ox + 512], t)
    outside = np.ones((wh, ww), bool)
    outside[oy:oy + 512, ox:ox + 512] = False
    c = cp.arm_image('c', t, canvas, win)
    assert (e[outside] != c[outside]).any(-1).mean() > 0.9, 'arm e must not reuse the true context'
    assert len(np.unique(f[outside].reshape(-1, 3), axis=0)) == 1, 'arm f must be one flat colour'
    print('3b. arms e/f: true tile at the offset; e surroundings from ANOTHER image, f flat')

    # bootstrap/report arithmetic on a hand-built confusion
    c = np.array([[5, 1], [2, 8]])
    assert np.isclose(cp.miou(c), 100 * np.mean([5 / 8, 8 / 11]))
    print('4. mIoU arithmetic                                              ok')
    try:
        cp.parse('tile_without_box')
    except SystemExit:
        print('5. a name without a box is refused                              ok')
    print('\nALL PASS')


if __name__ == '__main__':
    main()
