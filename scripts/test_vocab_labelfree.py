"""Synthetic tests for vocab_labelfree.py. No real cache is read.

    python scripts/test_vocab_labelfree.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vocab_labelfree as V                                     # noqa: E402

RNG = np.random.default_rng(0)


def scene(n_tiles=12, side=64):
    """gt raw values: 1 = background, 2 = grass, 3 = tree (equal thirds, in blobs)."""
    out = []
    for _ in range(n_tiles):
        g = np.ones((side, side), np.uint8)
        g[:, side // 3: 2 * side // 3] = 2
        g[:, 2 * side // 3:] = 3
        out.append(np.roll(g, RNG.integers(side), axis=1))
    return out


def fire(gt, on, hi=0.85, lo=0.05):
    m = np.isin(gt, on)
    return np.where(m, hi, lo) + RNG.normal(0, 0.03, gt.shape)


def words_cache(d):
    """grass pool: `grass` (exclusive), `vegetation` (also fires on trees), `lawn` (weak).
    tree pool: `tree` only. bg pool: `background` (weak, like LoveDA's)."""
    d.mkdir(parents=True)
    words = ['background', 'vegetation', 'grass', 'lawn', 'tree']
    owner = [0, 1, 1, 1, 2]
    for i, gt in enumerate(scene()):
        W = np.stack([fire(gt, [1], 0.1, 0.02),
                      fire(gt, [2, 3], 0.85),
                      fire(gt, [2], 0.85),
                      fire(gt, [2], 0.35),
                      fire(gt, [3], 0.75)]).clip(0, 1).astype(np.float16)
        np.savez(d / f't{i:03d}.npz', words=W, gt=gt)
    pool = {'classes': ['background', 'grass', 'tree'], 'bg': 0, 'tau': 0.3,
            'pool': {'background': ['background'], 'grass': ['vegetation', 'grass', 'lawn'],
                     'tree': ['tree']},
            'reference_vocabularies': {
                'k1': {'background': ['background'], 'grass': ['vegetation'], 'tree': ['tree']},
                'published': {'background': ['background'], 'grass': ['vegetation'],
                              'tree': ['tree']}}}
    pf = d / 'pool.json'
    pf.write_text(json.dumps(pool))
    (d / '_meta.json').write_text(json.dumps(dict(
        pool_file=str(pf), classes=pool['classes'], bg=0, tau=0.3, words=words, owner=owner)))
    return pf


class A:
    words = pair = scales = pool = exclude_re = md = None
    px, limit, tau = 1024, 0, 0.3


def test_words():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / 'w'
        pf = words_cache(d)
        a = A(); a.words = str(d); a.pool = str(pf)
        res, info = V.run_words(a, log=lambda *x: None)
    e = res['arms']['exclusivity_from_k1']
    c = res['arms']['coverage_from_k1']
    k1 = res['ref']['k1']
    chosen = [info['words'][i] for i in e['vocab'][1]]
    assert chosen == ['grass'], chosen
    assert e['miou'] > k1['miou'] + 5, (e['miou'], k1['miou'])
    print(f'  ✅ exclusivity drops the colliding word and the weak one: grass pool -> {chosen}; '
          f'mIoU {k1["miou"]:.1f} -> {e["miou"]:.1f} (coverage keeps '
          f'{[info["words"][i] for i in c["vocab"][1]]}, {c["miou"]:.1f})')


def full_cache(d, names, grass_on, bg_idx=0):
    d.mkdir(parents=True)
    for i, gt in enumerate(scene()):
        L = np.stack([fire(gt, [1], 0.1, 0.02), fire(gt, grass_on, 0.85),
                      fire(gt, [3], 0.75)]).clip(0, 1).astype(np.float16)
        np.savez(d / f't{i:03d}.npz', logits=L, gt=gt, classes=np.array(names))
    (d / '_meta.json').write_text(json.dumps({'bg_idx': bg_idx}))


def test_pair():
    global RNG
    with tempfile.TemporaryDirectory() as t:
        RNG = np.random.default_rng(1)
        full_cache(Path(t) / 'a', ['background', 'vegetation', 'tree'], [2, 3])
        RNG = np.random.default_rng(1)
        full_cache(Path(t) / 'b', ['background', 'low vegetation', 'tree'], [2])
        a = A(); a.pair = [str(Path(t) / 'a'), str(Path(t) / 'b')]
        res, _ = V.run_pair(a, log=lambda *x: None)
    m = res['marg'][0]
    assert m['dE'] > 0 and m['dmiou'] > 0, m
    assert res['pick_E']['mask'] == (1,)
    assert res['untouched'] < 1e-3, res['untouched']
    print(f'  ✅ pair mode: swap {m["cls"]} ΔE {m["dE"]:+.4f}, ΔmIoU {m["dmiou"]:+.2f}, '
          f'untouched channels identical')


def test_scales():
    """True posteriors sum to one; the model reports p_c * a_c. Sum-to-one LS recovers 1/a."""
    n, k = 20000, 3
    p = RNG.dirichlet(np.ones(k) * 0.3, size=n)
    a = np.array([0.5, 2.0, 1.0])
    S = p * a
    w = V.nnls(S.T @ S, S.T @ np.ones(n))
    r = w * a
    assert np.allclose(r / r.mean(), 1, atol=0.02), r
    print(f'  ✅ sum-to-one scales recover the inverse distortion: w·a = {np.round(r / r.mean(), 3)}')


def test_miou_sink():
    """No catch-all: discards go to an unscored sink bg = nc."""
    S = np.array([[0.9, 0.1], [0.2, 0.1], [0.1, 0.8]], np.float32)
    gt = np.array([1, 1, 2], np.uint8)
    f, r, iou = V.miou_at(S, gt, 0.5, 2, 2)
    assert np.allclose(iou, [0.5, 1.0]), iou
    print(f'  ✅ unscored sink: per-class IoU {iou}')


if __name__ == '__main__':
    test_miou_sink()
    test_scales()
    test_words()
    test_pair()
    print('\nALL PASS')
