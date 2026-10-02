"""Tests for joint_grounding.py.

    python scripts/test_joint_grounding.py                       # CPU, no SAM 3 needed, ~10 s
    python scripts/test_joint_grounding.py --sam3-root ~/SegEarth-OV-3   # + a REAL SAM 3 graph
        (random weights, CPU; checks gate J0 and the readout end to end, ~1 min, needs no GPU)
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_grounding as jg                                           # noqa: E402


def test_attn_weights():
    import torch
    torch.manual_seed(0)
    for bf in (True, False):
        mha = torch.nn.MultiheadAttention(32, 4, batch_first=bf).eval()
        q = torch.randn(2, 50, 32) if bf else torch.randn(50, 2, 32)
        k = torch.randn(2, 9, 32) if bf else torch.randn(9, 2, 32)
        kpm = torch.zeros(2, 9, dtype=torch.bool)
        kpm[:, -2:] = True
        _, ref = mha(q, k, k, key_padding_mask=kpm, need_weights=True, average_attn_weights=True)
        got = jg.attn_weights(mha, q, k, kpm)
        assert torch.allclose(got, ref, atol=1e-5), (bf, (got - ref).abs().max())
    # the recorder observes without changing the output
    mha = torch.nn.MultiheadAttention(32, 4).eval()
    q, k = torch.randn(50, 1, 32), torch.randn(9, 1, 32)
    before = mha(q, k, k)[0]
    rec = jg.AttnRecorder({'m': mha})
    after = mha(query=q, key=k, value=k)[0]
    rec.close()
    assert torch.equal(before, after) and rec.weights['m'].shape == (50, 9)
    print('✓ recomputed attention == torch need_weights (both layouts, padding); hook is read-only')


def test_readout():
    tc = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    tp = np.array([0, 1, 2, 0, 1, 0, 1, 2, 3])
    tl = np.array([0, 0, 1, 0, 1, 0, 0, 0, 1], bool)
    W = np.zeros((4, 10))                           # last key = a non-class (geometry) token
    W[0, 1] = 1.0                                   # pixel 0 attends class 0's word
    W[1, 4] = 1.0                                   # pixel 1 -> class 1's end token
    W[2, :] = 0.1                                   # pixel 2 uniform
    W[3, 9] = 1.0                                   # pixel 3 only the geometry token
    import torch
    r = jg.readout(torch.tensor(W), tc, tp, tl, 3)
    for mode, M in r.items():
        assert np.allclose(M.sum(0), 1.0), mode
        assert np.allclose(M[:, 3], 1 / 3), mode      # only a non-class token -> uniform
    assert r['mean'][0, 0] == 1.0 and r['mean'][1, 1] == 1.0
    assert np.allclose(r['mean'][:, 2], 1 / 3)       # uniform per-token mass -> no length bias
    assert r['sum'][2, 2] > r['sum'][0, 2]            # sum DOES favour the longer phrase
    assert r['eot'][1, 1] == 1.0 and np.isclose(r['eot'][0, 0], 1 / 3)   # no EOT mass at px 0
    print('✓ readout: normalised over classes; `mean` removes phrase-length bias, `sum` does not')


def test_up():
    P = np.random.default_rng(0).random((3, 8, 8))
    U = jg.up(P, 64, 64)
    assert U.shape == (3, 64, 64)
    assert np.allclose(jg.up(np.ones((2, 8, 8)), 30, 50), 1.0)
    assert abs(U.mean() - P.mean()) < 0.02
    print('✓ upsampling')


def synth(tmp, n=12, nc=4, bg=3, seed=0):
    """Scores confuse classes 0/1 half the time; the 'joint attention' knows the truth."""
    rng = np.random.default_rng(seed)
    cache, pi = tmp / 'cache', tmp / 'pi'
    cache.mkdir()
    pi.mkdir()
    for t in range(n):
        blk = rng.integers(0, nc, (8, 8))                     # regions, as land cover is
        blk[:4] = rng.integers(0, 2, (4, 8))
        gt = np.kron(blk, np.ones((8, 8), int))
        S = np.full((nc, 64, 64), 0.05, np.float32)
        np.put_along_axis(S, gt[None], 0.8, 0)
        flip = (rng.random((64, 64)) < 0.5) & (gt < 2)        # a/b read as each other
        yy, xx = np.where(flip)
        S[gt[yy, xx], yy, xx] = 0.5
        S[1 - gt[yy, xx], yy, xx] = 0.7
        g0 = (gt + 1).astype(np.uint8)
        np.savez(cache / f'img_{t}.npz', logits=S.astype(np.float16), gt=g0)
        P = np.full((nc, 64, 64), 0.1)
        np.put_along_axis(P, gt[None], 0.7, 0)
        P = P / P.sum(0, keepdims=True)
        G = P.reshape(nc, 8, 8, 8, 8).mean((2, 4))        # what a 8x8 token grid would see
        np.savez(pi / f'img_{t}.npz', **{f'{s}_{m}': G.astype(np.float16)
                                          for s in jg.SOURCES for m in jg.MODES},
                 union=np.zeros((16, 16), np.float16), presence=np.float32(1))
    (pi / '_meta.json').write_text(json.dumps({'classes': ['a', 'b', 'c', 'other']}))
    (cache / '_meta.json').write_text(json.dumps({'classes': ['a', 'b', 'c', 'other'], 'bg_idx': bg}))
    return cache, pi


def test_analyze():
    with tempfile.TemporaryDirectory() as d:
        cache, pi = synth(Path(d))
        classes, bg, nc = ['a', 'b', 'c', 'other'], 3, 4
        R = jg.analyze(pi, cache, 0.1, bg, classes, levers=(np.ones(nc), None), log=lambda *_: None)
        ref = np.zeros((nc, nc), np.int64)
        for f in sorted(cache.glob('*.npz')):
            z = np.load(f)
            S, g = z['logits'].astype(np.float32), z['gt']
            pred = S.argmax(0)
            pred[S.max(0) < 0.1] = bg
            ref += jg.confusion(g, pred, nc)
        assert (R['conf']['A'] == ref).all() and (R['conf']['C'] == ref).all()
        miou = {k: np.nanmean(jg.ious(v)) for k, v in R['conf'].items()}
        assert miou['A+head-mean'] > miou['A'] + 5, miou
        assert miou['A+head-mean SHUFFLED'] < miou['A+head-mean'] - 5, miou
        assert R['auc'][('pi', 0, 1)] > R['auc'][('score', 0, 1)]
        text, _ = jg.report(R, classes, bg, 0.1)
        assert 'J1' in text and 'C+head-mean' in text
        print('✓ analyze: A == the published rule; a truthful readout helps, the shuffled one does not')


def test_real_sam3(root):
    """Random-weight SAM 3 on CPU: gate J0 and the readout through the real graph."""
    import torch
    root = Path(root).expanduser()
    sys.path.insert(0, str(root))
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from PIL import Image
    m = build_sam3_image_model(bpe_path=str(root / 'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
                               device='cpu', checkpoint_path=None, load_from_HF=False).eval()
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():                             # random init can contain NaN/garbage
        for n, p in m.named_parameters():
            if p.dim() > 1:
                p.normal_(0, 0.02, generator=g)
            elif 'weight' in n and ('norm' in n or 'ln' in n):
                p.fill_(1.0)
            else:
                p.zero_()
    proc = Sam3Processor(m, confidence_threshold=0.5, device='cpu')
    img = Image.fromarray((np.random.default_rng(0).random((300, 400, 3)) * 255).astype(np.uint8))
    with torch.no_grad():
        st = proc.set_image(img)
        mods = jg.target_modules(m)
        for w in ('tree', 'low vegetation'):
            ds, dp = jg.single_check(proc, st, w, 0, mods)
            assert ds < 1e-4 and dp < 1e-4, (w, ds, dp)
        res, union, pres = jg.joint_pass(proc, st, ['road', 'building', 'house', 'tree'],
                                         [0, 1, 1, 2], 3, mods)
    for k, v in res.items():
        assert v.shape == (3, 72, 72) and np.allclose(v.sum(0), 1, atol=1e-6), k
    assert union.shape == (300, 400) and np.isfinite(pres)
    print('✓ real SAM 3 graph: gate J0 passes, readout (3, 72, 72) sums to 1 per pixel')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sam3-root', default=None)
    a = ap.parse_args()
    test_attn_weights()
    test_readout()
    test_up()
    test_analyze()
    if a.sam3_root:
        test_real_sam3(a.sam3_root)
    print('\nALL PASS')
