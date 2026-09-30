"""Checks for the end-to-end prototype head. CPU.

    python scripts/test_proto_e2e.py

1. The segmentor's proto_argmax (extracted from reference/segearthov3_segmentor.py, since
   importing the file needs mmseg and SAM 3) makes the SAME decision as the cache
   arithmetic the results were computed with (feature_screen.sample_map + cosines +
   proto_head.hist_split's argmax), pixel for pixel; alpha = 0 with w = 1 is a plain argmax.
2. proto_deploy.py on a synthetic set: fits on the calibration tiles only, predicts
   C' > C where the features carry information, writes three configs that compile and
   point at the right prototype file, and refuses a vocabulary with the wrong length.
"""
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import feature_screen as fs                                           # noqa: E402
import test_proto_head as tph                                         # noqa: E402

SEG = HERE.parent / 'reference' / 'segearthov3_segmentor.py'


def load_proto_argmax():
    tree = ast.parse(SEG.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'proto_argmax')
    ns = {'torch': torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SEG), 'exec'), ns)
    return ns['proto_argmax']


def check_segmentor():
    proto_argmax = load_proto_argmax()
    rng = np.random.default_rng(0)
    nc, Cf, h0, w0, H, W = 6, 32, 9, 9, 40, 36
    vis = torch.tensor(rng.normal(0, 1, (Cf, h0, w0)), dtype=torch.bfloat16)
    P = rng.normal(0, 1, (nc, Cf))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = rng.random((nc, H, W)).astype(np.float32)
    S[:, :3] = 0                                                       # zero scores
    w = np.exp(rng.normal(0, .5, nc))
    for alpha in (0.0, 16.0, 32.0):
        pipe = proto_argmax(torch.tensor(S), vis, torch.tensor(P), alpha,
                            torch.tensor(w, dtype=torch.float32)).numpy()
        # the cache path: vis saved as float16, sampled at pixel centres, cosine as float16
        ys, xs = np.mgrid[0:H, 0:W]
        yx = np.stack([ys.ravel(), xs.ravel()], 1)
        f = fs.sample_map(vis.float().numpy().astype(np.float16).astype(np.float32), yx, H, W, torch)
        cos = fs.cosines(f, P).astype(np.float16).astype(np.float32)
        Sf = S.reshape(nc, -1).T
        L = np.log(np.maximum(Sf, 1e-12)) + np.log(w) + alpha * cos
        cache = np.argmax(L, 1).reshape(H, W)
        agree = (pipe == cache).mean()
        assert agree >= 0.999, (alpha, agree)
        print(f'1. segmentor == cache arithmetic at alpha {alpha:>4}: {100 * agree:.2f}% of pixels')
    plain = proto_argmax(torch.tensor(S[:, 3:]), vis, torch.tensor(P), 0.0).numpy()
    assert np.array_equal(plain, S[:, 3:].argmax(0))
    print('1b. alpha = 0, w = 1 is a plain argmax                        ok')


def build_cal(d):
    """Calibration-tile caches in the layout proto_head run --tiles cal writes."""
    rng = np.random.default_rng(7)
    fmeta = json.loads((d / 'feat' / 'meta.json').read_text())
    held_T = sorted((d / 'sep' / 'T').glob('*.npz'))
    for dd in (d / 'sep_cal' / 'T', d / 'out_cal' / 'vis'):
        dd.mkdir(parents=True)
    (d / 'sep_cal' / 'T' / '_meta.json').write_text((d / 'sep' / 'T' / '_meta.json').read_text())
    for i, s in enumerate(fmeta['cal']):                  # reuse held-out tiles' structure
        src = held_T[i % len(held_T)]
        z = dict(np.load(src))
        z['logits'] = (z['logits'].astype(np.float32) + rng.uniform(0, .02, z['logits'].shape)
                       ).astype(np.float16)
        np.savez(d / 'sep_cal' / 'T' / f'{s}.npz', **z)
        v = np.load(d / 'out' / 'vis' / f'{src.stem}.npz')
        np.savez(d / 'out_cal' / 'vis' / f'{s}.npz', vis=v['vis'], size=v['size'])
    (d / 'out_cal' / 'vis' / '_done').write_text('ok')


def deploy(d, cls_lines=6):
    cfgd = d / 'SegEarth-OV-3' / 'configs'
    cfgd.mkdir(parents=True, exist_ok=True)
    (cfgd / 'cfg_x.py').write_text("model = dict(type='SegEarthOV3Segmentation')\n")
    (cfgd / 'cls_x.txt').write_text('\n'.join(tph.CLASSES[:cls_lines]) + '\n')
    return subprocess.run([sys.executable, str(HERE / 'proto_deploy.py'), '--name', 'x',
                           '--tau', '0.1', '--feat', str(d / 'feat'), '--sep-cal',
                           str(d / 'sep_cal'), '--out-cal', str(d / 'out_cal'), '--sep',
                           str(d / 'sep'), '--out', str(d / 'out'), '--base-cfg', 'cfg_x.py',
                           '--cls-file', 'cls_x.txt', '--configs', str(cfgd), '--subsample', '200',
                           '--md', str(d / 'pred.md')], capture_output=True, text=True)


def main():
    check_segmentor()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / 'inf'
        tph.build(d, True)
        build_cal(d)
        r = deploy(d)
        if r.returncode:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise SystemExit('proto_deploy failed')
        j = json.loads((d / 'pred.json').read_text())
        assert j['alpha'] > 0 and j['pred']['Cp'][0] > j['pred']['C'][0] + 1.0, j['pred']
        cfgd = d / 'SegEarth-OV-3' / 'configs'
        for k, name in j['configs'].items():
            text = (cfgd / name).read_text()
            compile(text, name, 'exec')
            assert "_base_ = './cfg_x.py'" in text and 'ann_file=' in text
            assert ('proto_path' in text) == (k == 'Cp')
        P = np.load(cfgd / 'protos_x.npz')['P']
        assert P.shape == (6, 16) and np.allclose(np.linalg.norm(P, axis=1), 1)
        held = (Path(j['split'])).read_text().split()
        cal = json.loads((d / 'feat' / 'meta.json').read_text())['cal']
        assert len(held) == 25 and not set(held) & set(cal)
        print(f"2. deploy: alpha {j['alpha']}, predicted C {j['pred']['C'][0]:.2f} -> "
              f"C' {j['pred']['Cp'][0]:.2f}; 3 configs compile; split disjoint from calibration  ok")
        r = deploy(d, cls_lines=5)
        assert r.returncode and 'lines' in (r.stdout + r.stderr)
        print('2b. a vocabulary of the wrong length is refused                ok')
    print('\nALL PASS')


if __name__ == '__main__':
    main()
