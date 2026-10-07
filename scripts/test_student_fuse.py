"""Checks for student_fuse.py and the --deploy-cfg-dir chain (CPU, ~3 min).

1. student_fuse.student_logp == student_distill.predict_logp, to float precision.
2. fused_argmax agrees with proto_head.hist_split's argmax on float16-stored scores.
3. End to end without SAM 3: student_distill writes the A / C / FS configs; a simulator that
   applies EXACTLY what the patched segmentor does (load the configs, load the students through
   student_fuse, fused argmax, raw-score per-class threshold, bg_idx) must reproduce the
   predicted per-class IoU of every rung. This is the eval.py check minus the SAM 3 forward.

    python scripts/test_student_fuse.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import student_fuse as sf                                          # noqa: E402
from proto_head import hist_split                                  # noqa: E402
from segformer_lite import SegFormer                               # noqa: E402

torch.manual_seed(0)
rng = np.random.default_rng(0)

# ---- 1. the student's log-probabilities
with tempfile.TemporaryDirectory() as td:
    from PIL import Image
    p = Path(td) / 'x.png'
    Image.fromarray(rng.integers(0, 255, (48, 80, 3), dtype=np.uint8)).save(p)
    m = SegFormer(5, 'b0').eval()
    import student_distill as sd
    a = sd.predict_logp(m, p, torch)
    b = sf.student_logp(m, p).numpy()
    assert a.shape == b.shape == (5, 48, 80)
    print(f'1. student_logp vs predict_logp: max |diff| {np.abs(a - b).max():.2e}')
    assert np.abs(a - b).max() < 1e-5

# ---- 2. the argmax
nc, n = 6, 200_000
S = rng.random((n, nc)).astype(np.float16).astype(np.float32)
ls = np.log(rng.dirichlet(np.ones(nc), n)).astype(np.float32)
w = rng.uniform(0.4, 2.5, nc)
G = rng.integers(1, nc + 1, n).astype(np.int32)
for alpha in (0.0, 1.0, 2.0):
    H = hist_split(S, ls, G, w, alpha, nc, 200)
    ref = H.sum(axis=(0, 2))                                     # predictions per class
    pred = sf.fused_argmax(torch.from_numpy(S.T.reshape(nc, n, 1)), torch.from_numpy(ls.T.reshape(nc, n, 1)),
                           torch.tensor(w), alpha).numpy().ravel()
    got = np.bincount(pred, minlength=nc)
    print(f'2. alpha {alpha}: argmax counts differ by {np.abs(ref - got).sum()} of {n}')
    assert np.abs(ref - got).sum() <= n * 1e-4

# ---- 3. deploy chain on synthetic data
src = open(HERE / 'test_student_distill.py').read()
exec(src[:src.index('with tempfile.TemporaryDirectory()')].replace(
    "HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 40, seed=3)                              # noqa: F821 (from the exec)
    cfgd = td / 'configs'
    cmd = [sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn', '--cache', str(cache),
           '--img-dirs', str(img), '--tau', '0.5', '--calib', '20', '--seeds', '0', '--px', '400',
           '--iters', '40', '--batch', '2', '--crop', '64', '--arch', 'segformer-b0', '--no-pretrained',
           '--skip-pl', '--out', str(td / 'run'), '--deploy-cfg-dir', str(cfgd),
           '--base-cfg', 'cfg_syn.py']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('student_distill failed')
    pred = json.loads((td / 'run' / 'e2e_pred_s0.json').read_text())
    stems = (Path(pred['split'])).read_text().split()
    bg = pred['bg']
    for rung in ('A', 'C', 'FS'):
        ns = {}
        txt = Path(pred['cfgs'][rung]).read_text()
        exec(txt, ns)
        model = ns.get('model', {})
        assert ns['_base_'] == './cfg_syn.py' and ns['test_dataloader']['dataset']['ann_file'] == pred['split']
        tau = np.array(model['prob_thd']) if 'prob_thd' in model else np.full(4, 0.5)
        wv = torch.tensor(model['class_scale']) if 'class_scale' in model else None
        stu = None
        if 'student' in model:
            st = model['student']
            assert Path(st['fuse']).name == 'student_fuse.py'
            stu = sf.load_students(st['arch'], st['ckpts'], 4, 'cpu')
        C = np.zeros((4, 4), np.int64)
        for s in stems:
            z = np.load(cache / f'{s}.npz')
            seg = torch.from_numpy(z['logits'].astype(np.float32))          # what the segmentor holds
            if stu is not None:
                pr = sf.fused_argmax(seg, sf.ensemble_logp(stu, img / f'{s}.png'), wv, st['alpha'])
            elif wv is not None:
                pr = torch.argmax(seg * wv.view(-1, 1, 1), 0)
            else:
                pr = torch.argmax(seg, 0)
            mv = seg.gather(0, pr[None])[0]
            pr = pr.clone(); pr[mv < torch.from_numpy(tau).float()[pr]] = bg
            g = z['gt'].astype(np.int64); m = g > 0
            C += np.bincount((g[m] - 1) * 4 + pr.numpy()[m], minlength=16).reshape(4, 4)
        iou = np.diag(C) / np.maximum(C.sum(0) + C.sum(1) - np.diag(C), 1) * 100
        dmax = np.max(np.abs(iou - np.array(pred[rung]['pc'])))
        print(f'3. rung {rung}: simulated segmentor vs cache prediction, max per-class |diff| {dmax:.3f}')
        assert dmax < 0.5, (iou, pred[rung]['pc'])
print('student_fuse: all checks passed ✅')
