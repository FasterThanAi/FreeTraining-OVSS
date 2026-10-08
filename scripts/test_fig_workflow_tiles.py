"""fig_workflow_tiles.py must apply exactly the deployed rules (CPU, ~3 min).

On a synthetic deployment written by student_distill.py --deploy-cfg-dir, the stages A, C and FS,
pooled over every held-out tile, must reproduce the per-class IoU the deployment predicted for
those rungs; then the script itself must run end to end (--auto) and write frames, sheet and GIF.

    python scripts/test_fig_workflow_tiles.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_workflow_tiles as fw                                   # noqa: E402
import student_fuse as sf                                         # noqa: E402

src = open(HERE / 'test_student_distill.py').read()
exec(src[:src.index('with tempfile.TemporaryDirectory()')].replace(
    "HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 40, seed=3)                              # noqa: F821 (from the exec)
    r = subprocess.run([sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn',
                        '--cache', str(cache), '--img-dirs', str(img), '--tau', '0.5', '--calib', '20',
                        '--seeds', '0', '--px', '400', '--iters', '40', '--batch', '2', '--crop', '64',
                        '--arch', 'segformer-b0', '--no-pretrained', '--skip-pl', '--out',
                        str(td / 'run'), '--deploy-cfg-dir', str(td / 'cfg'), '--base-cfg', 'cfg_syn.py'],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit('student_distill failed')
    pj = json.loads((td / 'run' / 'e2e_pred_s0.json').read_text())
    cfg = {k: fw.load_cfg(v) for k, v in pj['cfgs'].items()}
    nc, bg = len(pj['classes']), pj['bg']
    models = sf.load_students(cfg['FS']['student']['arch'], cfg['FS']['student']['ckpts'], nc, 'cpu')
    held = Path(pj['split']).read_text().split()
    C = {k: np.zeros((nc, nc), np.int64) for k in ('A', 'C', 'FS')}
    for s in held:
        z = np.load(cache / f'{s}.npz')
        raw, a, l2, c, stu, fs = fw.stages(z, fw.find_img([img], s), models, cfg, 0.5, bg, nc)
        g = z['gt'].astype(np.int64); m = g > 0
        for k, p in (('A', a), ('C', c), ('FS', fs)):
            C[k] += np.bincount((g[m] - 1) * nc + p[m], minlength=nc * nc).reshape(nc, nc)
    for k, M in C.items():
        iou = np.diag(M) / np.maximum(M.sum(0) + M.sum(1) - np.diag(M), 1) * 100
        d = np.max(np.abs(iou - np.array(pj[k]['pc'])))
        print(f'1. stage {k}: pooled over {len(held)} held-out tiles vs deployment prediction, '
              f'max per-class |diff| {d:.3f}')
        assert d < 0.5, (k, iou, pj[k]['pc'])
    out = td / 'frames'
    r = subprocess.run([sys.executable, str(HERE / 'fig_workflow_tiles.py'), '--pred-json',
                        str(td / 'run' / 'e2e_pred_s0.json'), '--cache', str(cache), '--img-dir', str(img),
                        '--tau', '0.5', '--auto', '2', '--scan', '10', '--min-classes', '1',
                        '--out', str(out), '--device', 'cpu'], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit('fig_workflow_tiles failed')
    t = json.loads((out / 'tiles.json').read_text())['tiles']
    stem = next(iter(t))
    for f in [f'{stem}_{k}.png' for k in range(8)] + [f'{stem}_sheet.png', f'{stem}.gif']:
        assert (out / f).exists(), f
    print(f'2. end to end: {len(t)} tiles, frames + sheet + gif written')
# ---- 3. the image folder is resolved from the deployed config, as eval.py resolves it
with tempfile.TemporaryDirectory() as td:
    seg = Path(td) / 'SegEarth-OV-3'
    (seg / 'configs').mkdir(parents=True)
    (seg / 'data' / 'pots' / 'img_dir' / 'val').mkdir(parents=True)
    (seg / 'configs' / 'cfg_base.py').write_text(
        "data_root = 'data/pots'\n"
        "test_dataloader = dict(dataset=dict(data_root=data_root, data_prefix=dict(img_path='img_dir/val',"
        " seg_map_path='ann_dir/val')))\n")
    (seg / 'configs' / 'cfg_x_e2e_A.py').write_text(
        "_base_ = './cfg_base.py'\ntest_dataloader = dict(dataset=dict(ann_file='/tmp/split.txt'))\n")
    got = fw.img_dir_from_cfg(seg / 'configs' / 'cfg_x_e2e_A.py')
    assert got == (seg / 'data' / 'pots' / 'img_dir' / 'val').resolve(), got
    print(f'3. image folder from the deployed config: {got.relative_to(Path(td).resolve())}')
print('fig_workflow_tiles: all checks passed ✅')
