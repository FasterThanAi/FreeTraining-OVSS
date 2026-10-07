"""Synthetic end-to-end check for student_distill.py (CPU, tiny student, ~2 min).

The teacher confuses classes 1 and 2 on 30% of regions (it scores the wrong one higher there),
while the IMAGE colour separates them perfectly. A student trained on the teacher's
pseudo-labels sees the right label 70% of the time for each colour, so it learns the colour and
should beat the teacher once fused: FP > C. A student trained on true labels (SUP) must do so too.
And the teacher's levers cannot fix a region-level confusion, so C stays well below 100.

    python scripts/test_student_distill.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASSES = np.array(['background', 'red', 'green', 'blue'])
COL = np.array([[128, 128, 128], [200, 40, 40], [40, 200, 40], [40, 40, 200]], np.float32)


def make(root, n, seed=0):
    rng = np.random.default_rng(seed)
    cache, img = root / 'cache', root / 'img'
    cache.mkdir(parents=True); img.mkdir()
    (cache / '_meta.json').write_text(json.dumps({'bg_idx': 0}))
    for t in range(n):
        blocks = rng.choice(4, size=(4, 4), p=[0.25, 0.3, 0.3, 0.15])
        conf_blk = rng.random((4, 4)) < 0.3
        g = np.kron(blocks, np.ones((16, 16), int))
        cf = np.kron(conf_blk, np.ones((16, 16), bool))
        im = COL[g] + 25 * rng.standard_normal(g.shape + (3,))
        Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(img / f't{t:04d}.png')
        S = 0.15 + 0.08 * rng.random((4,) + g.shape)
        S[0] = 0.05                                                  # undetectable catch-all
        np.put_along_axis(S, g[None], 0.55 + 0.1 * rng.random((1,) + g.shape), 0)
        swap = cf & ((g == 1) | (g == 2))
        other = np.where(g == 1, 2, 1)
        np.put_along_axis(S, np.where(swap, other, g)[None],
                          np.where(swap, 0.7, np.take_along_axis(S, g[None], 0)[0])[None], 0)
        S = S.astype(np.float16)
        np.savez(cache / f't{t:04d}.npz', logits=S, gt=(g + 1).astype(np.uint8),
                 pred=S.argmax(0).astype(np.uint8), conf=S.max(0), classes=CLASSES)
    return cache, img


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 90, seed=3)
    out = td / 'out.json'
    cmd = [sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn', '--cache', str(cache),
           '--img-dirs', str(img), '--tau', '0.5', '--calib', '30', '--seeds', '0', '--px', '600',
           '--iters', '250', '--batch', '8', '--crop', '64', '--lr', '3e-3', '--arch', 'tiny',
           '--no-pretrained', '--out', str(td / 'run'), '--json', str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print('\n'.join(r.stdout.splitlines()[-30:]))
    if r.returncode:
        print(r.stderr[-4000:])
        raise SystemExit('script failed')
    j = json.loads(out.read_text())['summary']
    print({k: round(v['real'], 2) for k, v in j.items()})
    assert j['C']['real'] < 90, j['C']                       # the teacher keeps its region confusion
    assert j['FP']['real'] > j['C']['real'] + 3, (j['FP'], j['C'])
    assert j['FS']['real'] > j['C']['real'] + 3, (j['FS'], j['C'])
    assert j['SS']['real'] > 80, j['SS']
    # resumability: a second run loads checkpoints and reproduces the numbers
    r2 = subprocess.run(cmd, capture_output=True, text=True)
    assert r2.returncode == 0 and 'loaded' in r2.stdout, r2.stdout[-2000:]
    j2 = json.loads(out.read_text())['summary']
    assert abs(j2['FP']['real'] - j['FP']['real']) < 1e-6, (j2['FP'], j['FP'])
    # group-disjoint split: calibration takes whole groups of 10 tiles, and no evaluation tile
    # shares a group with a calibration tile
    cmd_g = [c for c in cmd] + ['--group-block', '10']
    cmd_g[cmd_g.index('--out') + 1] = str(td / 'run_g')
    r3 = subprocess.run(cmd_g, capture_output=True, text=True)
    assert r3.returncode == 0, r3.stdout[-2000:] + r3.stderr[-2000:]
    line = [l for l in r3.stdout.splitlines() if 'group-disjoint split' in l][0]
    print(line.strip())
    assert '9 groups; calibration from 3' in line and 'evaluation 60 tiles' in line, line
    # --skip-pl: SUP students only, same SUP numbers as the full run (same seed, same halves)
    cmd_s = [c for c in cmd] + ['--skip-pl']
    cmd_s[cmd_s.index('--out') + 1] = str(td / 'run_s')
    cmd_s[cmd_s.index('--json') + 1] = str(td / 's.json')
    r4 = subprocess.run(cmd_s, capture_output=True, text=True)
    assert r4.returncode == 0, r4.stdout[-2000:] + r4.stderr[-2000:]
    js = json.loads((td / 's.json').read_text())['summary']
    assert 'FP' not in js and 'SP' not in js, js.keys()
    assert abs(js['SS']['real'] - j['SS']['real']) < 0.5, (js['SS'], j['SS'])
    print('skip-pl:', {k: round(v['real'], 2) for k, v in js.items()})
print('student_distill: all checks passed ✅')
