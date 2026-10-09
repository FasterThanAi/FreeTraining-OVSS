"""student_distill.py on a DLRSD-shaped dataset, and its discard column (CPU, ~3 min).

1. NO catch-all, an unscored sink (bg_idx = n_classes), --stratify-re: the run completes, the
   calibration draw takes the same number of tiles from every stratum, and every arm is scored.
2. The reported discard rate of rung A equals a direct count on the cache (real-class pixels whose
   winning raw score is below the published τ), on the sink dataset AND on a catch-all dataset.

    python scripts/test_student_sink.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
NAMES = np.array(['field', 'house', 'water', 'tank'])
COL = np.array([[200, 180, 60], [200, 40, 40], [40, 40, 200], [220, 220, 220]], np.float32)
CATS = {'farm': [0, 1], 'harbor': [2, 3, 1], 'town': [1, 0], 'lake': [2, 0]}


def make_sink(root, per_cat=12, seed=0):
    rng = np.random.default_rng(seed)
    cache, img = root / 'cache', root / 'img'
    cache.mkdir(parents=True); img.mkdir()
    (cache / '_meta.json').write_text(json.dumps({'bg_idx': len(NAMES)}))
    for cat, cls in CATS.items():
        for i in range(per_cat):
            g = np.kron(rng.choice(cls, size=(4, 4)), np.ones((16, 16), int))
            im = COL[g] + 25 * rng.standard_normal(g.shape + (3,))
            Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(img / f'{cat}{i:02d}.tif')
            S = 0.05 + 0.1 * rng.random((len(NAMES),) + g.shape)
            np.put_along_axis(S, g[None], (0.05 + 0.6 * rng.random(g.shape))[None], 0)
            S = S.astype(np.float16)
            np.savez(cache / f'{cat}{i:02d}.npz', logits=S, gt=(g + 1).astype(np.uint8),
                     pred=S.argmax(0).astype(np.uint8), conf=S.max(0), classes=NAMES)
    return cache, img


def direct_discard(cache, stems, tau, bg):
    num = den = 0
    for s in stems:
        z = np.load(cache / f'{s}.npz')
        S = z['logits'].astype(np.float32); g = z['gt'].astype(np.int64) - 1
        pred = S.argmax(0); conf = S.max(0)
        m = (g >= 0) & (g != bg)
        disc = (pred == bg) | (conf < tau)
        num += int((disc & m).sum()); den += int(m.sum())
    return 100.0 * num / den


def run(cache, img, td, extra, tau):
    out = td / 'run'
    cmd = [sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn', '--cache', str(cache),
           '--img-dirs', str(img), '--tau', str(tau), '--seeds', '0', '--px', '400',
           '--iters', '60', '--batch', '4', '--crop', '64', '--arch', 'tiny', '--no-pretrained',
           '--out', str(out), '--json', str(td / 'o.json')] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('student_distill failed')
    return r.stdout, json.loads((td / 'o.json').read_text()), (out / 'log.txt').read_text()


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make_sink(td)
    log, j, txt = run(cache, img, td, ['--calib', '18', '--stratify-re', '^([a-z]+)'], 0.4)
    m = re.search(r'stratified split: (\d+) strata; ([\d-]+) calibration tiles', log)
    assert m and m.group(1) == '4' and m.group(2) == '4-5', log[-1500:]
    assert j['calib'] == 18 and j['eval'] == 48 - 18 and j['bg'] == len(NAMES)
    for k in ('A', 'C', 'FP', 'FS', 'SP', 'SS'):
        assert k in j['summary'], k
    cal = (td / 'run' / 'split_calib.txt').read_text().split()
    ev = (td / 'run' / 'split_eval.txt').read_text().split()
    cats = [re.match('^([a-z]+)', s).group(1) for s in cal]
    assert sorted(np.unique(cats, return_counts=True)[1].tolist()) == [4, 4, 5, 5], cats
    assert not set(cal) & set(ev) and len(ev) == 30
    d = direct_discard(cache, ev, 0.4, len(NAMES))
    assert abs(d - j['summary']['A']['discard']) < 0.02, (d, j['summary']['A']['discard'])
    print(f'1. sink + stratified: 4 strata, 4-5 tiles each, {j["eval"]} eval tiles, all arms scored; '
          f'discard A {j["summary"]["A"]["discard"]:.2f}% C {j["summary"]["C"]["discard"]:.2f}% '
          f'FS {j["summary"]["FS"]["discard"]:.2f}%')
    assert 'discard' not in j['summary']['SS']
    assert 'DISCARD |' in txt
    print(f'   rung A discard {j["summary"]["A"]["discard"]:.3f}% = direct count {d:.3f}%')

# ---- 2. a catch-all dataset (the student_distill fixture), group-free random split
src = open(HERE / 'test_student_distill.py').read()
exec(src[:src.index('with tempfile.TemporaryDirectory()')].replace(
    "HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 40, seed=3)                              # noqa: F821 (from the exec)
    log, j, txt = run(cache, img, td, ['--calib', '15', '--skip-pl'], 0.6)
    ev = (td / 'run' / 'split_eval.txt').read_text().split()
    d = direct_discard(cache, ev, 0.6, 0)
    assert abs(d - j['summary']['A']['discard']) < 0.02, (d, j['summary']['A']['discard'])
    print(f'2. catch-all dataset: rung A discard {j["summary"]["A"]["discard"]:.3f}% = direct count {d:.3f}%')
print('student_distill on a sink dataset: all checks passed ✅')
