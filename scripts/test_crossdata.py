"""Synthetic end-to-end check for class_presence.py and crossdata_student.py (CPU, ~2 min).

Two source datasets with DIFFERENT class names and pixel sizes are mapped onto a 5-class target:
  srcA: clutter, redthing, greenthing, grass    -> background, red, green, ignore     (0.1 m, 64 px)
  srcB: reds, blues, cars                       -> red, blue, ignore                  (0.15 m images at
                                                    96 px, labels on a 48 px cache grid -> 0.3 m)
  target: background, red, green, blue, yellow  (0.3 m). `yellow` is in NO source.
Colours identify classes perfectly, so a student must learn them; the teacher swaps red/green on
30% of regions and cannot see the background, as SAM 3 cannot.

Checks: the presence numbers equal a direct count; arm A equals an independent numpy computation;
the A gate stops a run before training when it is wrong; the absent class is never predicted by
the student; α = 0 in the grid equals A; the student and the fusion beat A on land cover; a rerun
reloads the checkpoint; changed inputs on the same --out are refused.

    python scripts/test_crossdata.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
COL = {'background': (128, 128, 128), 'red': (200, 40, 40), 'green': (40, 200, 40),
       'blue': (40, 40, 200), 'yellow': (210, 200, 40), 'grass': (120, 160, 60), 'cars': (20, 20, 20)}
TGT = ['background', 'red', 'green', 'blue', 'yellow']
FAILS = []


def check(ok, msg):
    print(('  ok   ' if ok else '  FAIL ') + msg)
    if not ok:
        FAILS.append(msg)


def paint(lab_names, g, scale, rng):
    im = np.zeros(g.shape + (3,), np.float32)
    for i, n in enumerate(lab_names):
        im[g == i] = COL[n]
    im = im + 20 * rng.standard_normal(im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if scale != 1:
        im = np.asarray(Image.fromarray(im).resize((g.shape[1] * scale, g.shape[0] * scale), Image.NEAREST))
    return im


def blocks(rng, k, n_cls, p, size):
    b = rng.choice(n_cls, size=(k, k), p=p)
    return np.kron(b, np.ones((size // k, size // k), int))


def make_source(root, name, classes, colour_names, n, size, p, scale, seed):
    rng = np.random.default_rng(seed)
    cache, img = root / name / 'cache', root / name / 'img'
    cache.mkdir(parents=True); img.mkdir(parents=True)
    counts = np.zeros(len(classes) + 1, np.int64)
    for t in range(n):
        g = blocks(rng, 4, len(classes), p, size)
        g[0, 0] = -1                                              # one no-data pixel
        lab = (g + 1).astype(np.uint8)
        counts += np.bincount(lab.ravel(), minlength=len(classes) + 1)
        Image.fromarray(paint(colour_names, np.maximum(g, 0), scale, rng)).save(img / f'{name}{t:03d}.png')
        np.savez(cache / f'{name}{t:03d}.npz', gt=lab, classes=np.array(classes))
    return cache, img, counts


def make_target(root, n, seed):
    rng = np.random.default_rng(seed)
    cache, img = root / 'tgt' / 'cache', root / 'tgt' / 'img'
    cache.mkdir(parents=True); img.mkdir(parents=True)
    (cache / '_meta.json').write_text(json.dumps({'bg_idx': 0}))
    for t in range(n):
        g = blocks(rng, 4, 5, [0.3, 0.2, 0.2, 0.15, 0.15], 64)
        swap = np.kron(rng.random((4, 4)) < 0.3, np.ones((16, 16), bool)) & ((g == 1) | (g == 2))
        S = 0.1 + 0.1 * rng.random((5,) + g.shape)
        S[0] = 0.02                                               # an undetectable catch-all
        win = np.where(swap, 3 - g, g)                            # red<->green on swapped regions
        np.put_along_axis(S, win[None], 0.6 + 0.2 * rng.random((1,) + g.shape), 0)
        S = S.astype(np.float16)
        Image.fromarray(paint(TGT, g, 1, rng)).save(img / f'tgt{t:03d}.png')
        np.savez(cache / f'tgt{t:03d}.npz', logits=S, gt=(g + 1).astype(np.uint8),
                 pred=S.argmax(0).astype(np.uint8), conf=S.max(0), classes=np.array(TGT))
    return cache, img


def arm_a(cache, tau):
    """Independent: argmax, discard below τ (binned like the cache path) to background, mIoU."""
    C = np.zeros((5, 5), np.int64)
    for f in sorted(cache.glob('*.npz')):
        z = np.load(f)
        S = z['logits'].astype(np.float32); g = z['gt'].astype(int) - 1
        p = S.argmax(0); conf = np.take_along_axis(S, p[None], 0)[0]
        b = np.clip((conf * 200).astype(int), 0, 199)
        p = np.where((p != 0) & (b < int(round(tau * 200))), 0, p)
        m = g >= 0
        C += np.bincount(g[m] * 5 + p[m], minlength=25).reshape(5, 5)
    iou = np.diag(C) / np.maximum(C.sum(0) + C.sum(1) - np.diag(C), 1)
    return 100 * iou.mean(), 100 * iou[1:].mean()


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cA, iA, kA = make_source(td, 'srca', ['clutter', 'redthing', 'greenthing', 'grass'],
                             ['background', 'red', 'green', 'grass'], 40, 64, [0.3, 0.3, 0.25, 0.15], 1, 1)
    cB, iB, kB = make_source(td, 'srcb', ['reds', 'blues', 'cars'], ['red', 'blue', 'cars'],
                             40, 48, [0.4, 0.45, 0.15], 2, 2)
    cT, iT = make_target(td, 30, 3)
    mp = td / 'map.json'
    mp.write_text(json.dumps({
        'target_classes': TGT, 'target_gsd_m': 0.3,
        'map': {'clutter': 'background', 'redthing': 'red', 'greenthing': 'green', 'grass': 'ignore',
                'reds': 'red', 'blues': 'blue', 'cars': 'ignore', 'background': 'background',
                'red': 'red', 'green': 'green', 'blue': 'blue', 'yellow': 'yellow'},
        'gsd_m': {'srca': 0.1, 'srcb': 0.15}}))
    common = ['--map', str(mp), '--source', f'srca={cA}', '--source', f'srcb={cB}']

    print('class_presence.py')
    pj = td / 'presence.json'
    r = subprocess.run([sys.executable, str(HERE / 'class_presence.py'), *common,
                        '--img', f'srca={iA}', '--img', f'srcb={iB}', '--target-cache', str(cT),
                        '--json', str(pj), '--md', str(td / 'p.md'), '--csv', str(td / 'p.csv')],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit('class_presence.py failed')
    P = json.loads(pj.read_text())
    sA, sB = P['sources']['srca'], P['sources']['srcb']
    tA = {t['cls']: t for t in sA['target']}; tB = {t['cls']: t for t in sB['target']}
    check(tA['red']['px'] == kA[2] and tB['red']['px'] == kB[1], 'red pixel counts equal a direct count')
    check(abs(tA['green']['share'] - 100 * kA[3] / kA[1:].sum()) < 1e-9, 'green share equals a direct count')
    check(not tB['green']['present'] and tA['green']['present'], 'green present in srca only')
    check(P['summary']['yellow']['n_sources'] == 0 and P['summary']['red']['n_sources'] == 2,
          'yellow absent everywhere, red in 2 sources')
    check(abs(sA['ignored_share'] - 100 * kA[4] / kA[1:].sum()) < 1e-9, 'ignored share (grass) exact')
    check(abs(sA['grid_gsd_m'] - 0.1) < 1e-9 and abs(sB['grid_gsd_m'] - 0.3) < 1e-9,
          'grid ground size: 0.1 m, and 0.15 m x 96/48 = 0.3 m')
    check('Absent from every source: yellow' in (td / 'p.md').read_text(), 'report names the absent class')

    fA, rA = arm_a(cT, 0.5)
    base = [sys.executable, str(HERE / 'crossdata_student.py'), *common, '--img', f'srca={iA}',
            '--img', f'srcb={iB}', '--target-cache', str(cT), '--target-img-dirs', str(iT),
            '--tau', '0.5', '--arch', 'tiny', '--no-pretrained', '--iters', '300', '--batch', '8',
            '--crop', '32', '--lr', '3e-3', '--seeds', '0']

    print('crossdata_student.py: a wrong A gate must stop the run before training')
    r = subprocess.run(base + ['--scale', 'gsd', '--gate-a', f'{fA + 1:.2f}', '--out', str(td / 'bad')],
                       capture_output=True, text=True)
    check(r.returncode != 0 and 'GATE' in (r.stdout + r.stderr) and
          not list((td / 'bad' / 'models').glob('*.pt')), 'wrong gate is fatal and nothing was trained')

    for scale in ('gsd', 'native'):
        print(f'crossdata_student.py --scale {scale}')
        jf = td / f'{scale}.json'
        cmd = base + ['--scale', scale, '--gate-a', f'{fA:.2f}', '--out', str(td / scale), '--json', str(jf),
                      '--md', str(td / f'{scale}.md')]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print('\n'.join(r.stdout.splitlines()[-12:]))
        if r.returncode:
            print(r.stderr[-3000:]); sys.exit(f'crossdata_student.py --scale {scale} failed')
        J = json.loads(jf.read_text())
        m = J['mean']
        check(abs(m['A']['full'] - fA) < 0.01 and abs(m['A']['real'] - rA) < 0.01,
              f'A equals the independent computation ({m["A"]["full"]:.2f} vs {fA:.2f})')
        check(J['absent'] == ['yellow'], 'yellow recorded as absent')
        g0 = J['seeds'][0]['grid']['0.0']
        check(abs(g0['real'] - m['A']['real']) < 1e-9, 'α = 0 in the grid is exactly arm A')
        check(m['SS']['pc'][4] == 0.0, 'the student alone never predicts the absent class')
        tr = [1, 2, 3]                                           # the real classes it was trained on
        ss_t, a_t = np.mean([m['SS']['pc'][c] for c in tr]), np.mean([m['A']['pc'][c] for c in tr])
        check(ss_t > a_t + 10, f'student beats A on the classes it learned ({ss_t:.1f} > {a_t:.1f}); '
              f'on all of land cover it loses ({m["SS"]["real"]:.1f}), because it scores 0 on yellow')
        check(m['FZ']['real'] > m['A']['real'], f'fusion beats A ({m["FZ"]["real"]:.1f} > {m["A"]["real"]:.1f})')
        check(m['FO']['real'] >= m['FZ']['real'] - 1e-9, 'oracle α is at least the fixed α')
        check(m['FZ']['pc'][4] > 0, 'the fusion still finds the absent class through SAM 3')
        if scale == 'gsd':
            log = (td / 'gsd' / 'log.txt').read_text()
            check('scale factor 0.333-0.333' in log and 'scale factor 1.000-1.000' in log,
                  'gsd scale factors: srca 0.1/0.3, srcb 1')

    print('resume and stamp')
    r = subprocess.run(cmd, capture_output=True, text=True)
    check(r.returncode == 0 and 'loaded native_s0.pt' in r.stdout, 'a rerun reloads the checkpoint')
    r = subprocess.run([c if c != '300' else '301' for c in cmd], capture_output=True, text=True)
    check(r.returncode != 0 and 'different inputs' in (r.stdout + r.stderr), 'changed inputs on the same --out are refused')

    print('an unknown class name is fatal')
    bad = json.loads(mp.read_text()); del bad['map']['cars']
    (td / 'bad.json').write_text(json.dumps(bad))
    r = subprocess.run([sys.executable, str(HERE / 'class_presence.py'), '--map', str(td / 'bad.json'),
                        '--source', f'srcb={cB}'], capture_output=True, text=True)
    check(r.returncode != 0 and 'cars' in (r.stdout + r.stderr), 'missing map entry stops the run')

print()
if FAILS:
    sys.exit(f'{len(FAILS)} check(s) FAILED')
print('ALL CHECKS PASSED')
