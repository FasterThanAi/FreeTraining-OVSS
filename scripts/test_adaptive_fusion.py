"""The pre-registered adaptive rule (AG), its baselines (CW, FS+), and the UAVid-style inputs
(CPU, ~4 min).

1. Unit checks: the agreement table picks the right option per bin and falls back to the
   deployed α on ties; conf_gain is 1 where both models are equally confident.
2. student_distill --analysis --adaptive on the synthetic catch-all and sink datasets: every arm
   is scored, FS+ equals FS or the student alone exactly, and the analysis gate passes.
3. A STRIDED cache (labels at 1/2 of the image, like UAVid's stride 4) with augmented copies
   excluded by --exclude-re: the run completes, the augmented tiles never enter any split.

    python scripts/test_adaptive_fusion.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import student_analysis as sa                                     # noqa: E402

# ---- 1. units
r = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
names = ['a=0', 'a=1', 'SS']
corr = np.array([[0, 5, 9], [0, 5, 9], [0, 9, 1], [0, 9, 1], [3, 3, 3], [3, 3, 3], [9, 1, 1], [9, 1, 1]])
t = sa.fit_agreement_table(r, corr, names, 'a=1')
assert t['pick'] == ['SS', 'a=1', 'a=1', 'a=0'], t                 # bin 3 tie -> deployed a=1
assert sa.apply_table(t, 0.05) == 'SS' and sa.apply_table(t, 0.95) == 'a=0'
S = np.full((4, 3), 0.2, np.float32); S[:, 0] = 0.6
ls = np.log(np.tile(np.array([[0.6, 0.2, 0.2]]) / 1.0, (4, 1))).astype(np.float32)
g = sa.conf_gain(S, ls)
assert np.allclose(g, 1.0, atol=1e-5), g
print('1. agreement table and conf_gain: ok')


def run(cache, img, td, extra, tau):
    out = td / f'run_{cache.name}'
    cmd = [sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn', '--cache', str(cache),
           '--img-dirs', str(img), '--tau', str(tau), '--seeds', '0', '--px', '400', '--iters', '60',
           '--batch', '4', '--crop', '64', '--arch', 'tiny', '--no-pretrained', '--analysis', '--adaptive',
           '--out', str(out), '--json', str(td / 'o.json')] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:]); raise SystemExit('student_distill --adaptive failed')
    return json.loads((td / 'o.json').read_text()), (out / 'log.txt').read_text(), p.stdout


def check(j, txt, label):
    s0 = j['seeds'][0]; ad = s0['analysis']['adaptive']
    assert any(abs(ad['FSplus'] - v) < 1e-9 for v in (ad['FS'], ad['SS'])), ad
    assert 'ADAPTIVE |' in txt and 'AG: agreement quartile edges' in txt
    assert sum(ad['ag_choice'].values()) == s0['analysis']['tiles']
    print(f'{label}: FS {ad["FS"]:.2f} FS+ {ad["FSplus"]:.2f} CW {ad["CW"]:.2f} AG {ad["AG"]:.2f} '
          f'SS {ad["SS"]:.2f} | table {ad["table"]["pick"]}')


src = open(HERE / 'test_student_distill.py').read()
exec(src[:src.index('with tempfile.TemporaryDirectory()')].replace(
    "HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 40, seed=3)                              # noqa: F821 (from the exec)
    check(*run(cache, img, td, ['--calib', '15', '--skip-pl'], 0.6)[:2], '2a. catch-all')

    # ---- 3. strided labels + augmented copies: images at 2x the cache grid, '_flipped' copies
    sc = td / 'strided'; si = td / 'strided_img'
    sc.mkdir(); si.mkdir()
    (sc / '_meta.json').write_text((cache / '_meta.json').read_text())
    for f in sorted(cache.glob('*.npz')):
        z = dict(np.load(f))
        im = Image.open(img / f'{f.stem}.png')
        for tag in ('', '_flipped'):
            np.savez(sc / f'{f.stem}{tag}.npz', **z)
            im.resize((im.size[0] * 2, im.size[1] * 2), Image.NEAREST).save(si / f'{f.stem}{tag}.png')
    j, txt, out = run(sc, si, td, ['--calib', '15', '--skip-pl', '--exclude-re', '_(flipped|shifted)'], 0.6)
    cal = (td / 'run_strided' / 'split_calib.txt').read_text().split()
    ev = (td / 'run_strided' / 'split_eval.txt').read_text().split()
    assert not any('_flipped' in s for s in cal + ev) and len(cal) + len(ev) == 40, (len(cal), len(ev))
    assert '40 tiles dropped' in out, out[-800:]
    check(j, txt, '3. strided cache, augmented copies excluded')
import test_student_sink as ts                                     # noqa: E402  (its own checks run on import)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = ts.make_sink(td)
    check(*run(cache, img, td, ['--calib', '18', '--stratify-re', '^([a-z]+)', '--skip-pl'], 0.4)[:2],
          '2b. sink + stratified')
print('adaptive fusion + strided inputs: all checks passed ✅')
