"""student_distill.py --analysis on synthetic data (CPU, ~3 min).

The analysis is fatal unless its per-pixel A / C / FS / FP / SS confusions equal the histogram
path exactly, so a completed run already passes that gate. On top of it this checks, on a
catch-all dataset (with the PL student) and on a sink dataset (stratified draw):
  - the recovery table's discard columns equal the run's own discard rates;
  - recovered − newly discarded == discard_A − discard_X (the accounting identity);
  - the pixel oracle is never below the deployed FS, and α = 0 in the fixed table equals C.

    python scripts/test_student_analysis.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def run(cache, img, td, extra, tau):
    out = td / 'run'
    cmd = [sys.executable, str(HERE / 'student_distill.py'), '--name', 'syn', '--cache', str(cache),
           '--img-dirs', str(img), '--tau', str(tau), '--seeds', '0', '--px', '400', '--iters', '60',
           '--batch', '4', '--crop', '64', '--arch', 'tiny', '--no-pretrained', '--analysis',
           '--out', str(out), '--json', str(td / 'o.json')] + extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit('student_distill --analysis failed')
    return json.loads((td / 'o.json').read_text()), (out / 'log.txt').read_text()


def check(j, txt, label):
    s0 = j['seeds'][0]; an = s0['analysis']
    assert an['gate'].startswith('per-pixel == histogram')
    for x, v in an['recovery'].items():
        assert abs(v['discard_A'] - s0['A']['discard']) < 1e-6, (x, v['discard_A'], s0['A']['discard'])
        assert abs(v['discard_X'] - s0[x]['discard']) < 1e-6, (x, v['discard_X'], s0[x]['discard'])
        assert abs((v['recovered'] - v['newly']) - (v['discard_A'] - v['discard_X'])) < 1e-6
    assert abs(an['fixed']['a=0'] - s0['C']['real']) < 1e-9
    assert an['pixel_oracle'] >= s0['FS']['real'] - 1e-9
    assert 'ANALYSIS |' in txt and 'RECOVERY vs A' in txt
    print(f'{label}: gate exact; FS {s0["FS"]["real"]:.2f} SS {s0["SS"]["real"]:.2f} | tile oracle '
          f'{an["tile_oracle"]:.2f} pixel oracle {an["pixel_oracle"]:.2f} | recovery '
          + ', '.join(f'{x} {v["recovered"]:.1f}% at {v["correct"]:.0f}% correct' for x, v in an['recovery'].items()))


src = open(HERE / 'test_student_distill.py').read()
exec(src[:src.index('with tempfile.TemporaryDirectory()')].replace(
    "HERE = Path(__file__).resolve().parent", f"HERE = Path({str(HERE)!r})"))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = make(td, 40, seed=3)                              # noqa: F821 (from the exec)
    check(*run(cache, img, td, ['--calib', '15'], 0.6), '1. catch-all + PL')
import test_student_sink as ts                                     # noqa: E402  (its checks run on import)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache, img = ts.make_sink(td)
    check(*run(cache, img, td, ['--calib', '18', '--stratify-re', '^([a-z]+)', '--skip-pl'], 0.4),
          '2. sink + stratified')
print('student_distill --analysis: all checks passed ✅')
