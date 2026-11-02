"""Synthetic checks for scripts/label_value.py (CPU, ~1-2 min).

1. lev(): 0 when already there, inf when never, exact grid points, interpolation in between.
2. End to end through the real fair_eval.py records: gates V0/V1/V2 pass; a method whose scores
   equal its predecessor's has LEV 0; a perfect successor is out of reach (LEV > 200).
3. The scorer runs on the result.
Prints LABEL-VALUE-SELFTEST PASS.
"""
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from label_value import lev                                   # noqa: E402

CLASSES = np.array(['background', 'building', 'road', 'water'])
NC, H = 4, 32


def unit():
    ns = [0, 5, 10, 25, 50, 100, 200]
    c = [10, 11, 12, 13, 14, 15, 16]
    assert lev(c, 9.5, ns) == 0 and lev(c, 10, ns) == 0
    assert lev(c, 16.5, ns) == math.inf
    assert abs(lev(c, 13, ns) - 25) < 1e-9
    assert abs(lev(c, 10.5, ns) - 2.5) < 1e-9                     # linear between 0 and 5
    v = lev(c, 13.5, ns)
    assert abs(v - math.sqrt(25 * 50)) < 1e-6                     # log-linear midpoint
    print('  1. lev(): 0, inf, grid points and interpolation ✓')


def cache(d, quality, seed, perfect=False, prefix=''):
    rng = np.random.default_rng(seed)
    d.mkdir(parents=True)
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0, stride=1, prob_thd=0.5)))
    g_rng = np.random.default_rng(99)                             # same ground truth for every method
    for s in range(10):
        for t in range(12):
            gt = g_rng.integers(1, NC + 1, (H, H)).astype(np.uint8)
            if perfect:
                L = np.zeros((NC, H, H)) + 0.01
                for c in range(NC):
                    L[c][gt == c + 1] = 0.99
            else:
                L = rng.random((NC, H, H)) * 0.6
                hit = rng.random((H, H)) < quality
                for c in range(NC):
                    L[c][(gt == c + 1) & hit] += 0.45 * (0.5 + c / NC)   # uneven per-class calibration
                L = np.clip(L, 0, 1)
            np.savez(d / f'{prefix}{s}_{t:03d}_x.npz', logits=L.astype(np.float16), gt=gt, classes=CLASSES)


def batch_unit():
    """land_batch on each histogram of a batch equals land() on it, with a scored catch-all and with a sink."""
    from label_value import land, land_batch, suffix_sums
    rng = np.random.default_rng(5)
    for nc, bg in ((5, 0), (5, 3), (4, 4)):
        Hb = rng.integers(0, 50, (6, nc, nc, 200)).astype(np.int64)
        S = suffix_sums(Hb.astype(np.float64))
        real = [c for c in range(nc) if c != bg]
        for _ in range(5):
            t = rng.random(nc)
            got = land_batch(S, t, bg, real)
            want = np.array([land(Hb[b], t, bg, real) for b in range(6)])
            assert np.allclose(got, want, atol=1e-9), (nc, bg, got, want)
    print('  0. land_batch == land on every histogram (catch-all first, catch-all inside, sink) ✓')


def main():
    batch_unit()
    unit()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        spec = {'MaskCLIP': (0.35, 1, False), 'SCLIP': (0.35, 1, False), 'SegEarth-OV': (0.55, 2, False),
                'SegEarth-OV3': (0, 0, True)}
        for m, (q, sd, pf) in spec.items():
            cache(root / m, q, sd, pf)
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'fair_eval.py'), '--cache', str(root / m),
                                '--name', m, '--dataset', 'loveda', '--calib', '40', '--group-re', r'^(\d+)_',
                                '--subsample', '300', '--w-steps', '3', '--w-rounds', '1',
                                '--json', str(root / 'fair' / f'loveda_{m}.json')], capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        out = root / 'lv' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--json', str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o = json.loads(out.read_text())
        cells = {(c['older'], c['newer']): c for c in o['cells']}
        assert cells[('MaskCLIP', 'SCLIP')]['lev'] == 0, cells[('MaskCLIP', 'SCLIP')]
        assert cells[('SegEarth-OV', 'SegEarth-OV3')]['lev'] == math.inf
        assert all(g['ok'] for g in o['gates'].values()), o['gates']
        print(f"  2. gates pass; identical successor LEV 0; perfect successor LEV >200; lineage "
              f"MaskCLIP -> SegEarth-OV LEV {cells[('MaskCLIP', 'SegEarth-OV')]['lev']} ✓")
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'score', '--dir',
                            str(root / 'lv'), '--md', str(root / 'lv' / 'S.md')], capture_output=True, text=True)
        assert r.returncode == 0 and 'L3' in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        print('  3. scorer runs and flags a partial set ✓')
        # 4. separate calibration split (Vaihingen/UAVid layout), train cache found under the re-cache name
        import shutil
        for m, (q, sd, pf) in spec.items():
            cache(root / 'v' / m, q, sd, pf)
            cache(root / 't' / m, q, sd + 10, pf, prefix='t')
            r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'fair_eval.py'), '--cache', str(root / 'v' / m),
                                '--cal-cache', str(root / 't' / m), '--name', m, '--dataset', 'vaihingen',
                                '--calib', '40', '--subsample', '300', '--w-steps', '3', '--w-rounds', '1',
                                '--json', str(root / 'fair2' / f'vaihingen_{m}.json')], capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        alt = root / 'alt'
        (alt / 'vaihingen_SCLIP_train').mkdir(parents=True)
        shutil.move(str(root / 't' / 'SCLIP'), str(alt / 'vaihingen_SCLIP_train' / 'cache'))
        out2 = root / 'lv' / 'vaihingen.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'vaihingen',
                            '--fair-json', str(root / 'fair2' / '*.json'), '--alt-root', str(alt), '--reps', '3',
                            '--ns', '0', '5', '10', '200', '--json', str(out2)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o2 = json.loads(out2.read_text())
        c2 = {(c['older'], c['newer']): c for c in o2['cells']}
        assert c2[('MaskCLIP', 'SCLIP')]['lev'] == 0 and c2[('SegEarth-OV', 'SegEarth-OV3')]['lev'] == math.inf
        assert o2['gates']['SCLIP']['recached'] and all(g['ok'] for g in o2['gates'].values())
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'score', '--dir',
                            str(root / 'lv'), '--md', str(root / 'lv' / 'S2.md')], capture_output=True, text=True)
        assert r.returncode == 0 and 'L6' in r.stdout, r.stdout[-1500:]
        print('  4. separate calibration split: draws and gates reproduce, re-cached train split found, v2 scorer runs ✓')
        # 5. robustness mode (prereg/predict_price_robustness.md): R0 identity gate, intervals, gap, firing
        out3 = root / 'rob' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--boot', '30', '--scene-re', r'^(\d+)_', '--json', str(out3)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o3 = json.loads(out3.read_text())
        c3 = {(c['older'], c['newer']): c for c in o3['cells']}
        for k, c in c3.items():
            assert c['lev'] == cells[k]['lev'] or (math.isinf(c['lev']) and math.isinf(cells[k]['lev'])), k
            assert len(c['lev_boot']) == 30 and len(c['gap']) == 4
            lo, hi = c['lev_ci']
            assert lo <= hi
        assert set(o3['fire']) == set(o['methods']) and all(0 <= v <= 1 for v in o3['fire'].values())
        print('  5. robustness mode: identity resample reproduces every LEV, intervals ordered, firing in [0, 1] ✓')
        # 6. --cal-split with (conf, pred) caches (measure_discard_rate without --cache-full): T0 gate, all val tiles
        for m, (q, sd, pf) in spec.items():
            cache(root / 'tr_full' / m, q, sd + 20, pf, prefix='t')
            dst = root / 'tr' / m / 'cache'
            dst.mkdir(parents=True)
            (dst / '_meta.json').write_text((root / 'tr_full' / m / '_meta.json').read_text())
            for f in sorted((root / 'tr_full' / m).glob('*.npz')):
                z = np.load(f)
                L = z['logits'].astype(np.float32)
                np.savez(dst / f.name, conf=L.max(0).astype(np.float16), pred=L.argmax(0).astype(np.uint8), gt=z['gt'],
                         classes=z['classes'])
        out4 = root / 'ts' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--cal-split', str(root / 'tr' / '{name}' / 'cache'), '--json', str(out4)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o4 = json.loads(out4.read_text())
        c4 = {(c['older'], c['newer']): c for c in o4['cells']}
        assert c4[('MaskCLIP', 'SCLIP')]['lev'] == 0 and math.isinf(c4[('SegEarth-OV', 'SegEarth-OV3')]['lev'])
        assert o4['T0'] and all(abs(v) <= 0.02 for v in o4['T0'].values()), o4['T0']
        print('  6. --cal-split on (conf, pred) caches: T0 passes, identical successor LEV 0, perfect successor > 200 ✓')
        # 7. prereg/predict_calibration_draws.md: more draws (recorded first, digests checked) and a nested bootstrap
        out5 = root / 'nest' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--boot', '30', '--scene-re', r'^(\d+)_', '--draws', '6', '--nested', '--json', str(out5)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o5 = json.loads(out5.read_text())
        assert [d['recorded'] for d in o5['draws']] == [True] * 3 + [False] * 3, o5['draws']
        assert all(g['ok'] for g in o5['gates'].values()), o5['gates']
        for c in o5['cells']:
            v, b0 = c['lev'], c['lev_boot_nested'][0]
            assert (math.isinf(v) and b0 >= 1e9) or abs(v - b0) < 1e-6, (c['older'], c['newer'], v, b0)
            assert c['lev_ci_nested'][0] <= c['lev_ci_nested'][1] and len(c['lev_boot_nested']) == 30
        assert len(set(d['cal_digest'] for d in o5['draws'])) == 6
        print('  7. --draws 6 --nested: recorded draws reproduce, 3 new draws, identity row = point LEV ✓')
        # 8. --group-map / --scene-map: new spatial draws, every method on the same tiles
        stems = sorted(f.stem for f in (root / 'MaskCLIP').glob('*.npz'))
        gm = {st: f'g{i % 7}' for i, st in enumerate(stems)}
        (root / 'gm.json').write_text(json.dumps({'map': gm}))
        out6 = root / 'gm' / 'loveda.json'
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'label_value.py'), 'run', '--dataset', 'loveda',
                            '--fair-json', str(root / 'fair' / '*.json'), '--reps', '3', '--ns', '0', '5', '10', '200',
                            '--boot', '30', '--group-map', str(root / 'gm.json'), '--scene-map', str(root / 'gm.json'),
                            '--draws', '4', '--nested', '--json', str(out6)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o6 = json.loads(out6.read_text())
        assert len(o6['draws']) == 4 and not any(d['recorded'] for d in o6['draws'])
        c6 = {(c['older'], c['newer']): c for c in o6['cells']}
        assert c6[('MaskCLIP', 'SCLIP')]['lev'] == 0 and math.isinf(c6[('SegEarth-OV', 'SegEarth-OV3')]['lev'])
        print('  8. --group-map/--scene-map: 4 new group-disjoint draws, identical successor 0, perfect > 200 ✓')
    print('LABEL-VALUE-SELFTEST PASS')


if __name__ == '__main__':
    main()
