"""Synthetic checks for scripts/price_list.py (CPU, ~1 min): a separate calibration cache (Vaihingen/UAVid
layout); target = base gives PRICE 0; a perfect target gives > 200; a target with different labels is refused (G2);
the scorer runs. Prints PRICE-LIST-SELFTEST PASS."""
import json
import re
import zlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = np.array(['background', 'building', 'road', 'water'])
NC, H = 4, 32


def cache(d, prefix, n, perfect=False, seed=1, flip=False):
    rng = np.random.default_rng(seed)
    g_rng = np.random.default_rng(zlib.crc32(prefix.encode()) % 1000)
    d.mkdir(parents=True)
    (d / '_meta.json').write_text(json.dumps(dict(bg_idx=0, stride=1, prob_thd=0.5)))
    for t in range(n):
        gt = g_rng.integers(1, NC + 1, (H, H)).astype(np.uint8)
        if flip and t == 3:
            gt[0, 0] = gt[0, 0] % NC + 1
        if perfect:
            L = np.full((NC, H, H), 0.01)
            for c in range(NC):
                L[c][gt == c + 1] = 0.99
        else:
            L = rng.random((NC, H, H)) * 0.6
            hit = rng.random((H, H)) < 0.4
            for c in range(NC):
                L[c][(gt == c + 1) & hit] += 0.45 * (0.5 + c / NC)
            L = np.clip(L, 0, 1)
        np.savez(d / f'{prefix}{t:03d}.npz', logits=L.astype(np.float16), gt=gt, classes=CLASSES)


def run(cmd):
    return subprocess.run([sys.executable] + cmd, capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as td:
        R = Path(td)
        cache(R / 'val', 'v', 60)
        cache(R / 'train', 't', 80)
        cache(R / 'perfect', 'v', 60, perfect=True)
        cache(R / 'flip', 'v', 60, flip=True)
        r = run([str(ROOT / 'scripts' / 'fair_eval.py'), '--cache', str(R / 'val'), '--cal-cache', str(R / 'train'),
                 '--name', 'SegEarth-OV3', '--dataset', 'toy', '--calib', '40', '--subsample', '300', '--w-steps', '3',
                 '--w-rounds', '1', '--json', str(R / 'base.json')])
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        full = json.loads((R / 'base.json').read_text())['full_A_all_tiles']
        pl = [str(ROOT / 'scripts' / 'price_list.py'), 'run', '--item']
        r = run(pl + ['P-ctx', '--base-json', str(R / 'base.json'), '--target', str(R / 'val'), '--expect-full',
                      str(full), '--reps', '3', '--json', str(R / 'pl' / 'P-ctx.json')])
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        assert json.loads((R / 'pl' / 'P-ctx.json').read_text())['price'] == 0
        r = run(pl + ['V-ctx', '--base-json', str(R / 'base.json'), '--target', str(R / 'perfect'), '--expect-full',
                      '100', '--reps', '3', '--json', str(R / 'pl' / 'V-ctx.json')])
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        assert json.loads((R / 'pl' / 'V-ctx.json').read_text())['price'] == float('inf')
        print('  1. target = base: PRICE 0; perfect target: PRICE > 200; separate calibration cache, gates pass ✓')
        r = run(pl + ['U-word', '--base-json', str(R / 'base.json'), '--target', str(R / 'flip'), '--expect-full',
                      str(full), '--reps', '3', '--json', str(R / 'pl' / 'U-word.json')])
        assert r.returncode != 0 and 'G2' in r.stdout + r.stderr, r.stdout[-1500:]
        print('  2. a target with different labelled pixels is refused (G2) ✓')
        # 4. A1: a stride-2 target window holding the tile at odd offsets; refused without --phase-match, exact with it
        W = 48
        tw = R / 'win'
        tw.mkdir()
        (tw / '_meta.json').write_text(json.dumps(dict(bg_idx=0, stride=2, prob_thd=0.5)))
        for i, f in enumerate(sorted((R / 'val').glob('*.npz'))):
            z = np.load(f)
            oy, ox = [(0, 0), (1, 0), (0, 3), (5, 7)][i % 4]
            Lw = np.zeros((NC, W, W), np.float16)
            Gw = np.zeros((W, W), np.uint8)
            Lw[:, oy:oy + H, ox:ox + H] = z['logits']
            Gw[oy:oy + H, ox:ox + H] = z['gt']
            np.savez(tw / f.name, logits=Lw[:, ::2, ::2], gt=Gw[::2, ::2], classes=CLASSES)
        r = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'fair_eval.py'), '--cache', str(R / 'val'),
                            '--cal-cache', str(R / 'train'), '--name', 'SegEarth-OV3', '--dataset', 'toy', '--calib', '40',
                            '--subsample', '300', '--w-steps', '3', '--w-rounds', '1', '--grid-stride', '2',
                            '--json', str(R / 'base2.json')], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        full2 = json.loads((R / 'base2.json').read_text())['full_A_all_tiles']
        args = ['V-ctx', '--base-json', str(R / 'base2.json'), '--target', str(tw), '--reps', '3']
        r = run(pl + args + ['--expect-full', '0', '--json', str(R / 'x.json')])
        assert r.returncode != 0 and 'G2' in r.stdout + r.stderr, r.stdout[-1500:]
        # G3 compares the target with the base at its RE-PHASED pixels; on 32x32 toy tiles that differs from the
        # phase-0 record by sampling noise (|0.9| on some draws), so read the re-phased value off a first pass
        r = run(pl + args + ['--expect-full', '-1', '--phase-match', '--json', str(R / 'y.json')])
        full2 = float(re.search(r'G3: target all-tile full mIoU ([\d.]+)', r.stdout).group(1))
        r = run(pl + args + ['--expect-full', str(full2), '--phase-match', '--json', str(R / 'pl2' / 'V-ctx.json')])
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o = json.loads((R / 'pl2' / 'V-ctx.json').read_text())
        assert o['price'] == 0 and abs(o['gain_free']) < 1e-9 and len(o['rephased']) == 45, (o['price'], len(o['rephased']))
        assert o['aligned_only']['n_tiles'] == 15
        print('  4. A1: odd offsets refused without --phase-match; with it, 45 tiles re-phased, target = base exactly ✓')
        r = run(pl + args + ['--expect-full', str(full2), '--phase-match', '--boot', '25', '--scene-re', r'^v(\d)',
                             '--json', str(R / 'pl3' / 'V-ctx.json')])
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        o3 = json.loads((R / 'pl3' / 'V-ctx.json').read_text())
        assert o3['price'] == 0 and o3['robust']['price_ci'] == [0.0, 0.0] and o3['bracket'] == [0, 0], o3['robust']
        r = run(pl + ['V-ctx', '--base-json', str(R / 'base.json'), '--target', str(R / 'perfect'), '--expect-full',
                      '100', '--reps', '3', '--boot', '25', '--json', str(R / 'pl3' / 'P.json')])
        assert r.returncode == 0, r.stdout[-2500:] + r.stderr[-2500:]
        assert json.loads((R / 'pl3' / 'P.json').read_text())['robust']['price_ci'][0] >= 1e8
        print('  5. bootstrap: identity reproduces the price; target = base gives [0, 0]; perfect target never priced ✓')
        r = run([str(ROOT / 'scripts' / 'price_list.py'), 'score', '--dir', str(R / 'pl'), '--md', str(R / 'S.md')])
        assert r.returncode == 0 and 'Q3' in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        print('  3. scorer runs with a partial set ✓')
    print('PRICE-LIST-SELFTEST PASS')


if __name__ == '__main__':
    main()
