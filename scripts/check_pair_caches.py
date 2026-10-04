"""Gate G3 for a paired audit: two caches must hold the same tiles and identical gt.

    python scripts/check_pair_caches.py ~/outputs/a/cache ~/outputs/b/cache
"""
import sys
from pathlib import Path

import numpy as np


def main():
    a, b = (Path(p).expanduser() for p in sys.argv[1:3])
    fa = {p.name for p in a.glob('*.npz')}
    fb = {p.name for p in b.glob('*.npz')}
    print(f'tiles: {len(fa)} vs {len(fb)}; only in first {len(fa - fb)}, only in second {len(fb - fa)}')
    diff = shape = 0
    for n in sorted(fa & fb):
        ga, gb = np.load(a / n)['gt'], np.load(b / n)['gt']
        if ga.shape != gb.shape:
            shape += 1
        elif not np.array_equal(ga, gb):
            diff += 1
    ok = fa == fb and diff == 0 and shape == 0
    print(f'tiles with different gt: {diff}; with different gt shape: {shape}')
    print('G3 ✅ same tiles, identical gt' if ok else 'G3 ⛔ the caches do not pair')


if __name__ == '__main__':
    main()
